package decision

import (
	"cmp"
	"encoding/json/jsontext"
	"fmt"
	"slices"
	"strings"

	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
)

// conversation is what a decision model gets to see of a history.
type conversation struct {
	entries []entry
	images  []*llm.File
	// called has the tools that have answered since the user last said
	// something, and acted is set if anything was done since then.
	called map[string]bool
	acted  bool

	message int // is counted up
	system  int // the entries before anything else, which outlast a compaction
}

// entry is a part of a history: who said something, or what was done.
type entry struct {
	who     string
	what    any
	message int
}

type toolCall struct {
	Name string         `json:"name"`
	Args jsontext.Value `json:"args"`
}

type toolReturn struct {
	Name    string `json:"name"`
	Content string `json:"content"`
}

// state is what the questions are about if there is more than a text. The
// questions are about the text, so what was said before it, and what was done
// about it, are told apart from it. Each entry is an object with one member.
type state struct {
	History []map[string]any `json:"history,omitempty"`
	Text    string           `json:"text,omitzero"`
	Done    []map[string]any `json:"done,omitempty"`
}

func (c *conversation) add(who string, what any) {
	if what == "" {
		return
	}
	if who == "system" && c.system == len(c.entries) {
		c.system++
	}
	c.entries = append(c.entries, entry{who, what, c.message})
}

// converse takes a history apart.
func converse(h llm.History) (*conversation, error) {
	c := &conversation{called: map[string]bool{}}
	for _, m := range h {
		c.message++
		var err error
		switch m := m.(type) {
		case *llm.Request:
			for _, part := range m.Parts {
				if err = c.request(part); err != nil {
					return nil, err
				}
			}
		case *llm.Response:
			for _, part := range m.Parts {
				if err = c.response(part); err != nil {
					return nil, err
				}
			}
		}
	}
	if len(c.entries) == 0 {
		return nil, llm.Unsupportedf("a conversation without any text; a decision needs something to decide about")
	}
	return c, nil
}

func (c *conversation) request(part llm.RequestPart) error {
	switch p := part.(type) {
	case *llm.SystemPart:
		c.add("system", p.Text)
	case *llm.UserPart:
		text, err := c.content(p.Content)
		if err != nil {
			return err
		}
		if text != "" {
			c.add("user", text)
			clear(c.called)
			c.acted = false
		}
	case *llm.ContextPart:
		c.add("context", p.Render())
	case *llm.RetryPart:
		c.add("retry", p.Text)
		c.acted = true
	case *llm.ToolResultPart:
		text := p.Stub
		if text == "" {
			texts := []string{outcome(p.Outcome, p.Text)}
			for _, f := range p.Files {
				label, err := c.file(f)
				if err != nil {
					return err
				}
				texts = append(texts, label)
			}
			text = strings.Join(texts, "\n\n")
		}
		c.add("tool_return", toolReturn{p.Tool, text})
		c.acted = true
		if p.Outcome != llm.Retried {
			c.called[p.Tool] = true
		}
	}
	return nil
}

func (c *conversation) response(part llm.ResponsePart) error {
	switch p := part.(type) {
	case *llm.TextPart:
		c.add("assistant", p.Text)
	case *llm.SpeechPart:
		c.add("assistant", p.Transcript)
	case *llm.ThinkingPart:
		c.add("thinking", p.Text)
	case *llm.FilePart:
		label, err := c.file(p.File)
		if err != nil {
			return err
		}
		c.add("assistant", label)
	case *llm.ToolCallPart:
		if p.Stub != "" {
			p = &llm.ToolCallPart{Tool: p.Tool, Args: p.Stub}
		}
		c.add("tool_call", toolCall{p.Tool, p.Object()})
	case *llm.NativeCallPart:
		c.add("tool_call", toolCall{p.Tool, (&llm.ToolCallPart{Args: p.Args}).Object()})
	case *llm.NativeResultPart:
		text, ok := p.Result.(string)
		if !ok {
			b, err := jsonx.Marshal(p.Result)
			if err != nil {
				return fmt.Errorf("decision: the result of %s: %w", p.Tool, err)
			}
			text = string(b)
		}
		c.add("tool_return", toolReturn{p.Tool, outcome(p.Outcome, text)})
	case *llm.CompactionPart:
		if p.Summary == "" {
			return nil // it is for the provider that has encrypted it
		}
		c.entries, c.images = c.entries[:c.system], nil
		c.add("summary", p.Summary)
		for _, kept := range p.Kept {
			c.message++
			text, err := c.content(kept.Content)
			if err != nil {
				return err
			}
			c.add("user", text)
		}
		c.message++
	}
	return nil
}

func (c *conversation) content(content []llm.Content) (string, error) {
	var texts []string
	for _, item := range content {
		switch item := item.(type) {
		case llm.Text:
			texts = append(texts, string(item))
		case *llm.File:
			label, err := c.file(item)
			if err != nil {
				return "", err
			}
			texts = append(texts, label)
		}
	}
	return strings.Join(texts, "\n\n"), nil
}

// file keeps an image and returns what stands for it in the text.
func (c *conversation) file(f *llm.File) (string, error) {
	if !f.IsImage() {
		return "", llm.Unsupportedf("a file of type %q with a decision model, which takes nothing but text and images", f.MediaType)
	}
	c.images = append(c.images, f)
	return fmt.Sprintf("<image %d>", len(c.images)), nil
}

// outcome marks the text of a result as an error if it is one.
func outcome(o llm.Outcome, text string) string {
	if o == llm.Failed || o == llm.Retried {
		return string(jsonx.MustMarshal(map[string]string{"error": text}))
	}
	return text
}

// state returns what the user said last if that is all there is, and otherwise
// a [state].
func (c *conversation) state() any {
	prompt := -1
	for i, e := range c.entries {
		switch e.who {
		case "user":
			prompt = i
		case "assistant", "thinking", "tool_call":
			if !c.acted {
				prompt = -1 // it has been answered, so the conversation itself is what this is about
			}
		}
	}
	var s state
	var texts []string
	for i, e := range c.entries {
		value := map[string]any{e.who: e.what}
		switch {
		case prompt >= 0 && e.who == "user" && e.message == c.entries[prompt].message:
			texts = append(texts, e.what.(string))
		case prompt >= 0 && i > prompt && c.acted:
			s.Done = append(s.Done, value)
		default:
			s.History = append(s.History, value)
		}
	}
	s.Text = strings.Join(texts, "\n\n")
	if len(s.History)+len(s.Done) == 0 {
		return s.Text
	}
	return s
}

// replaceFiles returns a history with other files.
func replaceFiles(h llm.History, by map[*llm.File]*llm.File) llm.History {
	file := func(f *llm.File) *llm.File { return cmp.Or(by[f], f) }
	user := func(p *llm.UserPart) *llm.UserPart {
		p = new(*p)
		p.Content = slices.Clone(p.Content)
		for i, c := range p.Content {
			if f, ok := c.(*llm.File); ok {
				p.Content[i] = file(f)
			}
		}
		return p
	}
	h = slices.Clone(h)
	for i, m := range h {
		switch m := m.(type) {
		case *llm.Request:
			m = new(*m)
			m.Parts = slices.Clone(m.Parts)
			for j, part := range m.Parts {
				switch p := part.(type) {
				case *llm.UserPart:
					m.Parts[j] = user(p)
				case *llm.ToolResultPart:
					p = new(*p)
					p.Files = slices.Clone(p.Files)
					for k, f := range p.Files {
						p.Files[k] = file(f)
					}
					m.Parts[j] = p
				}
			}
			h[i] = m
		case *llm.Response:
			m = new(*m)
			m.Parts = slices.Clone(m.Parts)
			for j, part := range m.Parts {
				switch p := part.(type) {
				case *llm.FilePart:
					p = new(*p)
					p.File = file(p.File)
					m.Parts[j] = p
				case *llm.CompactionPart:
					p = new(*p)
					p.Kept = slices.Clone(p.Kept)
					for k, kept := range p.Kept {
						p.Kept[k] = user(kept)
					}
					m.Parts[j] = p
				}
			}
			h[i] = m
		}
	}
	return h
}
