package acp

import (
	"cmp"
	"encoding/json/jsontext"
	"maps"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"uuid"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/kit/compact"
	"github.com/ventrion/dachs/kit/files"
	"github.com/ventrion/dachs/kit/plan"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/native"
	"github.com/ventrion/dachs/tool"
	"github.com/ventrion/dachs/ui"
)

// shownCall is a tool call and what the editor knows of it.
type shownCall struct {
	call ToolCall
	sent ToolCall // without an ID if the editor has not heard of it
}

// shownContent is the event for something to show with a tool call. The
// workspace of a session sends it.
type shownContent struct {
	callID  string
	content Content
}

// EventKind implements [agent.Event].
func (*shownContent) EventKind() string { return "acp_content" }

type messageChunk struct {
	Update  string `json:"sessionUpdate"`
	Message string `json:"messageId"`
	Content block  `json:"content"`
}

// event shows something that happens during a run.
func (t *turn) event(ev agent.Event) {
	switch ev := ev.(type) {
	case *agent.OutputStarted:
		if ev.Tool != "" {
			t.outputs[ev.Tool] = true
		}
	case *llm.PartStart:
		switch p := ev.Part.(type) {
		case *llm.TextPart:
			t.say(p.Text)
		case *llm.ThinkingPart:
			t.think(p.Text)
		case *llm.ToolCallPart:
			if !t.outputs[p.Tool] {
				t.called(p.CallID, p.Tool, "")
			}
		case *llm.NativeCallPart:
			t.called(p.CallID, p.Tool, "")
		}
	case *llm.PartDelta:
		t.say(ev.Text)
		t.think(ev.Thinking)
		t.spoken[ev.Index] = t.spoken[ev.Index] || ev.Text != ""
	case *llm.PartEnd:
		switch p := ev.Part.(type) {
		case *llm.TextPart, *llm.ThinkingPart: // shown already
		case *llm.SpeechPart:
			if !t.spoken[ev.Index] {
				t.say(p.Transcript)
			}
		case *llm.ToolCallPart:
			if !t.outputs[p.Tool] {
				t.called(p.CallID, p.Tool, p.Args)
			}
		default:
			t.part(p)
		}
	case *agent.ResponseReceived:
		t.message = uuid.NewV7().String()
		clear(t.spoken)
		t.cut = ev.Response.FinishReason == llm.FinishLength
		t.tellUsage(usage{
			tokens: ev.Response.Usage.InputTokens + ev.Response.Usage.OutputTokens,
			window: t.current.Model().Info().Profile.ContextWindow,
			cost:   t.usage.cost,
		})
	case *agent.ToolStarted:
		if t.calls[ev.CallID] == nil && !t.outputs[ev.Tool] {
			t.called(ev.CallID, ev.Tool, ev.Args)
		}
		t.show(ev.CallID, func(c *ToolCall) { c.Status = InProgress })
	case *agent.ToolFinished:
		if t.outputs[ev.Result.Tool] {
			t.output(ev.Result)
		} else {
			t.finished(ev.Result)
		}
	case *plan.Changed:
		t.plan(ev.New)
	case *compact.Started:
		if t.compaction == "" {
			t.compaction = uuid.NewV7().String()
			t.tellCompaction(t.compaction, "in_progress", "", "")
		}
	case *compact.Done:
		if ev.Err != nil && len(ev.Strategies) == 0 {
			t.compacted("failed", "", t.server.ui.Text(ev.Err))
		} else {
			t.compacted("completed", "", "")
		}
	case *files.Changed:
		t.changed(ev.CallID, ev)
	case *shownContent:
		t.add(ev.callID, ev.content)
	case *agent.Nested:
		// What agents behind a tool do to files belongs to the call of the tool.
		id, inner := ev.CallID, ev.Event
		for n, ok := inner.(*agent.Nested); ok; n, ok = inner.(*agent.Nested) {
			inner = n.Event
		}
		switch inner := inner.(type) {
		case *files.Changed:
			t.changed(id, inner)
		case *shownContent:
			t.add(id, inner.content)
		}
	}
}

// part shows a part of a response that is complete. It is used for what is not
// streamed, and to repeat a conversation.
func (t *turn) part(p llm.ResponsePart) {
	switch p := p.(type) {
	case *llm.TextPart:
		t.say(p.Text)
	case *llm.SpeechPart:
		t.say(p.Transcript)
	case *llm.ThinkingPart:
		t.think(p.Text)
	case *llm.FilePart:
		if b, ok := toBlock(p.File); ok {
			t.chunk("agent_message_chunk", b)
		}
	case *llm.ToolCallPart:
		t.called(p.CallID, p.Tool, p.Args)
	case *llm.NativeCallPart:
		t.called(p.CallID, p.Tool, p.Args)
	case *llm.NativeResultPart:
		_, text, err := tool.Render(p.Result)
		if err != nil {
			text = ""
		}
		t.finished(&llm.ToolResultPart{Tool: p.Tool, CallID: p.CallID, Outcome: p.Outcome, Text: text})
	case *llm.CompactionPart:
		t.compaction = uuid.NewV7().String()
		t.compacted("completed", p.Summary, "")
	}
}

func (t *turn) chunk(kind string, b block) {
	if !t.silent {
		t.update(messageChunk{kind, t.message, b})
	}
}

func (t *turn) say(text string) {
	if text != "" {
		t.chunk("agent_message_chunk", textBlock(text))
	}
}

func (t *turn) think(text string) {
	if text != "" {
		t.chunk("agent_thought_chunk", textBlock(text))
	}
}

// output shows an output that is not text.
func (t *turn) output(r *llm.ToolResultPart) {
	last := t.current.Messages().LastResponse()
	if r.Outcome != llm.Succeeded || last == nil {
		return
	}
	for _, call := range last.ToolCalls() {
		if call.CallID == r.CallID {
			args := call.Object()
			args.Indent()
			t.say(fence(string(args), "json"))
		}
	}
}

// called shows a call. Its arguments are empty as long as they are being
// written.
func (t *turn) called(id, name, args string) {
	c := t.calls[id]
	if c == nil {
		// Not every provider's IDs are unique in a conversation.
		public := id
		for n := 2; public == "" || t.used[public]; n++ {
			public = id + "#" + strconv.Itoa(n)
		}
		t.used[public] = true
		c = &shownCall{call: ToolCall{ID: public, Name: name, Title: words(name), Kind: t.kind(name), Status: Pending}}
		t.calls[id] = c
	}
	t.show(id, func(c *ToolCall) {
		if input := jsontext.Value(args); args != "" && input.IsValid() {
			c.Input = input
			t.explain(c)
		}
	})
}

// kind returns the kind of a tool as editors know it.
func (t *turn) kind(name string) string {
	kind := nativeKinds[name]
	if t.current != nil {
		for _, x := range t.current.Tools() {
			if x.Name != name {
				continue
			}
			kind = kinds[x.Kind]
			if x.Kind == tool.Edits { // only editors distinguish these
				switch verb, _, _ := strings.Cut(name, "_"); verb {
				case "delete", "remove":
					kind = Delete
				case "move", "rename":
					kind = Move
				}
			}
			break
		}
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	if kind == "" {
		kind = t.kinds[name]
	} else {
		t.kinds[name] = kind
	}
	return cmp.Or(kind, Other)
}

var nativeKinds = map[string]string{
	native.KindWebSearch: Search, native.KindXSearch: Search, native.KindFileSearch: Search, native.KindToolSearch: Search,
	native.KindWebFetch: Fetch, native.KindCodeExecution: Execute, native.KindShell: Execute, native.KindAdvisor: Think,
}

// explain fills in what the arguments of a call say about it.
func (t *turn) explain(c *ToolCall) {
	var args map[string]any
	if jsonx.Unmarshal(c.Input, &args) != nil {
		return
	}
	text := func(keys ...string) string {
		for _, key := range keys {
			if s, ok := args[key].(string); ok && s != "" {
				return s
			}
		}
		return ""
	}
	// Commands are shown in full, since people decide by what they read.
	if command := text("command"); command != "" && c.Kind == Execute {
		c.Title = command
	} else if command != "" {
		c.Title = words(c.Name) + " " + command
	} else if about := text("query", "pattern", "url", "path", "file_path", "file", "from", "name"); about != "" {
		c.Title = words(c.Name) + " " + oneLine(about, 100)
	}
	c.Locations = nil
	switch c.Kind {
	case Read, Edit, Delete, Move, Search:
		for _, key := range []string{"path", "file_path", "file", "from", "to"} {
			if file := text(key); file != "" {
				line, _ := args["offset"].(float64)
				if c.Kind != Read || line < 1 {
					line = 0
				}
				c.Locations = append(c.Locations, Location{Path: t.abs(file), Line: int(line)})
			}
		}
	}
}

// words turns the name of a tool into something to read.
func words(name string) string {
	s := strings.Join(strings.FieldsFunc(name, func(r rune) bool { return r == '_' || r == '-' }), " ")
	if s == "" {
		return name
	}
	return strings.ToUpper(s[:1]) + s[1:]
}

func (s *Session) abs(name string) string {
	if name == "" || filepath.IsAbs(name) {
		return name
	}
	return filepath.Join(s.Dir, filepath.FromSlash(name))
}

// show changes a call and tells the editor what is new.
func (t *turn) show(id string, change func(c *ToolCall)) {
	c := t.calls[id]
	if c == nil {
		return
	}
	change(&c.call)
	if t.silent {
		return
	}
	now := t.described(c.call)
	message := now.wire(&c.sent)
	message.Update = "tool_call_update"
	if c.sent.ID == "" {
		message.Update = "tool_call"
	} else if message.empty() {
		return
	}
	c.sent = now
	t.update(message)
}

func (t *turn) described(c ToolCall) ToolCall {
	c.Content, c.Locations = slices.Clone(c.Content), slices.Clone(c.Locations)
	if t.server.o.Describe != nil {
		id := c.ID
		t.server.o.Describe(&c)
		c.ID = id
	}
	return c
}

// maxShown is how many changes are shown with a call. Every one is sent again
// with the next.
const maxShown = 100

func (t *turn) add(id string, content ...Content) {
	t.show(id, func(c *ToolCall) {
		c.Content = append(c.Content, content[:min(len(content), max(0, maxShown-len(c.Content)))]...)
	})
}

// changed shows the change of a file that was not made through the editor.
func (t *turn) changed(id string, ev *files.Changed) {
	name := t.abs(ev.Path)
	if c := t.calls[id]; c == nil || slices.ContainsFunc(c.call.Content, func(c Content) bool { return c.Diff != nil && c.Diff.Path == name }) {
		return
	}
	t.add(id, hunks(name, ev.Diff)...)
}

func (t *turn) finished(r *llm.ToolResultPart) {
	t.show(r.CallID, func(c *ToolCall) {
		c.Status = Completed
		if r.Outcome != llm.Succeeded {
			c.Status = Failed
		} else if len(c.Content) > 0 && c.Kind != Other {
			return // it says as much as the text for the model
		}
		text := strings.TrimRight(r.Text, "\n")
		switch {
		case text == "":
		case c.Status == Completed && (c.Kind == Read || c.Kind == Search || c.Kind == Execute):
			c.Content = append(c.Content, Content{Text: fence(text, "")})
		default:
			c.Content = append(c.Content, Content{Text: text})
		}
		for _, f := range r.Files {
			c.Content = append(c.Content, Content{File: f})
		}
	})
	delete(t.calls, r.CallID)
}

// fence makes a block of code in Markdown.
func fence(text, language string) string {
	longest, run := 2, 0
	for _, r := range text {
		if run++; r != '`' {
			run = 0
		}
		longest = max(longest, run)
	}
	ticks := strings.Repeat("`", longest+1)
	return ticks + language + "\n" + text + "\n" + ticks
}

func (t *turn) plan(p plan.Plan) {
	type entry struct {
		Content  string `json:"content"`
		Priority string `json:"priority"`
		Status   string `json:"status"`
	}
	entries := []entry{}
	for _, task := range p.Tasks {
		status := map[plan.Status]string{plan.Open: Pending, plan.Doing: InProgress, plan.Done: Completed}[task.Status]
		if status != "" { // dropped ones are left out
			entries = append(entries, entry{task.Text, "medium", status})
		}
	}
	if t.server.client.Plan != nil {
		t.update(map[string]any{"sessionUpdate": "plan_update", "plan": map[string]any{"type": "items", "planId": "plan", "entries": entries}})
		return
	}
	t.update(map[string]any{"sessionUpdate": "plan", "entries": entries})
}

// compacted ends the compaction in progress, if there is one.
func (t *turn) compacted(status, summary, problem string) {
	if t.compaction != "" {
		t.tellCompaction(t.compaction, status, summary, problem)
		t.compaction = ""
	}
}

func (t *turn) tellCompaction(id, status, summary, problem string) {
	if t.silent || t.server.client.Session.Compaction == nil {
		return
	}
	u := map[string]any{"sessionUpdate": "compaction_update", "compactionId": id, "status": status}
	if summary != "" {
		u["summary"] = []block{textBlock(summary)}
	}
	if problem != "" {
		u["error"] = problem
	}
	t.update(u)
}

// usage says how full the context is, and what the conversation has cost in
// dollars if that is known.
type usage struct {
	tokens, window int
	cost           float64
}

func (t *turn) tellUsage(now usage) {
	if now.window == 0 || now == t.usage {
		return
	}
	t.usage = now
	u := map[string]any{"sessionUpdate": "usage_update", "used": now.tokens, "size": now.window}
	if now.cost > 0 {
		u["cost"] = map[string]any{"amount": now.cost, "currency": "USD"}
	}
	t.update(u)
}

// replay repeats the conversation for the editor. Without show it only finds
// out which calls there were.
func (s *Session) replay(show bool) {
	t := &turn{Session: s, silent: !show}
	h := s.chat.Conversation.Messages
	for _, m := range h {
		t.message = uuid.NewV7().String()
		switch m := m.(type) {
		case *llm.Request:
			for _, p := range m.Parts {
				switch p := p.(type) {
				case *llm.UserPart:
					for _, c := range p.Content {
						if b, ok := toBlock(c); ok {
							t.chunk("user_message_chunk", b)
						}
					}
				case *llm.ToolResultPart:
					if t.server.ui.Sees(p.Tool) != ui.Public {
						r := *p
						r.Text, r.Files = ui.RedactedText, nil
						p = &r
					}
					t.finished(p)
				}
			}
		case *llm.Response:
			for _, p := range m.Parts {
				switch p := p.(type) {
				case *llm.ToolCallPart:
					if t.server.ui.Sees(p.Tool) == ui.Private {
						continue
					}
				case *llm.NativeCallPart:
					if t.server.ui.Sees(p.Tool) == ui.Private {
						continue
					}
				}
				t.part(p)
			}
		}
	}
	waiting := map[string]bool{}
	for _, call := range ui.Waiting(s.chat.Conversation) {
		waiting[call.CallID] = true
		if s.calls[call.CallID] == nil { // of an agent behind a tool
			t.called(call.CallID, call.Tool, string(call.Args))
		}
	}
	for _, id := range slices.Sorted(maps.Keys(s.calls)) {
		if outer := id + "/"; waiting[id] || slices.ContainsFunc(slices.Collect(maps.Keys(waiting)), func(w string) bool { return strings.HasPrefix(w, outer) }) {
			continue
		}
		t.finished(&llm.ToolResultPart{CallID: id, Outcome: llm.Aborted}) // the program has ended before the call
	}
	if p := plan.Of(h); show && len(p.Tasks) > 0 {
		t.plan(p)
	}
}

// hunks turns a change in the unified format into diffs, one for each place that
// has changed.
func hunks(name, unified string) []Content {
	var out []Content
	var d *Diff
	created := strings.HasPrefix(unified, "--- /dev/null\n")
	last := byte(' ')
	for line := range strings.Lines(unified) {
		if strings.HasPrefix(line, "@@ ") {
			d = &Diff{Path: name, Created: created}
			out = append(out, Content{Diff: d})
			continue
		}
		if d == nil || line == "" {
			continue
		}
		kind, text := line[0], line[1:]
		if kind == '\\' { // no newline at the end of the file
			if last != '+' {
				d.Old = strings.TrimSuffix(d.Old, "\n")
			}
			if last != '-' {
				d.New = strings.TrimSuffix(d.New, "\n")
			}
			continue
		}
		if kind == ' ' || kind == '-' {
			d.Old += text
		}
		if kind == ' ' || kind == '+' {
			d.New += text
		}
		last = kind
	}
	return out
}

// wire returns the message for what is different from before.
func (c *ToolCall) wire(before *ToolCall) *toolCall {
	m := &toolCall{ID: c.ID}
	for _, f := range []struct {
		to       *string
		now, old string
	}{
		{&m.Title, c.Title, before.Title}, {&m.Name, c.Name, before.Name},
		{&m.Kind, c.Kind, before.Kind}, {&m.Status, c.Status, before.Status},
	} {
		if f.now != f.old {
			*f.to = f.now
		}
	}
	if !slices.EqualFunc(c.Content, before.Content, Content.equal) {
		m.Content = []toolContent{}
		for _, x := range c.Content {
			if w, ok := x.wire(); ok {
				m.Content = append(m.Content, w)
			}
		}
	}
	if !slices.Equal(c.Locations, before.Locations) {
		m.Locations = append([]Location{}, c.Locations...)
	}
	if string(c.Input) != string(before.Input) {
		m.Input = c.Input
	}
	if string(c.Output) != string(before.Output) {
		m.Output = c.Output
	}
	return m
}

func (m *toolCall) empty() bool {
	return m.Title == "" && m.Name == "" && m.Kind == "" && m.Status == "" && m.Content == nil && m.Locations == nil && m.Input == nil && m.Output == nil
}

func (c Content) equal(d Content) bool {
	return c.Text == d.Text && c.File == d.File && c.Diff == d.Diff && c.Terminal == d.Terminal
}

func (c Content) wire() (toolContent, bool) {
	switch {
	case c.Diff != nil:
		old := jsontext.Value("null")
		if !c.Diff.Created {
			old = jsonx.MustMarshal(c.Diff.Old)
		}
		return toolContent{Type: "diff", Path: c.Diff.Path, OldText: old, NewText: &c.Diff.New}, true
	case c.Terminal != "":
		return toolContent{Type: "terminal", Terminal: c.Terminal}, true
	}
	b, ok := toBlock(llm.Text(c.Text))
	if c.File != nil {
		b, ok = toBlock(c.File)
	}
	return toolContent{Type: "content", Content: &b}, ok
}

// apply changes a call as an update says.
func (c *ToolCall) apply(m *toolCall) {
	for _, f := range []struct {
		to  *string
		now string
	}{{&c.Title, m.Title}, {&c.Name, m.Name}, {&c.Kind, m.Kind}, {&c.Status, m.Status}} {
		if f.now != "" {
			*f.to = f.now
		}
	}
	if m.Content != nil {
		c.Content = nil
		for _, x := range m.Content {
			switch {
			case x.Type == "diff" && x.NewText != nil:
				d := &Diff{Path: x.Path, New: *x.NewText, Created: x.OldText.Kind() != '"'}
				if !d.Created {
					d.Old = unquote(x.OldText)
				}
				c.Content = append(c.Content, Content{Diff: d})
			case x.Type == "terminal":
				c.Content = append(c.Content, Content{Terminal: x.Terminal})
			case x.Type == "content" && x.Content != nil:
				if y, ok := x.Content.shown(); ok {
					c.Content = append(c.Content, y)
				}
			}
		}
	}
	if m.Locations != nil {
		c.Locations = m.Locations
	}
	if k := m.Input.Kind(); k != jsontext.KindInvalid && k != 'n' {
		c.Input = m.Input
	}
	if k := m.Output.Kind(); k != jsontext.KindInvalid && k != 'n' {
		c.Output = m.Output
	}
}

// shown returns a block as something to show. Unlike [block.content] it takes
// what there is.
func (b *block) shown() (Content, bool) {
	switch b.Type {
	case "text":
		return Content{Text: b.Text}, b.Text != ""
	case "resource_link":
		return Content{File: &llm.File{URL: b.URI, Name: b.Name, MediaType: b.MediaType}}, true
	}
	c, err := b.content()
	if f, ok := c.(*llm.File); ok && err == nil {
		return Content{File: f}, true
	}
	return Content{}, false
}
