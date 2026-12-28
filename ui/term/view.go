package term

import (
	"context"
	"encoding/json/jsontext"
	"encoding/json/v2"
	"fmt"
	"slices"
	"strconv"
	"strings"
	"time"
	"unicode"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/kit/ask"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
)

// view shows the events of a run.
type view struct {
	*console
	text      bool            // the output is what the model writes
	decisions agent.Decisions // that the run goes on with
	last      llm.ResponsePart
}

func (v *view) show(ev agent.Event) {
	switch ev := ev.(type) {
	case *agent.RequestStarted:
		v.last = nil
	case *llm.PartStart:
		v.start(ev.Part)
	case *llm.PartDelta:
		if v.text {
			v.screen.markdown(ev.Text)
		}
		if v.Thinking {
			v.screen.dim(ev.Thinking)
		}
	case *agent.ResponseReceived:
		// Next to an output that is data, only remarks are texts.
		if !v.text && len(ev.Response.ToolCalls()) > 0 {
			v.screen.paragraph()
			v.screen.markdown(ev.Response.Text())
		}
	case *agent.ToolStarted:
		if _, known := v.decisions[ev.CallID]; !known && ev.Tool != ask.ToolName {
			v.screen.note("• " + ev.Tool + " " + short(arguments(ev.Args), 100))
		}
	case *agent.ToolFinished:
		r := ev.Result
		if r == nil {
			break
		}
		if d, ok := v.decisions[r.CallID]; ok && d.Action != agent.ActionApprove {
			break // the user knows
		}
		if r.Outcome != llm.Succeeded && r.Outcome != llm.Skipped {
			v.screen.problem(fmt.Sprintf("  %s %s: %s", r.Tool, r.Outcome, short(r.Text, 200)))
		} else if ev.Duration >= time.Second {
			v.screen.note(fmt.Sprintf("  %s took %s", r.Tool, ev.Duration.Round(100*time.Millisecond)))
		}
	}
	if v.Show != nil {
		if text := v.Show(ev); text != "" {
			v.screen.fresh()
			v.print(strings.TrimRight(text, "\n") + "\n")
		}
	}
}

func (v *view) start(p llm.ResponsePart) {
	last := v.last
	v.last = p
	switch p := p.(type) {
	case *llm.TextPart:
		if v.text {
			if !p.Continues(last) {
				v.screen.paragraph()
			}
			v.screen.markdown(p.Text)
		}
	case *llm.ThinkingPart:
		if v.Thinking {
			v.screen.paragraph()
			v.screen.dim(p.Text)
		}
	case *llm.NativeCallPart:
		v.screen.note("• " + p.Tool + " " + short(arguments(p.Args), 100))
	}
}

// decide asks the user about calls that wait.
func (c *console) decide(ctx context.Context, calls []agent.PendingCall) (agent.Decisions, error) {
	decisions := agent.Decisions{}
	for _, call := range calls {
		var d agent.Decision
		questions, err := ask.From(call)
		switch {
		case err == nil:
			d, err = c.questions(ctx, questions)
		case call.Kind == tool.ForApproval:
			d, err = c.approval(ctx, call)
		default:
			d, err = c.result(ctx, call)
		}
		if err != nil {
			return nil, err
		}
		decisions[call.CallID] = d
	}
	return decisions, nil
}

// describe shows a call as a whole: who agrees to it has to see everything.
func (c *console) describe(call agent.PendingCall) {
	c.screen.paragraph()
	name := call.Tool
	if call.Agent != "" {
		name += " of " + call.Agent
	}
	c.screen.strong(name)
	c.print("\n")
	args := fields(string(call.Args))
	for _, f := range args {
		text := f.value
		if s := ""; json.Unmarshal([]byte(text), &s) == nil {
			text = s
		}
		if text = strings.TrimRight(text, "\n"); strings.Contains(text, "\n") {
			text = "\n    " + strings.ReplaceAll(text, "\n", "\n    ")
		}
		name := f.name
		if strings.ContainsFunc(name, func(r rune) bool { return !unicode.IsLetter(r) && !unicode.IsDigit(r) && r != '_' && r != '-' }) {
			name = strconv.Quote(name) // it must not look like something else
		}
		c.print("  " + name + ": " + text + "\n")
	}
	if args == nil {
		c.print("  " + string(call.Args) + "\n")
	}
	if reason, ok := call.Meta["reason"].(string); ok && reason != "" {
		c.screen.note("  " + reason)
	}
}

type field struct{ name, value string }

// fields returns the members of an object in the order they were written, or
// nil if it is none.
func fields(object string) []field {
	all := []field{}
	dec := jsontext.NewDecoder(strings.NewReader(object))
	if t, err := dec.ReadToken(); err != nil || t.Kind() != '{' {
		return nil
	}
	for dec.PeekKind() == '"' {
		t, err := dec.ReadToken()
		if err != nil {
			return nil
		}
		name := t.String()
		value, err := dec.ReadValue()
		if err != nil {
			return nil
		}
		all = append(all, field{name, string(value)})
	}
	return all
}

func (c *console) approval(ctx context.Context, call agent.PendingCall) (agent.Decision, error) {
	c.describe(call)
	prompt := "Allow this? Type yes or no, or what to do instead: "
	if c.Always != nil {
		prompt = "Allow this? Type yes, no or always, or what to do instead: "
	}
	for {
		line, err := c.line(ctx, prompt)
		if err != nil {
			return agent.Decision{}, err
		}
		switch line = strings.TrimSpace(line); strings.ToLower(line) {
		case "":
		case "y", "yes":
			return agent.Approve(), nil
		case "n", "no":
			return agent.Deny(""), nil
		case "a", "always":
			if c.Always != nil {
				return c.Always(call), nil
			}
			fallthrough
		default:
			return agent.Deny("The user has not allowed this call and says: " + line), nil
		}
	}
}

// result asks for the result of a tool that runs elsewhere.
func (c *console) result(ctx context.Context, call agent.PendingCall) (agent.Decision, error) {
	c.describe(call)
	line, err := c.line(ctx, "Result: ")
	return agent.Answer(line), err
}

func (c *console) questions(ctx context.Context, q ask.Questions) (agent.Decision, error) {
	c.screen.paragraph()
	c.print("The assistant asks. Type numbers, your own words, or skip.\n")
	var reply ask.Reply
	for _, question := range q.List {
		c.print("\n")
		c.screen.strong(question.Text)
		c.print("\n")
		for i, o := range question.Options {
			c.print(fmt.Sprintf("  %d  %s", i+1, o.Label))
			if o.Description != "" {
				c.screen.dim(" – " + o.Description)
			}
			c.print("\n")
		}
		for {
			line, err := c.line(ctx, question.Header+": ")
			if err != nil {
				return agent.Decision{}, err
			}
			line = strings.TrimSpace(line)
			if line == "" {
				continue
			}
			if strings.EqualFold(line, "skip") {
				return q.Decide(ask.Reply{Declined: true})
			}
			a := ask.Answer{Header: question.Header, Chosen: chosen(question, line)}
			if a.Chosen == nil {
				a.Text = line
			}
			if len(a.Chosen) > 1 && !question.Several {
				c.screen.problem("Choose only one.")
				continue
			}
			reply.Answers = append(reply.Answers, a)
			break
		}
	}
	return q.Decide(reply)
}

// chosen returns the options a line names by number or label, or nil if it is
// something else.
func chosen(q ask.Question, line string) []string {
	var labels []string
	for _, o := range q.Options {
		if strings.EqualFold(o.Label, line) {
			return []string{o.Label}
		}
	}
	for _, word := range strings.FieldsFunc(line, func(r rune) bool { return r == ' ' || r == ',' }) {
		n, err := strconv.Atoi(word)
		if err != nil || n < 1 || n > len(q.Options) {
			return nil
		}
		if l := q.Options[n-1].Label; !slices.Contains(labels, l) {
			labels = append(labels, l)
		}
	}
	return labels
}

// arguments writes the arguments of a call in a compact way.
func arguments(args string) string {
	all := fields(args)
	if all == nil {
		return strings.Trim(args, "{}")
	}
	var out []string
	for _, f := range all {
		out = append(out, f.name+"="+f.value)
	}
	return strings.Join(out, " ")
}

// short cuts a text to one line of n characters.
func short(s string, n int) string {
	s = strings.Join(strings.Fields(s), " ")
	if r := []rune(s); len(r) > n {
		return string(r[:n-1]) + "…"
	}
	return s
}

func indented(v any) string {
	data, err := jsonx.Marshal(v)
	value := jsontext.Value(data)
	if err != nil || value.Indent() != nil {
		return fmt.Sprintf("%+v", v)
	}
	return string(value)
}
