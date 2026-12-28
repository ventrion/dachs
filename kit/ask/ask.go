// Package ask lets an agent ask its user questions while it works.
//
//	a, err := agent.New[string](model, ask.User(ask.Config{Answer: terminal}))
//
// The model asks with the tool ask_user, up to ten questions at once, each with
// a few answers to choose from. Answer shows them to the user and waits. Where a
// program cannot wait, such as in a web server, leave it out: the run then
// pauses with [agent.Paused] like it does for an approval, and is continued with
// what the user has said:
//
//	for _, call := range paused.Calls {
//		if questions, err := ask.From(call); err == nil {
//			… // later:
//			decisions[call.CallID], err = questions.Decide(reply)
//		}
//	}
//
// In a workflow of package durable, a function given to [agent.OnPaused] can
// wait for the reply with durable.Receive, for days if need be.
//
// The questions are written by the model, and what the model has read may have
// talked it into asking for a password. So present them as coming from the
// assistant, not as questions of your application.
package ask

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
	"time"
	"unicode"
	"unicode/utf8"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
)

// ToolName is the name of the tool the model asks with.
const ToolName = "ask_user"

// Questions is what the model wants to know. It has passed all checks: the texts
// have no control or invisible characters, so they can be written to a terminal.
type Questions struct {
	// ID is that of the tool call.
	ID   string     `json:"-"`
	List []Question `json:"questions" description:"The questions; ask those that belong together at once" minItems:"1" maxItems:"10"`
}

// Question is a question with answers to choose from.
type Question struct {
	Header  string   `json:"header" description:"A short title that identifies the question, such as Database" minLength:"1" maxLength:"25"`
	Text    string   `json:"question" description:"The full question" minLength:"1" maxLength:"500"`
	Options []Option `json:"options" description:"The possible answers" minItems:"2" maxItems:"6"`
	Several bool     `json:"several,omitzero" description:"Whether more than one answer can be chosen"`
}

// Option is a possible answer.
type Option struct {
	Label       string `json:"label" minLength:"1" maxLength:"50"`
	Description string `json:"description,omitzero" description:"What choosing it means" maxLength:"200"`
}

// Reply is what the user says to [Questions].
type Reply struct {
	// Answers has one answer for each question, unless the user has declined.
	Answers []Answer `json:"answers,omitempty"`
	// Declined means that the user does not want to answer.
	Declined bool `json:"declined,omitzero"`
	// From names who has answered if that was not the user but, for example,
	// another agent. The model is told.
	From string `json:"from,omitzero"`
}

// Answer is the answer to one question. It has labels of chosen options or a
// text in the user's own words.
type Answer struct {
	Header string   `json:"header"`
	Chosen []string `json:"chosen,omitempty"`
	Text   string   `json:"text,omitzero"`
	// Note is what the user has to add.
	Note string `json:"note,omitzero"`
	// Files have their data or a web address, which is passed on to the
	// provider. Since a reply can come from outside, it cannot make this program
	// download something, or refer to files uploaded to a provider.
	Files []*llm.File `json:"files,omitempty"`
}

// Asked is an event that tells that questions were passed to [Config.Answer] or
// that the run is about to pause for them.
type Asked struct{ Questions Questions }

// Answered is an event that tells that [Config.Answer] has returned.
type Answered struct {
	ID    string
	Reply Reply
	// Err is why there is no reply. If the time was up, it is
	// [context.DeadlineExceeded].
	Err error
}

// EventKind implements [agent.Event].
func (*Asked) EventKind() string { return "asked" }

// EventKind implements [agent.Event].
func (*Answered) EventKind() string { return "answered" }

// Config configures [User].
type Config struct {
	// Answer puts questions to the user and returns the reply. It is only
	// called once at a time in a run. The run it works for is in
	// agent.RunFrom(ctx). Without it, the run pauses.
	Answer func(ctx context.Context, q Questions) (Reply, error)
	// Timeout is how long Answer can take. The model is then told that nobody
	// has answered.
	Timeout time.Duration
	// Guide replaces the instructions on when to ask.
	Guide string
}

const guide = `If the task leaves something important open that you cannot find out yourself, ask the user with ask_user before you go on. Offer concrete answers, and put questions that belong together into one call. If the user does not answer, choose what seems best and say what you have assumed. Never ask for passwords or other secrets.`

const (
	textDeclined = "%s has declined to answer. Go on without an answer, or ask differently if it is essential."
	textTimeout  = "Nobody has answered in time. Go on without an answer."
)

// User lets the model ask the user questions.
func User(c Config) agent.Option {
	return func(s *agent.Setup) error {
		if c.Answer == nil && c.Timeout > 0 {
			return errors.New("ask: a Timeout needs Answer")
		}
		ask := tool.New(ToolName, "Asks the user questions with answers to choose from, and waits for the reply.", c.ask,
			tool.Exclusive(), tool.OfKind(tool.Thinks), tool.CheckedBy(func(_ context.Context, q Questions) error { return q.check() }))
		return s.Apply(agent.Tools(ask), agent.Instructions(cmp.Or(c.Guide, guide)))
	}
}

func (c Config) ask(ctx context.Context, q Questions) (any, error) {
	run := agent.RunFrom(ctx)
	q.ID = tool.CallFrom(ctx).ID
	run.Emit(&Asked{Questions: q})
	if c.Answer == nil {
		return nil, tool.AskUser(nil)
	}
	actx := ctx
	if c.Timeout > 0 {
		var cancel context.CancelFunc
		actx, cancel = context.WithTimeout(ctx, c.Timeout)
		defer cancel()
	}
	reply, err := c.Answer(actx, q)
	late := err != nil && ctx.Err() == nil && actx.Err() != nil
	if late {
		err = context.DeadlineExceeded
	}
	run.Emit(&Answered{ID: q.ID, Reply: reply, Err: err})
	switch {
	case late:
		return textTimeout, nil
	case err != nil:
		return nil, err
	}
	return q.result(reply)
}

// From returns the questions of a call that waits for the user. The error says
// why it has none, for example because it is a call of another tool.
func From(call agent.PendingCall) (Questions, error) {
	if call.Tool != ToolName || call.Kind != tool.ForAnswer {
		return Questions{}, fmt.Errorf("ask: the call of %s has no questions", call.Tool)
	}
	var q Questions
	if err := call.Decode(&q); err != nil {
		return Questions{}, err
	}
	q.ID = call.CallID
	return q, q.check()
}

// Decide returns the decision that answers the call of the model, for
// [agent.Resume]. The error says what is wrong with a reply that comes from
// outside.
func (q Questions) Decide(r Reply) (agent.Decision, error) {
	v, err := q.result(r)
	if err != nil {
		return agent.Decision{}, err
	}
	return agent.Answer(v), nil
}

// Check says what is wrong with a reply, for example that an answer was not
// among the options.
func (q Questions) Check(r Reply) error {
	if bad(r.From, false) || utf8.RuneCountInString(r.From) > 100 {
		return errors.New("ask: From is not a name")
	}
	if r.Declined {
		if len(r.Answers) > 0 {
			return errors.New("ask: a reply that declines has answers")
		}
		return nil
	}
	seen := map[string]bool{}
	for _, a := range r.Answers {
		i := slices.IndexFunc(q.List, func(x Question) bool { return x.Header == a.Header })
		switch {
		case i < 0:
			return fmt.Errorf("ask: there is no question %q", a.Header)
		case seen[a.Header]:
			return fmt.Errorf("ask: two answers to %q", a.Header)
		case bad(a.Text, true) || bad(a.Note, true):
			return fmt.Errorf("ask: the answer to %q has control characters", a.Header)
		case (strings.TrimSpace(a.Text) == "") == (len(a.Chosen) == 0):
			return fmt.Errorf("ask: the answer to %q needs either options or a text", a.Header)
		case len(a.Chosen) > 1 && !q.List[i].Several:
			return fmt.Errorf("ask: only one answer to %q can be chosen", a.Header)
		}
		seen[a.Header] = true
		for _, f := range a.Files {
			if f == nil || f.ID != "" || f.Download || (len(f.Data) == 0) == (f.URL == "") ||
				f.URL != "" && !strings.HasPrefix(f.URL, "https://") && !strings.HasPrefix(f.URL, "http://") {
				return fmt.Errorf("ask: a file with the answer to %q has neither data nor a web address, or asks for a download", a.Header)
			}
		}
		for n, label := range a.Chosen {
			if !slices.ContainsFunc(q.List[i].Options, func(o Option) bool { return o.Label == label }) {
				return fmt.Errorf("ask: %q is not among the answers to %q", label, a.Header)
			}
			if slices.Contains(a.Chosen[:n], label) {
				return fmt.Errorf("ask: %q was chosen twice", label)
			}
		}
	}
	for _, x := range q.List {
		if !seen[x.Header] {
			return fmt.Errorf("ask: no answer to %q", x.Header)
		}
	}
	return nil
}

// result returns what the model reads.
func (q Questions) result(r Reply) (any, error) {
	if err := q.Check(r); err != nil {
		return nil, err
	}
	who := cmp.Or(r.From, "The user")
	if r.Declined {
		return fmt.Sprintf(textDeclined, who), nil
	}
	type answer struct {
		Header string   `json:"header"`
		Chosen []string `json:"chosen,omitempty"`
		Text   string   `json:"text,omitzero"`
		Note   string   `json:"note,omitzero"`
		Files  int      `json:"attached_files,omitzero"`
	}
	var res struct {
		From    string   `json:"answered_by,omitzero"`
		Answers []answer `json:"answers"`
	}
	if r.From != "" {
		res.From = r.From + ", not the user"
	}
	var files []*llm.File
	for _, x := range q.List { // in the order of the questions
		a := r.Answers[slices.IndexFunc(r.Answers, func(a Answer) bool { return a.Header == x.Header })]
		res.Answers = append(res.Answers, answer{a.Header, a.Chosen, a.Text, a.Note, len(a.Files)})
		files = append(files, a.Files...)
	}
	return tool.Result{Value: res, Files: files}, nil
}

// check checks what the schema cannot express.
func (q Questions) check() error {
	headers := map[string]bool{}
	for _, x := range q.List {
		if bad(x.Header, false) || bad(x.Text, true) || strings.TrimSpace(x.Header) == "" || strings.TrimSpace(x.Text) == "" {
			return llm.Retryf("The header and the question must be plain text, and the header a single line.")
		}
		if fold := strings.ToLower(x.Header); headers[fold] {
			return llm.Retryf("Two questions have the header %q.", x.Header)
		} else {
			headers[fold] = true
		}
		labels := map[string]bool{}
		for _, o := range x.Options {
			if bad(o.Label, false) || bad(o.Description, true) || strings.TrimSpace(o.Label) == "" {
				return llm.Retryf("The options of %q must be plain text, and the labels a single line.", x.Header)
			}
			if fold := strings.ToLower(o.Label); labels[fold] {
				return llm.Retryf("%q has the option %q twice.", x.Header, o.Label)
			} else {
				labels[fold] = true
			}
		}
	}
	return nil
}

// bad reports whether a text has characters that could deceive somebody who
// sees it on a terminal, such as escape sequences or those that are invisible.
func bad(s string, lines bool) bool {
	return !utf8.ValidString(s) || strings.ContainsFunc(s, func(r rune) bool {
		return r == '\n' && !lines || r != '\n' && unicode.IsControl(r) || unicode.In(r, unicode.Cf, unicode.Zl, unicode.Zp)
	})
}
