// Package compact keeps a conversation within the context window of a model.
//
//	a, err := agent.New[string](model, compact.Auto(compact.Config{}))
//
// Before a request, [Auto] looks at how full the window is. When it is nearly
// full, it takes old results of tools out of the model's sight, and if that is
// not enough replaces the older part of the conversation with a summary. It does
// the same when a model refuses a conversation because it is too long.
//
// Nothing is lost: the messages stay in the history of the run and in what is
// stored of it. They are only not sent to the model any more; see
// [llm.CompactionPart] and [llm.ToolResultPart.Stub]. With the tool of
// chat.Store.Recall the model can look things up in them.
//
// It is better not to let conversations grow for no reason: [LimitResults] keeps
// large results of tools out of the window from the start.
package compact

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"slices"
	"sync"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/internal/tokens"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/pricing"
)

// Config configures [Auto].
type Config struct {
	// At is the share of the context window that must be in use before the
	// conversation is shortened. The default is 0.85: shortening it earlier than
	// necessary costs more than it saves, because the provider's prompt cache is
	// lost with it.
	At float64
	// Tokens is a number of tokens to use instead of At.
	Tokens int
	// Target is the share of the window that should be in use afterwards. The
	// default is 0.5.
	Target float64
	// Strategies are tried in this order until the target is reached, so begin
	// with cheap ones. One that fails or has nothing to do is passed over. The
	// default is ClearResults, Summarize and Drop, each with its zero config.
	Strategies []Strategy
	// Window is the size of the context window in tokens. Set it if the model
	// runs with another one than usual, or is not known to this library; then
	// 200000 is assumed.
	Window int
	// Count counts the tokens of a text. By default they are estimated. It is
	// used for what the provider has not counted yet.
	Count func(text string) int
}

// Reason says why a conversation is shortened.
type Reason string

const (
	Full    Reason = "full"     // the threshold was reached
	TooLong Reason = "too_long" // the model has refused it
	Asked   Reason = "asked"    // see Request, Tool and Shorten
)

// Strategy is a way to shorten a conversation.
type Strategy struct {
	Name string
	// Do returns the shorter conversation, or nil if there is nothing to do. It
	// must not change the messages it is given, but replace them with copies.
	Do func(ctx context.Context, j *Job) (llm.History, error)
}

// Job is a conversation to be shortened.
type Job struct {
	History llm.History // all of it, also what models do not see any more
	Reason  Reason
	Focus   string // what matters most, in the words of who has asked
	Model   llm.Model
	Window  int // the context window of the model
	Tokens  int // how much of the window is in use
	Target  int // how much of it should be
	Now     time.Time

	count   func(string) int
	attempt int
	run     *agent.Run  // nil between runs
	last    *llm.Prompt // the last one that was sent in this run, if any
}

// Auto shortens the conversation of a run when it is about to outgrow the
// context window. It can be used more than once, for example to clear results
// at 0.6 and to summarize at 0.9.
func Auto(c Config) agent.Option {
	return func(s *agent.Setup) error {
		if c.At < 0 || c.At > 1 || c.Target < 0 || c.Target > 1 {
			return errors.New("compact.Auto: At and Target are shares between 0 and 1")
		}
		at := cmp.Or(c.At, 0.85)
		var floor, asked, attempt int
		err := s.Apply(agent.Use(agent.Hooks{
			History: func(ctx context.Context, h llm.History) (llm.History, error) {
				run := agent.RunFrom(ctx)
				st := stateOf(run)
				j := c.job(run, h)
				threshold := cmp.Or(c.Tokens, int(at*float64(j.Window)))
				attempt = 0
				switch n, focus := st.asked(); {
				case n > asked:
					asked, j.Reason, j.Focus = n, Asked, focus
				case j.Tokens >= max(threshold, floor):
					j.Reason = Full
				default:
					return h, nil
				}
				short, err := c.run(ctx, j)
				// If much is left, do not try again before there is more to gain.
				floor = j.Tokens + j.Window/10
				if short == nil {
					return h, err
				}
				return short, err
			},
			TooLong: func(ctx context.Context, h llm.History) (llm.History, error) {
				run := agent.RunFrom(ctx)
				j := c.job(run, h)
				j.Reason, j.attempt = TooLong, attempt
				// The estimate was too low or the window is smaller than thought.
				j.Target = min(j.Target, j.Tokens/2) >> attempt
				attempt++
				return c.run(ctx, j)
			},
		}))
		if err != nil {
			return err
		}
		s.Last(func(s *agent.Setup) error {
			return s.Apply(agent.Use(agent.Hooks{Request: func(ctx context.Context, p *llm.Prompt, next agent.RequestFunc) (*llm.Response, error) {
				stateOf(agent.RunFrom(ctx)).sent(p)
				return next(ctx, p)
			}}))
		})
		if s.Run() != nil {
			stateOf(s.Run()).active = true
		}
		return nil
	}
}

func (c *Config) job(run *agent.Run, h llm.History) *Job {
	st := stateOf(run)
	j := &Job{History: h, Model: run.Model(), Now: run.Runtime().Now(), run: run, last: st.prompt()}
	return j.measure(c)
}

func (j *Job) measure(c *Config) *Job {
	if j.count = c.Count; j.count == nil {
		j.count = tokens.Text
	}
	j.Window, _ = window(j.Model, c.Window)
	j.Tokens = size(j.History, j.Model, j.last, j.count)
	j.Target = int(cmp.Or(c.Target, 0.5) * float64(j.Window))
	return j
}

// run applies the strategies. It returns nil if there is nothing shorter, and
// an error only if the run cannot go on.
func (c *Config) run(ctx context.Context, j *Job) (llm.History, error) {
	run := agent.RunFrom(ctx)
	run.Emit(&Started{Reason: j.Reason, Tokens: j.Tokens, Window: j.Window})
	done := &Done{Reason: j.Reason, Before: j.Tokens}
	h, err := j.apply(ctx, c.Strategies, done)
	run.Emit(done)
	if ctx.Err() != nil {
		return nil, context.Cause(ctx)
	}
	if h == nil && j.Reason == TooLong {
		return nil, err // now this is why the run fails
	}
	return h, nil
}

func (j *Job) apply(ctx context.Context, strategies []Strategy, done *Done) (llm.History, error) {
	if strategies == nil {
		strategies = []Strategy{ClearResults(Results{}), Summarize(Summary{}), Drop(Window{})}
	}
	var errs []error
	raw := j.raw(j.History)
	for _, s := range strategies {
		if len(done.Strategies) > 0 && j.Tokens <= j.Target {
			break
		}
		short, err := s.Do(ctx, j)
		if err != nil {
			errs = append(errs, fmt.Errorf("compact: %s: %w", s.Name, err))
			if ctx.Err() != nil {
				break
			}
			continue
		}
		if short == nil {
			continue
		}
		now := j.raw(short)
		if now >= raw { // a summary can be longer than what it is about
			continue
		}
		j.Tokens = max(now, j.Tokens-(raw-now))
		j.History, raw = short, now
		done.Strategies = append(done.Strategies, s.Name)
	}
	done.After, done.Err = j.Tokens, errors.Join(errs...)
	if len(done.Strategies) == 0 {
		return nil, done.Err
	}
	return j.History, nil
}

// Shorten shortens a conversation between two runs, for example when a user
// types /compact. The focus is what matters most, and can be empty. Without
// strategies it uses those of [Auto]. If nothing can be shortened, it returns
// the conversation as it is.
func Shorten(ctx context.Context, m llm.Model, c agent.Conversation, focus string, strategies ...Strategy) (agent.Conversation, error) {
	if len(strategies) == 0 {
		strategies = []Strategy{Summarize(Summary{}), ClearResults(Results{})}
	}
	j := (&Job{History: c.Messages, Model: m, Now: time.Now(), Reason: Asked, Focus: focus}).measure(&Config{})
	h, err := j.apply(ctx, strategies, &Done{})
	if h != nil {
		c.Messages = h
	}
	return c, err
}

// View returns the messages that a model reads: those from the last summary on.
func (j *Job) View() llm.History { return j.History[j.start():] }

func (j *Job) start() int { return j.History.InView("") }

// Size returns the approximate number of tokens in some messages.
func (j *Job) Size(h llm.History) int {
	n := 0
	for _, m := range h {
		n += tokens.Message(m, j.count)
	}
	return n
}

// raw is the size of what a model reads.
func (j *Job) raw(h llm.History) int { return j.Size(h[h.InView(j.provider()):]) }

func (j *Job) provider() string { return j.Model.Info().Provider }

// Tail returns the index from which the messages have at most the given number
// of tokens. The newest message is always among them, and calls of tools are not
// separated from their results. It returns 0 if there is nothing before the tail
// that a model still reads.
func (j *Job) Tail(tokens int) int {
	first := j.start()
	if first < len(j.History) && isSummary(j.History[first]) {
		first++
	}
	tail, used := len(j.History), 0
	for tail > first {
		k := tail - 1
		if r, ok := j.History[k].(*llm.Request); ok && k > first && slices.ContainsFunc(r.Parts, isResult) {
			k--
		}
		used += j.Size(j.History[k:tail])
		if tail < len(j.History) && used > tokens>>j.attempt {
			break
		}
		tail = k
	}
	if tail == first {
		return 0
	}
	return tail
}

func isSummary(m llm.Message) bool {
	r, ok := m.(*llm.Response)
	if !ok || len(r.Parts) == 0 {
		return false
	}
	_, ok = r.Parts[0].(*llm.CompactionPart)
	return ok
}

func isResult(p llm.RequestPart) bool {
	switch p.(type) {
	case *llm.ToolResultPart, *llm.RetryPart:
		return true
	}
	return false
}

// Replace returns the conversation with a summary in front of the message at
// index i. It stands for all messages before.
func (j *Job) Replace(i int, part *llm.CompactionPart) llm.History {
	return j.replaceWith(i, &llm.Response{Parts: []llm.ResponsePart{part}})
}

func (j *Job) replaceWith(i int, r *llm.Response) llm.History {
	r.Time, r.FinishReason = j.Now, llm.FinishStop
	if j.run != nil {
		r.RunID, r.ConversationID = j.run.ID(), j.run.ConversationID()
	}
	h := slices.Insert(slices.Clone(j.History), i, llm.Message(r))
	unlink(h[i+1:])
	// The model must not forget what the application has told it about the present.
	if last, ok := h[len(h)-1].(*llm.Request); ok {
		if current := outOfSight(j.History[j.start():i], h[i+1:]); len(current) > 0 {
			last = new(*last)
			last.Parts = append(slices.Clip(last.Parts), current...)
			h[len(h)-1] = last
		}
	}
	return h
}

// outOfSight returns the latest values of what changes, as far as they are among
// the old messages and not the new ones. See [agent.State].
func outOfSight(old, new llm.History) (parts []llm.RequestPart) {
	type key struct{ source, key string }
	seen := map[key]bool{}
	each := func(h llm.History, fn func(c *llm.ContextPart)) {
		for _, m := range slices.Backward(h) {
			if r, ok := m.(*llm.Request); ok {
				for _, p := range slices.Backward(r.Parts) {
					if c, ok := p.(*llm.ContextPart); ok && c.Key != "" && !seen[key{c.Source, c.Key}] {
						seen[key{c.Source, c.Key}] = true
						fn(c)
					}
				}
			}
		}
	}
	each(new, func(*llm.ContextPart) {})
	each(old, func(c *llm.ContextPart) { parts = append(parts, c) })
	slices.Reverse(parts)
	return parts
}

// unlink replaces the responses after a change. A provider must not continue
// from what it has stored of them.
func unlink(h llm.History) {
	for i, m := range h {
		if r, ok := m.(*llm.Response); ok {
			h[i] = r.Unlinked()
		}
	}
}

// window returns the size of a model's context window and whether it is known.
func window(m llm.Model, override int) (int, bool) {
	if override > 0 {
		return override, true
	}
	info := m.Info()
	if n := info.Profile.ContextWindow; n > 0 {
		return n, true
	}
	if p, err := pricing.Default().Find(info.Provider, info.Name); err == nil && p.ContextWindow > 0 {
		return p.ContextWindow, true
	}
	return 200_000, false
}

// size returns how many tokens the next request will have. It starts from what
// the provider has counted for the last response.
func size(h llm.History, m llm.Model, last *llm.Prompt, count func(string) int) int {
	h = h[h.InView(m.Info().Provider):]
	n := 0
	for _, m := range slices.Backward(h) {
		r, ok := m.(*llm.Response)
		// With tools that ran at the provider, a request is counted several times.
		if ok && r.Usage.InputTokens > 0 && !r.IsUnlinked() && !isSummary(m) && !slices.ContainsFunc(r.Parts, isNative) {
			return n + r.Usage.InputTokens + r.Usage.OutputTokens
		}
		n += tokens.Message(m, count)
	}
	if last != nil {
		for _, i := range last.Instructions {
			n += count(i.Text)
		}
		for _, t := range last.Tools {
			n += 10 + count(t.Description)
			if t.Parameters != nil {
				n += count(t.Parameters.String())
			}
		}
	}
	return n
}

func isNative(p llm.ResponsePart) bool { _, ok := p.(*llm.NativeCallPart); return ok }

// Started is the event of a conversation that is about to be shortened.
type Started struct {
	Reason         Reason
	Tokens, Window int
}

// Done is the event of an attempt to shorten the conversation.
type Done struct {
	Reason        Reason
	Before, After int      // tokens, estimated
	Strategies    []string // those that made it shorter, if any
	Err           error    // why others failed
}

func (*Started) EventKind() string { return "compact_started" }
func (*Done) EventKind() string    { return "compact_done" }

type stateKey struct{}

// state is what the options of this package share in a run.
type state struct {
	active bool // there is an Auto
	reader bool // the model can read results that are not shown

	mu       sync.Mutex
	requests int
	focus    string
	last     *llm.Prompt
	notes    map[string]string // by ID of a call, what the model wants to read instead of the result
}

func stateOf(r *agent.Run) *state {
	return r.Value(stateKey{}, func() any { return &state{notes: map[string]string{}} }).(*state)
}

func (st *state) asked() (int, string) {
	st.mu.Lock()
	defer st.mu.Unlock()
	return st.requests, st.focus
}

func (st *state) sent(p *llm.Prompt) {
	st.mu.Lock()
	defer st.mu.Unlock()
	st.last = new(*p)
}

func (st *state) prompt() *llm.Prompt {
	st.mu.Lock()
	defer st.mu.Unlock()
	return st.last
}

func (st *state) note(callID, text string) {
	st.mu.Lock()
	defer st.mu.Unlock()
	st.notes[callID] = text
}

func (st *state) takeNotes() map[string]string {
	st.mu.Lock()
	defer st.mu.Unlock()
	notes := st.notes
	st.notes = map[string]string{}
	return notes
}

// Request has the conversation of the current run shortened before the next
// request to the model. Call it from a tool or a hook. The agent needs the
// option [Auto].
func Request(ctx context.Context, focus string) {
	st := stateOf(agent.RunFrom(ctx))
	st.mu.Lock()
	defer st.mu.Unlock()
	st.requests++
	st.focus = focus
}
