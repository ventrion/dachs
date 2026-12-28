// Package realtimetest has a model for testing voice agents without a provider.
//
// [Script] plays both the person and the model. A test connects an agent to it
// and looks at what happens:
//
//	m := realtimetest.Script(
//		realtimetest.Hear("What is the weather in Oslo?"),
//		realtimetest.Call("weather", `{"city":"Oslo"}`),
//		realtimetest.Say("It is raining."),
//		realtimetest.HangUp(),
//	)
//	s, err := realtime.Connect(ctx, weatherAgent, m)
//	...
//	res, err := s.Result()
//
// Steps of the model wait until it has been asked to respond, so a script stops
// at the point where the agent does something else than expected. In a bubble of
// testing/synctest, that and all waiting take no time.
package realtimetest

import (
	"context"
	"fmt"
	"io"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/realtime"
)

// Word is how long each word of [Say] takes.
const Word = 500 * time.Millisecond

// Step is one entry of a [Script]. It says what happens with Conn.Signal, and
// can wait for the session. Its signals are delivered when it returns. An error
// ends the connection, and the script continues when the session connects again.
type Step func(ctx context.Context, c *Conn) error

// Model is a realtime model for tests. It records what the session tells it.
type Model struct {
	// ModelInfo is what Info returns.
	ModelInfo llm.Info
	// Hears and Speaks are the formats of the audio.
	Hears, Speaks realtime.Format
	// Refuse, if it is set, is asked for an error whenever the session calls a
	// method of the connection, given its name. "Connect" is one, too.
	Refuse func(method string) error

	mu      sync.Mutex
	steps   []Step
	configs []*realtime.Config
	sent    []llm.RequestPart
	cuts    []realtime.Cut
	audio   []byte
	calls   int
}

// Script returns a model that goes through the steps in order. After the last
// one it is silent until the session is closed.
func Script(steps ...Step) *Model {
	return &Model{ModelInfo: llm.Info{Provider: "test", Name: "voice", Profile: agenttest.Profile()}, steps: steps}
}

// Info implements realtime.Model.
func (m *Model) Info() llm.Info { return m.ModelInfo }

// Connect implements realtime.Model.
func (m *Model) Connect(ctx context.Context, c *realtime.Config) (realtime.Conn, error) {
	if err := m.refuse("Connect"); err != nil {
		return nil, err
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	m.configs = append(m.configs, c)
	return &Conn{Config: c, model: m, changed: make(chan struct{}), closed: make(chan struct{})}, nil
}

func (m *Model) refuse(method string) error {
	if m.Refuse == nil {
		return nil
	}
	return m.Refuse(method)
}

// Configs returns what the model was given each time the session has connected.
func (m *Model) Configs() []*realtime.Config {
	m.mu.Lock()
	defer m.mu.Unlock()
	return slices.Clone(m.configs)
}

// Sent returns what the session has added to the conversation, such as the
// results of tools.
func (m *Model) Sent() []llm.RequestPart {
	m.mu.Lock()
	defer m.mu.Unlock()
	return slices.Clone(m.sent)
}

// Cuts returns what the model was told about how much was heard of its speech.
func (m *Model) Cuts() []realtime.Cut {
	m.mu.Lock()
	defer m.mu.Unlock()
	return slices.Clone(m.cuts)
}

// Audio returns everything the model has heard.
func (m *Model) Audio() []byte {
	m.mu.Lock()
	defer m.mu.Unlock()
	return slices.Clone(m.audio)
}

// Conn is a connection to a [Model].
type Conn struct {
	Config *realtime.Config

	model  *Model
	closed chan struct{}
	once   sync.Once

	mu        sync.Mutex
	changed   chan struct{} // closed when the session does something
	asked     bool          // by the session
	due       bool          // because of what the person said
	committed bool
	speaking  bool
	queue     []*realtime.Signal
}

// Signal has the session receive signals.
func (c *Conn) Signal(signals ...*realtime.Signal) {
	c.mu.Lock()
	defer c.mu.Unlock()
	for _, s := range signals {
		if s.Kind == realtime.TurnTaken && s.Responds {
			c.due = true
		}
	}
	c.queue = append(c.queue, signals...)
}

// Asked waits until the model has been asked to respond.
func (c *Conn) Asked(ctx context.Context) error { return c.wait(ctx, &c.asked, &c.due) }

// Committed waits until the session has ended the turn of the person.
func (c *Conn) Committed(ctx context.Context) error { return c.wait(ctx, &c.committed) }

func (c *Conn) wait(ctx context.Context, flags ...*bool) error {
	for {
		c.mu.Lock()
		done, changed := false, c.changed
		for _, f := range flags {
			done, *f = done || *f, false
		}
		c.mu.Unlock()
		if done {
			return nil
		}
		select {
		case <-changed:
		case <-c.closed:
			return io.ErrClosedPipe
		case <-ctx.Done():
			return context.Cause(ctx)
		}
	}
}

func (c *Conn) set(fn func()) {
	c.mu.Lock()
	defer c.mu.Unlock()
	fn()
	close(c.changed)
	c.changed = make(chan struct{})
}

// Formats implements realtime.Conn.
func (c *Conn) Formats() (hears, speaks realtime.Format, ok bool) {
	return c.model.Hears, c.model.Speaks, true
}

// Receive implements realtime.Conn.
func (c *Conn) Receive(ctx context.Context) (*realtime.Signal, error) {
	for {
		c.mu.Lock()
		if len(c.queue) > 0 {
			s := c.queue[0]
			c.queue = c.queue[1:]
			c.mu.Unlock()
			return s, nil
		}
		c.mu.Unlock()

		c.model.mu.Lock()
		var step Step
		if len(c.model.steps) > 0 {
			step = c.model.steps[0]
		}
		c.model.mu.Unlock()
		if step == nil {
			select {
			case <-c.closed:
				return nil, io.ErrClosedPipe
			case <-ctx.Done():
				return nil, context.Cause(ctx)
			}
		}
		err := step(ctx, c)
		select {
		case <-c.closed: // the next connection has to take the step again
			return nil, io.ErrClosedPipe
		default:
		}
		c.model.mu.Lock()
		c.model.steps = c.model.steps[1:]
		c.model.mu.Unlock()
		if err != nil {
			return nil, err
		}
	}
}

// Audio implements realtime.Conn.
func (c *Conn) Audio(_ context.Context, audio []byte) error {
	c.model.mu.Lock()
	c.model.audio = append(c.model.audio, audio...)
	c.model.mu.Unlock()
	return c.model.refuse("Audio")
}

// Commit implements realtime.Conn.
func (c *Conn) Commit(context.Context) error {
	c.set(func() { c.committed = true })
	return c.model.refuse("Commit")
}

// Add implements realtime.Conn.
func (c *Conn) Add(_ context.Context, parts []llm.RequestPart, respond bool) error {
	if err := c.model.refuse("Add"); err != nil {
		return err
	}
	c.model.mu.Lock()
	c.model.sent = append(c.model.sent, parts...)
	c.model.mu.Unlock()
	if respond {
		c.set(func() { c.asked = true })
	}
	return nil
}

// Show implements realtime.Conn.
func (c *Conn) Show(ctx context.Context, image *llm.File) error {
	if err := c.model.refuse("Show"); err != nil {
		return err
	}
	return c.Add(ctx, []llm.RequestPart{&llm.UserPart{Content: []llm.Content{image}}}, false)
}

// Interrupt implements realtime.Conn.
func (c *Conn) Interrupt(_ context.Context, heard []realtime.Cut) error {
	c.set(func() { c.asked = false })
	c.model.mu.Lock()
	c.model.cuts = append(c.model.cuts, heard...)
	c.model.mu.Unlock()
	return c.model.refuse("Interrupt")
}

// Update implements realtime.Conn.
func (c *Conn) Update(_ context.Context, p *llm.Prompt) error {
	if err := c.model.refuse("Update"); err != nil {
		return err
	}
	c.model.mu.Lock()
	defer c.model.mu.Unlock()
	next := *c.Config
	next.Prompt = p
	c.model.configs = append(c.model.configs, &next)
	return nil
}

// Close implements realtime.Conn.
func (c *Conn) Close() error {
	c.once.Do(func() { close(c.closed) })
	return nil
}

func (c *Conn) id(kind string) string {
	c.model.mu.Lock()
	defer c.model.mu.Unlock()
	c.model.calls++
	return fmt.Sprintf("%s_%d", kind, c.model.calls)
}

// Speak is a step in which the person begins to speak, which interrupts the
// model. What they say comes with [Hear].
func Speak() Step {
	return func(_ context.Context, c *Conn) error {
		c.speaking = true
		c.Signal(&realtime.Signal{Kind: realtime.SpeechBegins})
		return nil
	}
}

// Hear is a step in which the person says something. If the turns are ended by
// hand, it waits for that.
func Hear(text string) Step {
	return func(ctx context.Context, c *Conn) error {
		id := c.id("turn")
		if c.Config.Turns.Manual {
			if err := c.Committed(ctx); err != nil {
				return err
			}
		} else {
			if !c.speaking {
				c.Signal(&realtime.Signal{Kind: realtime.SpeechBegins})
			}
			c.speaking = false
			c.Signal(&realtime.Signal{Kind: realtime.SpeechEnds})
		}
		c.Signal(&realtime.Signal{Kind: realtime.TurnTaken, Item: id, Responds: true})
		if !c.Config.NoTranscript {
			c.Signal(&realtime.Signal{Kind: realtime.Transcript, Item: id, Text: text, Final: true})
		}
		return nil
	}
}

// Say is a step in which the model speaks. The audio is silence of the length
// of [Word] for each word, and arrives at once.
func Say(text string) Step {
	return func(ctx context.Context, c *Conn) error {
		if err := c.Asked(ctx); err != nil {
			return err
		}
		if c.Config.TextOutput {
			return write(c, text)
		}
		item := c.id("speech")
		c.Signal(&realtime.Signal{Kind: realtime.ResponseBegins})
		for word := range strings.SplitAfterSeq(text, " ") {
			c.Signal(
				&realtime.Signal{Kind: realtime.SpeechText, Item: item, Text: word},
				&realtime.Signal{Kind: realtime.Speech, Item: item, Audio: make([]byte, c.model.Speaks.Bytes(Word))})
		}
		c.end(nil)
		return nil
	}
}

// Write is a step in which the model answers in text.
func Write(text string) Step {
	return func(ctx context.Context, c *Conn) error {
		if err := c.Asked(ctx); err != nil {
			return err
		}
		return write(c, text)
	}
}

func write(c *Conn, text string) error {
	item := c.id("text")
	c.Signal(&realtime.Signal{Kind: realtime.ResponseBegins})
	for word := range strings.SplitAfterSeq(text, " ") {
		c.Signal(&realtime.Signal{Kind: realtime.Text, Item: item, Text: word})
	}
	c.end(nil)
	return nil
}

// Call is a step in which the model calls a tool. args is JSON. The ID of the
// call is "call_" and the name of the tool.
func Call(tool, args string) Step { return Parts(agenttest.ToolCall(tool, args)) }

// Parts is a step in which the model responds with parts other than speech, such
// as several tool calls from agenttest.ToolCall.
func Parts(parts ...llm.ResponsePart) Step {
	return func(ctx context.Context, c *Conn) error {
		if err := c.Asked(ctx); err != nil {
			return err
		}
		c.Signal(&realtime.Signal{Kind: realtime.ResponseBegins})
		for _, p := range parts {
			c.Signal(&realtime.Signal{Kind: realtime.Part, Part: p})
		}
		c.end(nil)
		return nil
	}
}

// Fail is a step in which the model does not manage to respond.
func Fail(err error) Step {
	return func(ctx context.Context, c *Conn) error {
		if err := c.Asked(ctx); err != nil {
			return err
		}
		c.Signal(&realtime.Signal{Kind: realtime.ResponseBegins})
		c.end(err)
		return nil
	}
}

func (c *Conn) end(err error) {
	c.Signal(&realtime.Signal{Kind: realtime.ResponseEnds, Err: err, Response: &llm.Response{Usage: llm.Usage{InputTokens: 10, OutputTokens: 5}}})
}

// Pause is a step in which nothing happens for a while.
func Pause(d time.Duration) Step {
	return func(ctx context.Context, c *Conn) error {
		select {
		case <-time.After(d):
		case <-c.closed:
		case <-ctx.Done():
		}
		return nil
	}
}

// Drop is a step in which the connection breaks with an error.
func Drop(err error) Step {
	return func(context.Context, *Conn) error { return err }
}

// HangUp is a step in which the other side ends the conversation.
func HangUp() Step { return Drop(io.EOF) }
