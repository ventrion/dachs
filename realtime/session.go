// Package realtime lets people talk with an agent. The agent is an ordinary one:
// its instructions, tools, approvals, hooks, limits and history work as in any
// other run, only that the model listens and speaks.
//
//	s, err := realtime.Connect(ctx, assistant, realtime.OpenAI{Voice: "marin"})
//	if err != nil {
//		return err
//	}
//	defer s.Close()
//	go io.Copy(s, microphone)
//	go io.Copy(speaker, s)
//	for ev := range s.Events() {
//		switch ev := ev.(type) {
//		case *realtime.Heard:
//			fmt.Println("you:", ev.Text)
//		case *realtime.Said:
//			fmt.Println("assistant:", ev.Text)
//		}
//	}
//	res, err := s.Result()
//
// Write to a [Session] what the person says and read from it what the model
// says, in the format set with [Options]. When the person starts to speak while
// the model does, the session stops the model, throws away the audio that has
// not been played, and makes sure that the history only has what was heard.
//
// Tools run in the background while the conversation goes on. A call that needs
// approval waits until agent.OnPaused or [Session.Decide] settles it.
//
// The history is that of any other agent: pass the conversation of a result to
// agent.Continue to go on in writing, or that of a written conversation to
// [Connect] to go on by voice. What people have said is in it as text.
//
// The session never waits for the application. It keeps up to five minutes of
// audio and 4096 events for it, and then drops the oldest and says so with a
// [Dropped] event. An application that does not want the audio does not have to
// read it. In the other direction, Write waits for the network.
//
// Browsers and telephones are connected with [AcceptBrowser], [AcceptTwilio] and
// [Session.Join], or directly to the provider with [Answer] and [Secret]. Package
// realtimetest has a model for tests.
package realtime

import (
	"cmp"
	"context"
	"errors"
	"iter"
	"reflect"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/llm"
)

// Session is a conversation in progress. Its methods can be used from several
// goroutines, including those of tools, but only one at a time should read, and
// one range over the events. Other hooks of the agent must not use them, because
// the session waits for these.
//
// The session ends when it is closed, when its context ends, when the other side
// hangs up, when the agent has its output, or with an error. An agent whose
// output is a string can talk forever; its output is what the model said last,
// if nobody spoke after it. Other agents have an output when the model calls the
// tool that delivers it. A tool ends the session with agent.Run.SubmitOutput,
// for example to hang up; it must not call Close, which waits for the tools.
type Session[O any] struct {
	live   *live
	run    *agent.Run
	result *agent.Result[O]
}

// Connect starts a conversation between a person and the model, driven by the
// agent. The options are those of any other run. Among them, agent.Continue
// carries on a conversation, and agent.Attach gives the model something to
// respond to at once, such as llm.Text("Greet the caller."); without it, or a
// question that is still open, the model waits for the person. agent.Timeout
// limits the length of the session.
//
// A session counts as one request, and each restored connection as another one.
// Tokens, costs and tool calls are counted as they arise.
func Connect[O any](ctx context.Context, a *agent.Agent[O], m Model, opts ...agent.Option) (*Session[O], error) {
	if m == nil {
		return nil, errors.New("realtime: no model")
	}
	l := newLive(m)
	opts = append(append([]agent.Option{}, opts...), l.options())
	if reflect.TypeFor[O]().Kind() == reflect.String {
		opts = append(opts, agent.AllowEmpty()) // there may be nothing to say
	}
	stream := a.Stream(ctx, "", opts...)
	s := &Session[O]{live: l, run: stream.Run()}
	go func() {
		for ev := range stream.Events() {
			l.events.push(ev)
		}
		s.result, l.err = stream.Result()
		l.stopped()
	}()
	select {
	case <-l.ready:
	case <-l.done:
		if !l.started() {
			return nil, cmp.Or(l.err, errors.New("realtime: the agent has ended the run before the conversation"))
		}
	}
	return s, nil
}

// Run returns the handle of the agent's run, for example to cancel it. The model
// is asked to respond to messages queued with it, such as the results of
// background work: at once, or for agent.Run.FollowUp when nobody speaks.
func (s *Session[O]) Run() *agent.Run { return s.run }

// Write sends what the person says. While a lost connection is being restored,
// it keeps the last ten seconds. Once the session has ended, it fails with
// io.ErrClosedPipe.
func (s *Session[O]) Write(audio []byte) (int, error) { return s.live.mic.Write(audio) }

// Read returns what the model says, and waits for it. When the session has
// ended, it returns the rest and then io.EOF; after Close there is no rest.
//
// The session takes it that audio has been played when the next call is made,
// so a program that plays it in the background needs [Options.Unplayed], and has
// to throw away what it has on a [Said] event with Interrupted.
func (s *Session[O]) Read(audio []byte) (int, error) { return s.live.play.Read(audio) }

// Events returns what happens. Besides the events in this package there are
// those of any run: the parts of responses arrive as *llm.PartStart,
// *llm.PartDelta and *llm.PartEnd, tools as *agent.ToolStarted and
// *agent.ToolFinished, and *agent.ResponseReceived says that a response has
// become part of the history. The loop ends with the session; leaving it early
// does not end the session.
func (s *Session[O]) Events() iter.Seq[agent.Event] { return s.live.events.all() }

// Send gives the model a message, such as a text the person has typed or an
// image, and asks for a response. If the model is speaking, the response comes
// after it; call Interrupt before to have it at once.
func (s *Session[O]) Send(ctx context.Context, content ...llm.Content) error {
	return s.live.send(ctx, content, true)
}

// Add is like Send, but does not ask for a response. The model knows of it when
// it responds the next time.
func (s *Session[O]) Add(ctx context.Context, content ...llm.Content) error {
	return s.live.send(ctx, content, false)
}

// Show gives the model an image to look at which does not become part of the
// history, such as a frame of a video. Once a second is enough.
func (s *Session[O]) Show(ctx context.Context, image *llm.File) error {
	return s.live.show(ctx, image)
}

// Commit ends the turn of the person and has the model respond. It is only for
// sessions with Turns.Manual.
func (s *Session[O]) Commit(ctx context.Context) error { return s.live.do(ctx, s.live.commit) }

// Interrupt stops the model. The history keeps what has been heard.
func (s *Session[O]) Interrupt(ctx context.Context) error { return s.live.do(ctx, s.live.hush) }

// Refresh works out the instructions and tools of the agent anew, which
// otherwise happens after tools have been called, and sends the changes to the
// model. While tools are running, it waits for them. If the provider cannot
// change instructions and tools, the session connects again.
func (s *Session[O]) Refresh(ctx context.Context) error {
	return s.live.do(ctx, func(context.Context) error { s.live.restep = true; return nil })
}

// Switch continues the conversation with another model, or with the same one
// and other settings such as the voice. If it fails, or the context ends before
// there is a connection, the session goes on with the model it had.
func (s *Session[O]) Switch(ctx context.Context, m Model) error { return s.live.change(ctx, m) }

// Decide settles tool calls that wait for approval or a result, which an
// *agent.CallsPending event has announced and no agent.OnPaused has settled.
func (s *Session[O]) Decide(d agent.Decisions) error { return s.live.approvals.decide(d) }

// Conversation returns the conversation so far, including what is being said.
func (s *Session[O]) Conversation() agent.Conversation {
	h, ok := s.live.look()
	c := s.run.Conversation()
	if ok {
		c.Messages = h
	}
	return c
}

// Result waits for the end of the session and returns its outcome. If the
// session has failed, the conversation so far is in the *agent.RunError.
func (s *Session[O]) Result() (*agent.Result[O], error) {
	<-s.live.done
	return s.result, s.live.err
}

// Close ends the session and waits until everything has stopped. Tools that are
// still running are cancelled. It returns the error of the session, if any.
func (s *Session[O]) Close() error {
	s.live.closed.Do(func() { close(s.live.closing) })
	<-s.live.done
	return s.live.err
}
