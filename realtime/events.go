package realtime

import (
	"iter"
	"slices"
	"sync"
	"time"

	"github.com/ventrion/dachs/agent"
)

// SpeechStarted says that the person has begun to speak.
type SpeechStarted struct{}

// SpeechStopped says that the person has stopped speaking.
type SpeechStopped struct{}

// Heard is what the person has said in a turn, as far as it is understood. It
// grows and can change until Final is set.
type Heard struct {
	Text  string
	Final bool
}

// Said is what the model has said in a response, once it is known how much of it
// the person has heard. If they, or [Session.Interrupt], have cut it off,
// Interrupted is set, and a player that has audio left has to throw it away.
type Said struct {
	Text        string
	Interrupted bool
}

// Reconnected says that there is a new connection to the model.
type Reconnected struct {
	Err   error // that ended the last one, or nil if the session did
	After time.Duration
}

// Trouble reports an error that does not end the session, such as a response
// that has failed.
type Trouble struct{ Err error }

// Dropped says that the application has not taken what the session has for it
// fast enough. The oldest events, or the oldest audio, are gone.
type Dropped struct {
	Events int
	Audio  time.Duration
}

func (*SpeechStarted) EventKind() string { return "speech_started" }
func (*SpeechStopped) EventKind() string { return "speech_stopped" }
func (*Heard) EventKind() string         { return "heard" }
func (*Said) EventKind() string          { return "said" }
func (*Reconnected) EventKind() string   { return "reconnected" }
func (*Trouble) EventKind() string       { return "trouble" }
func (*Dropped) EventKind() string       { return "dropped" }

const maxEvents = 4096

// events keeps what has happened until the application asks for it.
type events struct {
	mu    sync.Mutex
	cond  sync.Cond
	list  []agent.Event
	lost  int
	ended bool
	// announce reports whether pending calls are news.
	announce func([]agent.PendingCall) bool
}

func (e *events) push(ev agent.Event) {
	switch ev := ev.(type) {
	case *agent.ResponseReceived:
		if len(ev.Response.Parts) == 0 {
			return // it only made the agent prepare another step
		}
	case *agent.CallsPending:
		if !e.announce(ev.Calls) {
			return
		}
	}
	e.mu.Lock()
	if len(e.list) == maxEvents {
		e.list = slices.Delete(e.list, 0, maxEvents/8)
		e.lost += maxEvents / 8
	}
	e.list = append(e.list, ev)
	e.mu.Unlock()
	e.cond.Signal()
}

func (e *events) end() {
	e.mu.Lock()
	e.ended = true
	e.mu.Unlock()
	e.cond.Broadcast()
}

func (e *events) all() iter.Seq[agent.Event] {
	return func(yield func(agent.Event) bool) {
		for {
			e.mu.Lock()
			for len(e.list) == 0 && !e.ended {
				e.cond.Wait()
			}
			if len(e.list) == 0 {
				e.mu.Unlock()
				return
			}
			var ev agent.Event
			if e.lost > 0 {
				ev, e.lost = &Dropped{Events: e.lost}, 0
			} else {
				ev, e.list = e.list[0], e.list[1:]
			}
			e.mu.Unlock()
			if !yield(ev) {
				return
			}
		}
	}
}
