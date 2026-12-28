package realtime

import (
	"context"
	"time"

	"github.com/ventrion/dachs/llm"
)

// Model is a model that listens and speaks: [OpenAI], [Azure], [VoiceLive],
// [Gemini], [XAI], [ElevenLabs], or one for tests from package realtimetest.
type Model interface {
	// Info describes the model. Its profile says which native tools and files
	// it can take.
	Info() llm.Info
	// Connect starts a conversation. The context only limits how long that may
	// take, not the life of the connection.
	Connect(ctx context.Context, c *Config) (Conn, error)
}

// Config is what a [Model] needs to know to start a conversation.
type Config struct {
	// Options has no zero values where the documentation names a default.
	Options
	// Prompt has the instructions, the tools, the settings, and the
	// conversation so far, which the model has to know but not to answer.
	Prompt *llm.Prompt
	// Lost is the connection that this one replaces, if the conversation is the
	// same and the model has not changed. A provider that keeps conversations
	// for a while can pick it up from there.
	Lost Conn
	// Unsent is what Lost has not been given any more. It is at the end of the
	// conversation in Prompt, too.
	Unsent []llm.RequestPart
	// Restores is set if the session has been talking with this model already,
	// and only needs another connection. Files in the conversation that the model
	// cannot take must not be an error then, but be replaced by a note.
	Restores bool
}

// Conn is a conversation with a [Model]. The session calls Receive from one
// goroutine; the other methods may be called at the same time from others.
//
// A provider may lack an ability. Its method then returns an error that wraps
// llm.ErrUnsupported.
type Conn interface {
	// Formats returns the format of the audio the model hears and speaks. ok is
	// false if the audio takes another way, such as WebRTC, so that it never
	// passes through the session.
	Formats() (hears, speaks Format, ok bool)

	// Receive returns what happens next. An error means that the connection is
	// lost: io.EOF if the other side has ended the conversation, an error with
	// a kind such as llm.ErrAuth if it is no use to connect again.
	Receive(ctx context.Context) (*Signal, error)

	// Audio sends what the person says. The slice must not be kept.
	Audio(ctx context.Context, audio []byte) error
	// Commit ends the turn of the person and asks the model to answer, if
	// Turns.Manual is set.
	Commit(ctx context.Context) error
	// Add adds to the conversation, and asks the model to respond if respond is
	// set. If the model is speaking, it responds once it has finished. Without
	// parts it only asks.
	Add(ctx context.Context, parts []llm.RequestPart, respond bool) error
	// Show gives the model an image to look at that is not a message, such as a
	// frame of a video.
	Show(ctx context.Context, image *llm.File) error
	// Interrupt stops the response in progress and tells the model how much
	// has been heard of what it has said. The session also calls it after every
	// Interrupted, and unless Turns.Uninterrupted is set after every
	// SpeechBegins, when the provider has stopped the response already.
	Interrupt(ctx context.Context, heard []Cut) error
	// Update replaces the instructions and tools by those of the prompt.
	Update(ctx context.Context, p *llm.Prompt) error

	// Close ends the conversation. Receive returns an error afterwards.
	Close() error
}

// Cut says how much was heard of something the model said.
type Cut struct {
	Item  string // [Signal.Item] of the audio
	Heard time.Duration
}

// SignalKind says what a [Signal] is about.
type SignalKind int

const (
	// SpeechBegins says that the person has begun to speak. Offset is set.
	SpeechBegins SignalKind = iota + 1
	// SpeechEnds says that the person has stopped speaking. Offset is set.
	SpeechEnds
	// TurnTaken says that what the person said is now part of the conversation
	// as Item. Responds says whether the model answers it by itself.
	TurnTaken
	// Transcript brings everything understood so far of what the person said in
	// Item. If Final is set, that seems to be all; Err says why it is missing.
	Transcript

	// ResponseBegins says that the model has begun to respond.
	ResponseBegins
	// Speech brings Audio, and SpeechText more of its transcript.
	Speech
	SpeechText
	// Text brings more of an answer in text.
	Text
	// Part brings a complete part: a tool call, or the use of a native tool.
	Part
	// ResponseEnds brings what else there is to know about a response:
	// its State, FinishReason, Usage and so on, without parts. If it has
	// failed, Err says why.
	ResponseEnds

	// CallsCancelled says that the results of Calls are no longer wanted.
	CallsCancelled
	// Interrupted says that the model has stopped because the person spoke.
	Interrupted
	// Truncated says that the provider, which plays the audio itself, has
	// cut Item after Offset.
	Truncated
	// Played says that the provider has played everything the model said.
	Played
	// Expiring says that the connection will end soon.
	Expiring
	// Problem brings an Err that does not end the conversation.
	Problem
)

// Signal is something that happens in a conversation with a [Model]. Kind says
// which of the other fields are set.
type Signal struct {
	Kind SignalKind
	// Item identifies the turn of the person, or the piece of a response.
	Item     string
	Text     string
	Audio    []byte
	Offset   time.Duration // in the audio sent, or in the audio of an item
	Final    bool
	Responds bool
	Part     llm.ResponsePart
	Response *llm.Response
	Calls    []string
	Err      error
}
