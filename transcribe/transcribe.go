// Package transcribe turns recorded speech into text.
package transcribe

import (
	"context"
	"time"

	"github.com/ventrion/dachs/internal/registry"
	"github.com/ventrion/dachs/llm"
)

// Model writes down what is said in a recording. Implementations are safe for
// concurrent use.
type Model interface {
	Info() llm.Info
	Transcribe(ctx context.Context, r *Request) (*Result, error)
}

// Request is a recording with hints for its transcription. Models refuse what
// they do not support, with an error that wraps llm.ErrUnsupported.
type Request struct {
	Audio *llm.File
	// Language is the ISO 639-1 code of the language spoken, if it is known.
	Language string
	// OtherLanguages are further languages that may occur.
	OtherLanguages []string
	// Prompt gives context or continues an earlier transcript.
	Prompt string
	// Keywords are names and terms that are likely to occur.
	Keywords []string
	// Timestamps asks for Segments and Words, with models that have them.
	Timestamps bool
	// Diarize asks who says what, with models that can tell speakers apart.
	Diarize bool
	// Settings provides Headers, Body, Timeout, Temperature and Extra.
	Settings llm.Settings
}

// Result is a transcript.
type Result struct {
	Text string
	// Language is a code such as "en", if it is known.
	Language string
	Duration time.Duration
	Segments []Segment
	Words    []Segment
	Usage    llm.Usage

	Provider string
	Model    string
	ID       string
	Details  map[string]any
}

// Segment is a stretch of speech.
type Segment struct {
	Text       string
	Start, End time.Duration
	Speaker    string // empty if not known
}

var models = registry.Registry[Model]{Package: "transcribe"}

// Register makes a provider available to [Open]. Provider packages call it
// from an init function. It panics if the name is taken.
func Register(provider string, open func(name string) (Model, error)) {
	models.Register(provider, open)
}

// Providers returns the names of the registered providers.
func Providers() []string { return models.Providers() }

// Open returns the model with an ID such as "openai:gpt-4o-transcribe". The
// provider's package must be linked in.
func Open(id string) (Model, error) { return models.Open(id) }
