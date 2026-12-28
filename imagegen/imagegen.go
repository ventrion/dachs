// Package imagegen creates and edits images.
//
// It is for models that do nothing else. An agent gets images from a chat
// model with the native tool ImageGeneration, or with an output type *llm.File.
package imagegen

import (
	"context"

	"github.com/ventrion/dachs/internal/registry"
	"github.com/ventrion/dachs/llm"
)

// Model makes images from a description. Implementations are safe for
// concurrent use.
type Model interface {
	Info() llm.Info
	Images(ctx context.Context, r *Request) (*Result, error)
}

// Request describes the images to make. Models refuse what they do not
// support, with an error that wraps llm.ErrUnsupported.
type Request struct {
	Prompt string
	// Input holds images to edit or to take as reference.
	Input []*llm.File
	// Mask marks with transparency which part of the first input to change.
	Mask *llm.File

	Count       int    // 0 means 1
	Size        string // such as "1024x1024" or "auto"
	AspectRatio string // such as "16:9"
	Quality     string // such as "low", "high" or "auto"
	Background  string // "transparent", "opaque" or "auto"
	Format      string // "png", "jpeg" or "webp"
	Compression int    // 1 to 100, for jpeg and webp

	// Settings provides Headers, Body, Timeout, Seed and Extra.
	Settings llm.Settings
}

// Result holds the images made.
type Result struct {
	Images []Image
	Usage  llm.Usage

	Provider string
	Model    string
	ID       string
	Details  map[string]any
}

// Image is a generated image.
type Image struct {
	*llm.File
	// RevisedPrompt is what the model made of the prompt, if it says so.
	RevisedPrompt string
}

var models = registry.Registry[Model]{Package: "imagegen"}

// Register makes a provider available to [Open]. Provider packages call it
// from an init function. It panics if the name is taken.
func Register(provider string, open func(name string) (Model, error)) {
	models.Register(provider, open)
}

// Providers returns the names of the registered providers.
func Providers() []string { return models.Providers() }

// Open returns the model with an ID such as "openai:gpt-image-2". The
// provider's package must be linked in.
func Open(id string) (Model, error) { return models.Open(id) }
