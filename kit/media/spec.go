package media

import (
	"context"
	"errors"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/imagegen"
	"github.com/ventrion/dachs/kit/convert"
	"github.com/ventrion/dachs/spec"
	"github.com/ventrion/dachs/store"
	"github.com/ventrion/dachs/transcribe"
	"github.com/ventrion/dachs/workspace"
)

// Register adds the abilities media_tools and describe_files to a registry, for
// agents that are described by a spec. ws is for the tools save_file and
// send_file, and s keeps descriptions; both can be nil. The packages of the
// providers must be linked in.
//
//	{"media_tools": {"images": {"model": "openai:gpt-image-2", "quality": "high"}, "files": true}}
//	{"describe_files": {"model": "openai:gpt-5.2", "speech": {"model": "openai:whisper-1"}}}
//
// Files that these models cannot read either stay as they are. The ability
// convert_files of the package convert can take care of them, if it is named
// after describe_files.
func Register(r *spec.Registry, ws workspace.Workspace, s store.Store) {
	r.Add("media_tools", "Gives the agent tools to make images, to write down recordings, and to carry files between the conversation and the workspace.", func(_ context.Context, c toolsSpec) (agent.Option, error) {
		var o Config
		var err error
		if i := c.Images; i != nil {
			if o.Images, err = imagegen.Open(i.Model); err != nil {
				return nil, err
			}
			o.Local = i.Local
			o.Image = imagegen.Request{Size: i.Size, AspectRatio: i.AspectRatio, Quality: i.Quality, Background: i.Background, Format: i.Format, Compression: i.Compression}
		}
		if c.Speech != nil {
			if o.Speech, o.Recording, err = c.Speech.open(); err != nil {
				return nil, err
			}
		}
		if c.Files {
			if ws == nil {
				return nil, errors.New("files need a workspace, and there is none")
			}
			o.Workspace = ws
		}
		return Tools(o), nil
	})
	r.Add("describe_files", "Has other models describe images and other files, or write down recordings, if the model of the agent cannot read them.", func(ctx context.Context, c describeSpec) (agent.Option, error) {
		o := convert.Options{Only: true, Store: s, Converters: map[string]convert.Converter{}}
		if c.Model == nil && c.Speech == nil {
			return nil, errors.New("a model is missing")
		}
		if c.Model != nil {
			m, err := r.Model(ctx, *c.Model)
			if err != nil {
				return nil, err
			}
			types := c.Types
			if types == nil {
				types = []string{"image/", "application/pdf", "audio/", "video/"}
			}
			for _, t := range types {
				o.Converters[t] = Describer(m, c.Guide)
			}
		}
		if c.Speech != nil {
			m, settings, err := c.Speech.open()
			if err != nil {
				return nil, err
			}
			o.Converters["audio/"] = Transcriber(m, settings)
		}
		return convert.Files(o), nil
	})
}

type toolsSpec struct {
	Images *imageSpec  `json:"images,omitempty" description:"Lets the agent make and change images"`
	Speech *speechSpec `json:"speech,omitempty" description:"Lets the agent have recordings written down"`
	Files  bool        `json:"files,omitzero" description:"Lets the agent save files of the conversation in the workspace, and give files from there to the user"`
}

type imageSpec struct {
	Model       string `json:"model" description:"Model for images, such as openai:gpt-image-2"`
	Size        string `json:"size,omitzero" description:"Such as 1024x1024"`
	AspectRatio string `json:"aspect_ratio,omitzero" description:"Such as 16:9"`
	Quality     string `json:"quality,omitzero" description:"Such as low or high"`
	Background  string `json:"background,omitzero" enum:"transparent,opaque,auto"`
	Format      string `json:"format,omitzero" enum:"png,jpeg,webp"`
	Compression int    `json:"compression,omitzero" description:"From 1 to 100, for jpeg and webp"`
	Local       bool   `json:"local,omitzero" description:"Never uses a tool of the provider in place of the model"`
}

type speechSpec struct {
	Model      string   `json:"model" description:"Model for speech, such as openai:gpt-4o-transcribe"`
	Language   string   `json:"language,omitzero" description:"Code of the language spoken, if it is always the same"`
	Keywords   []string `json:"keywords,omitempty" description:"Names and terms that are likely to occur"`
	Timestamps bool     `json:"timestamps,omitzero" description:"Says when something was said, with models that can"`
	Diarize    bool     `json:"diarize,omitzero" description:"Says who said something, with models that can"`
}

func (s *speechSpec) open() (transcribe.Model, transcribe.Request, error) {
	m, err := transcribe.Open(s.Model)
	return m, transcribe.Request{Language: s.Language, Keywords: s.Keywords, Timestamps: s.Timestamps, Diarize: s.Diarize}, err
}

type describeSpec struct {
	Model  *spec.Model `json:"model,omitempty" description:"Model that describes files"`
	Types  []string    `json:"types,omitempty" description:"Media types it describes, or their first half. Default image/, application/pdf, audio/ and video/"`
	Guide  string      `json:"guide,omitzero" description:"Replaces the instructions for descriptions"`
	Speech *speechSpec `json:"speech,omitempty" description:"Model that writes down recordings instead"`
}
