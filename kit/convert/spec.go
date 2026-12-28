package convert

import (
	"context"
	"errors"
	"fmt"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/spec"
	"github.com/ventrion/dachs/store"
	"github.com/ventrion/dachs/workspace"
)

// Register adds the ability convert_files to a registry, for agents that are
// described by a spec. Programs that a spec names run in ws; without one it
// cannot name any. s keeps what they have made, and can be nil.
//
//	{"convert_files": {"programs": {"application/pdf": ["pdftotext", "-layout", "-", "-"]}}}
func Register(r *spec.Registry, ws workspace.Workspace, s store.Store) {
	r.Add("convert_files", "Converts files that the model cannot read: documents to Markdown, images to a size and format it accepts.", func(_ context.Context, c Config) (agent.Option, error) {
		o := Options{Store: s, TextLimit: c.TextLimit, ImageSide: c.ImageSide, ImageBytes: c.ImageBytes, Converters: map[string]Converter{}}
		for mediaType, args := range c.Programs {
			if ws == nil {
				return nil, errors.New("programs need a workspace, and there is none")
			}
			if len(args) == 0 {
				return nil, fmt.Errorf("the program for %s is missing", mediaType)
			}
			o.Converters[mediaType] = Program(ws, args...)
		}
		return Files(o), nil
	})
}

// Config is what [Options] look like in a spec.
type Config struct {
	Programs   map[string][]string `json:"programs,omitempty" description:"Programs that convert a file from standard input to standard output, by media type such as application/pdf, or by its first half such as audio/"`
	TextLimit  int                 `json:"text_limit,omitzero" description:"How many characters of a document the model gets. Default 200000"`
	ImageSide  int                 `json:"image_side,omitzero" description:"How many pixels an image can be wide or high. Default 2000"`
	ImageBytes int                 `json:"image_bytes,omitzero" description:"How many bytes an image can have. Default 3750000"`
}
