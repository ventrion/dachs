package google

import (
	"context"
	"maps"
	"slices"
	"strings"

	"github.com/ventrion/dachs/imagegen"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/native"
)

// Images returns a model that makes and edits images, such as
// "gemini-3.1-flash-image". It makes one image per request. Sizes are "1K",
// "2K" and so on, together with an aspect ratio, or those of square images
// such as "1024x1024". Google has shut down the separate Imagen models.
func (c Client) Images(name string) imagegen.Model {
	return &imager{c.model(name)}
}

type imager struct{ model *model }

func (m *imager) Info() llm.Info { return m.model.Info() }

func (m *imager) Images(ctx context.Context, r *imagegen.Request) (*imagegen.Result, error) {
	id := m.Info().ID()
	switch {
	case !m.model.profile.ImageOutput:
		return nil, llm.Unsupportedf("images by %s", id)
	case r.Count > 1:
		return nil, llm.Unsupportedf("several images per request by %s", id)
	case r.Mask != nil:
		return nil, llm.Unsupportedf("a mask with %s; describe the area to change", id)
	case r.Quality != "" && r.Quality != "auto":
		return nil, llm.Unsupportedf("a choice of quality with %s; choose a size", id)
	}
	content := []llm.Content{llm.Text(r.Prompt)}
	for _, f := range r.Input {
		content = append(content, f)
	}
	settings := r.Settings
	o := options(settings)
	config := map[string]any{"responseModalities": []string{"IMAGE"}}
	maps.Copy(config, o.GenerationConfig)
	o.GenerationConfig = config
	settings.Extra = append(slices.Clone(settings.Extra), &o) // the last one counts

	resp, err := m.model.Generate(ctx, &llm.Prompt{
		Messages: []llm.Message{&llm.Request{Parts: []llm.RequestPart{&llm.UserPart{Content: content}}}},
		NativeTools: []llm.NativeTool{&native.ImageGeneration{
			Size: r.Size, AspectRatio: r.AspectRatio, Background: r.Background, Format: r.Format, Compression: r.Compression,
		}},
		Settings: settings,
	})
	if err != nil {
		return nil, err
	}
	res := &imagegen.Result{Usage: resp.Usage, Provider: resp.Provider, Model: resp.Model, ID: resp.ID, Details: resp.Details}
	for _, f := range resp.Files() {
		if strings.HasPrefix(f.MediaType, "image/") {
			res.Images = append(res.Images, imagegen.Image{File: f})
		}
	}
	if len(res.Images) > 0 {
		return res, nil
	}
	e := &llm.APIError{Provider: resp.Provider, Model: m.model.name, Kind: llm.ErrBadResponse, Message: "the response has no image"}
	if resp.FinishReason == llm.FinishContentFilter {
		e.Kind = llm.ErrContentFiltered
	}
	for _, k := range []string{"block_reason", "block_reason_message", "finish_reason", "finish_message"} {
		if s, ok := resp.Details[k].(string); ok {
			e.Message += "; " + s
		}
	}
	return nil, e
}
