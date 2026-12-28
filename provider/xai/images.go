package xai

import (
	"context"

	"github.com/ventrion/dachs/imagegen"
	"github.com/ventrion/dachs/internal/httpx"
	"github.com/ventrion/dachs/llm"
)

// Images returns a model that makes and edits images, such as
// "grok-imagine-image". Sizes are "1k", "1.5k" and "2k".
func (c Client) Images(name string) imagegen.Model {
	return &images{
		client: httpx.Client{Provider: provider, BaseURL: c.baseURL(), HTTP: c.HTTP, Header: c.Header, Authorize: httpx.Bearer(c.Key, keyVariable), Classify: classify},
		name:   name,
	}
}

type images struct {
	client httpx.Client
	name   string
}

func (m *images) Info() llm.Info {
	return llm.Info{Provider: provider, Name: m.name, Profile: llm.Profile{ImageOutput: true, InputTypes: []string{"image/"}}}
}

// ticksPerDollar is the unit in which xAI reports costs.
const ticksPerDollar = 1e10

func (m *images) Images(ctx context.Context, r *imagegen.Request) (*imagegen.Result, error) {
	for name, set := range map[string]bool{
		"a mask": r.Mask != nil, "a quality": r.Quality != "", "a background": r.Background != "", "a format": r.Format != "", "a compression": r.Compression > 0, "a seed": r.Settings.Seed != nil,
	} {
		if set {
			return nil, llm.Unsupportedf("%s for images by %s", name, m.Info().ID())
		}
	}
	body := map[string]any{"model": m.name, "prompt": r.Prompt, "response_format": "b64_json"}
	if r.Count > 0 {
		body["n"] = r.Count
	}
	if r.Size != "" {
		body["resolution"] = r.Size
	}
	if r.AspectRatio != "" {
		body["aspect_ratio"] = r.AspectRatio
	}
	var input []any
	for _, f := range r.Input {
		switch {
		case f.ID != "" && f.Provider != provider:
			return nil, llm.Unsupportedf("a file uploaded to %s with %s", f.Provider, m.Info().ID())
		case f.ID != "":
			input = append(input, map[string]any{"file_id": f.ID})
		case len(f.Data) > 0:
			input = append(input, map[string]any{"url": f.DataURL()})
		default:
			input = append(input, map[string]any{"url": f.URL})
		}
	}
	path := "/images/generations"
	switch len(input) {
	case 0:
	case 1:
		path, body["image"] = "/images/edits", input[0]
	default:
		path, body["images"] = "/images/edits", input
	}

	var out struct {
		Data []struct {
			Data      []byte `json:"b64_json"`
			URL       string `json:"url"`
			MediaType string `json:"mime_type"`
		} `json:"data"`
		Usage struct {
			Ticks  float64 `json:"cost_in_usd_ticks"`
			Input  int     `json:"input_tokens"`
			Output int     `json:"output_tokens"`
		} `json:"usage"`
	}
	if _, err := m.client.JSON(ctx, httpx.Request{Path: path, Body: body, Settings: r.Settings, Model: m.name}, &out); err != nil {
		return nil, err
	}
	res := &imagegen.Result{
		Usage:    llm.Usage{Requests: 1, InputTokens: out.Usage.Input, OutputTokens: out.Usage.Output, Cost: out.Usage.Ticks / ticksPerDollar},
		Provider: provider, Model: m.name,
	}
	for _, d := range out.Data {
		switch {
		case len(d.Data) > 0:
			res.Images = append(res.Images, imagegen.Image{File: llm.Data(d.Data, d.MediaType)})
		case d.URL != "":
			res.Images = append(res.Images, imagegen.Image{File: &llm.File{URL: d.URL, MediaType: d.MediaType}})
		}
	}
	if len(out.Data) > 0 && len(res.Images) == 0 { // the places of images that were moderated stay empty
		return nil, &llm.APIError{Provider: provider, Model: m.name, Kind: llm.ErrContentFiltered, Message: "all images were held back"}
	}
	if len(res.Images) == 0 {
		return nil, &llm.APIError{Provider: provider, Model: m.name, Kind: llm.ErrBadResponse, Message: "there is no image in the response"}
	}
	return res, nil
}
