package openrouter

import (
	"context"
	"fmt"

	"github.com/ventrion/dachs/imagegen"
	"github.com/ventrion/dachs/internal/httpx"
	"github.com/ventrion/dachs/llm"
)

// Images returns a model that makes images, such as "openai/gpt-image-2".
// Input images are taken as reference. Which sizes, qualities and formats
// exist depends on the model.
func (c Client) Images(name string) imagegen.Model {
	o := c.openai()
	return &images{
		client: httpx.Client{Provider: provider, BaseURL: o.BaseURL, HTTP: o.HTTP, Header: o.Header, Authorize: o.Authorize, Classify: classify},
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

func (m *images) Images(ctx context.Context, r *imagegen.Request) (*imagegen.Result, error) {
	if r.Mask != nil {
		return nil, llm.Unsupportedf("masks for images at OpenRouter")
	}
	body := map[string]any{"model": m.name, "prompt": r.Prompt}
	for k, v := range map[string]string{
		"size": r.Size, "aspect_ratio": r.AspectRatio, "quality": r.Quality, "background": r.Background, "output_format": r.Format,
	} {
		if v != "" {
			body[k] = v
		}
	}
	for k, v := range map[string]int{"n": r.Count, "output_compression": r.Compression} {
		if v > 0 {
			body[k] = v
		}
	}
	if r.Settings.Seed != nil {
		body["seed"] = *r.Settings.Seed
	}
	if o := llm.OptionsOf[*Options](r.Settings); o != nil && o.Routing != nil {
		body["provider"] = o.Routing
	}
	var input []any
	for _, f := range r.Input {
		url := f.URL
		if len(f.Data) > 0 {
			url = f.DataURL()
		}
		if url == "" {
			return nil, llm.Unsupportedf("uploaded files as input for images; use the data or a URL")
		}
		input = append(input, map[string]any{"type": "image_url", "image_url": map[string]any{"url": url}})
	}
	if len(input) > 0 {
		body["input_references"] = input
	}

	var out struct {
		Data []struct {
			Data      []byte `json:"b64_json"`
			URL       string `json:"url"`
			MediaType string `json:"media_type"`
		} `json:"data"`
		Usage map[string]any `json:"usage"`
	}
	if _, err := m.client.JSON(ctx, httpx.Request{Path: "/images", Body: body, Settings: r.Settings, Model: m.name}, &out); err != nil {
		return nil, err
	}
	in, _ := out.Usage["prompt_tokens"].(float64)
	made, _ := out.Usage["completion_tokens"].(float64)
	res := &imagegen.Result{
		Usage:    llm.Usage{Requests: 1, InputTokens: int(in), OutputTokens: int(made), Cost: cost(out.Usage)},
		Provider: provider, Model: m.name,
	}
	for i, d := range out.Data {
		f := &llm.File{MediaType: d.MediaType, URL: d.URL}
		if len(d.Data) > 0 {
			f = llm.Data(d.Data, d.MediaType)
		}
		if f.URL == "" && len(f.Data) == 0 {
			return nil, &llm.APIError{Provider: provider, Model: m.name, Kind: llm.ErrBadResponse, Message: fmt.Sprintf("image %d is empty", i)}
		}
		res.Images = append(res.Images, imagegen.Image{File: f})
	}
	if len(res.Images) == 0 {
		return nil, &llm.APIError{Provider: provider, Model: m.name, Kind: llm.ErrBadResponse, Message: "there is no image in the response"}
	}
	return res, nil
}
