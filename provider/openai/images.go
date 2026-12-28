package openai

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"maps"

	"github.com/ventrion/dachs/imagegen"
	"github.com/ventrion/dachs/internal/httpx"
	"github.com/ventrion/dachs/internal/safehttp"
	"github.com/ventrion/dachs/llm"
)

// Images returns a model that only makes images, such as gpt-image-2. Set
// parameters that imagegen.Request does not have, such as moderation or
// input_fidelity, with Settings.Body.
func (c Client) Images(model string) imagegen.Model {
	m := &images{client: c.http(), name: model}
	m.client.Classify = func(e *llm.APIError) {
		if e.Code == "moderation_blocked" {
			e.Kind = llm.ErrContentFiltered
		}
	}
	return m
}

type images struct {
	client *httpx.Client
	name   string
	fetch  safehttp.Fetcher
}

func (m *images) Info() llm.Info {
	return llm.Info{Provider: m.client.Provider, Name: m.name, Profile: llm.Profile{ImageOutput: true, InputTypes: []string{"image/"}}}
}

var (
	// fixedSizes are the only ones of the first generation of models.
	fixedSizes = map[string]string{"1:1": "1024x1024", "2:3": "1024x1536", "3:2": "1536x1024"}
	// freeSizes are sizes of about a megapixel for models that can make any
	// size with edges that are multiples of 16.
	freeSizes = map[string]string{
		"1:1": "1024x1024", "1:2": "704x1408", "2:1": "1408x704", "2:3": "832x1248", "3:2": "1248x832", "3:4": "864x1152", "4:3": "1152x864",
		"4:5": "896x1120", "5:4": "1120x896", "9:16": "720x1280", "16:9": "1280x720", "9:19.5": "672x1456", "19.5:9": "1456x672",
		"9:20": "720x1600", "20:9": "1600x720", "21:9": "1568x672",
	}
)

// imageSize returns the size to ask for to get an aspect ratio. The model may
// be empty for the one OpenAI uses by default.
func imageSize(model, ratio string) (string, error) {
	var sizes map[string]string
	switch {
	case hasPrefix(model, "gpt-image-2"):
		sizes = freeSizes
	case model == "" || hasPrefix(model, "gpt-image-1", "chatgpt-image-"):
		sizes = fixedSizes
	}
	if s := sizes[ratio]; s != "" {
		return s, nil
	}
	return "", llm.Unsupportedf("images with the aspect ratio %s with %s; set a size instead", ratio, cmp.Or(model, "this model"))
}

func (m *images) Images(ctx context.Context, r *imagegen.Request) (*imagegen.Result, error) {
	if r.Mask != nil && len(r.Input) == 0 {
		return nil, errors.New("a mask needs an image it belongs to")
	}
	if r.Settings.Seed != nil {
		return nil, llm.Unsupportedf("a seed for images by %s", m.Info().ID())
	}
	size := r.Size
	if size == "" && r.AspectRatio != "" {
		var err error
		if size, err = imageSize(m.name, r.AspectRatio); err != nil {
			return nil, err
		}
	}
	params := map[string]any{"model": m.name, "prompt": r.Prompt}
	for k, v := range map[string]string{
		"size": size, "quality": r.Quality, "background": r.Background, "output_format": r.Format, "user": options(r.Settings).User,
	} {
		if v != "" {
			params[k] = v
		}
	}
	for k, v := range map[string]int{"n": r.Count, "output_compression": r.Compression} {
		if v > 0 {
			params[k] = v
		}
	}
	req := httpx.Request{Path: "/images/generations", Body: params, Settings: r.Settings, Model: m.name}
	if len(r.Input) > 0 {
		form := httpx.NewForm()
		maps.Copy(params, r.Settings.Body)
		for k, v := range params {
			form.Field(k, v)
		}
		for i, f := range r.Input {
			if err := m.attach(ctx, form, "image[]", fmt.Sprintf("image-%d", i), f); err != nil {
				return nil, err
			}
		}
		if r.Mask != nil {
			if err := m.attach(ctx, form, "mask", "mask", r.Mask); err != nil {
				return nil, err
			}
		}
		var err error
		if req, err = form.Request(httpx.Request{Path: "/images/edits", Settings: r.Settings, Model: m.name}); err != nil {
			return nil, err
		}
	}

	var out struct {
		Data []struct {
			Data          []byte `json:"b64_json"`
			RevisedPrompt string `json:"revised_prompt"`
		} `json:"data"`
		Size       string `json:"size"`
		Quality    string `json:"quality"`
		Background string `json:"background"`
		Usage      struct {
			Input        int `json:"input_tokens"`
			Output       int `json:"output_tokens"`
			InputDetails struct {
				Image int `json:"image_tokens"`
			} `json:"input_tokens_details"`
			OutputDetails struct {
				Image int `json:"image_tokens"`
			} `json:"output_tokens_details"`
		} `json:"usage"`
	}
	if _, err := m.client.JSON(ctx, req, &out); err != nil {
		return nil, err
	}
	res := &imagegen.Result{
		Usage:    llm.Usage{Requests: 1, InputTokens: out.Usage.Input, OutputTokens: out.Usage.Output},
		Provider: m.client.Provider, Model: m.name,
		Details: map[string]any{"size": out.Size, "quality": out.Quality, "background": out.Background},
	}
	if in, made := out.Usage.InputDetails.Image, out.Usage.OutputDetails.Image; in+made > 0 {
		res.Usage.Details = map[string]int{"input_image_tokens": in, "output_image_tokens": made}
	}
	for _, d := range out.Data {
		if len(d.Data) == 0 {
			continue
		}
		// The format OpenAI reports is the one asked for, not always the one it is.
		res.Images = append(res.Images, imagegen.Image{File: llm.Data(d.Data, ""), RevisedPrompt: d.RevisedPrompt})
	}
	if len(res.Images) == 0 {
		return nil, &llm.APIError{Provider: m.client.Provider, Model: m.name, Kind: llm.ErrBadResponse, Message: "there is no image in the response"}
	}
	return res, nil
}

func (m *images) attach(ctx context.Context, form *httpx.Form, field, name string, f *llm.File) error {
	if f.ID != "" {
		return llm.Unsupportedf("uploaded files as input for images; use the data or a URL")
	}
	f, err := fetch(ctx, &m.fetch, f)
	if err != nil {
		return err
	}
	switch f.MediaType {
	case "image/png", "image/jpeg", "image/webp":
	default:
		return llm.Unsupportedf("editing files of type %q; use PNG, JPEG or WebP", f.MediaType)
	}
	form.File(field, name+"."+(&llm.File{MediaType: f.MediaType}).Extension(), f.MediaType, f.Data)
	return nil
}
