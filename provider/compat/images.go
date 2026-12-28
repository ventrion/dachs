package compat

import (
	"cmp"
	"context"
	"encoding/json/jsontext"
	"fmt"
	"io"
	"maps"
	"net/http"
	"slices"
	"strconv"
	"strings"

	"github.com/ventrion/dachs/imagegen"
	"github.com/ventrion/dachs/internal/httpx"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/internal/safehttp"
	"github.com/ventrion/dachs/llm"
)

// Images returns a model of the service that makes images. Those of Cloudflare
// are reached the way it documents, and all others the way of OpenAI.
func (s Service) Images(name string) (imagegen.Model, error) {
	c, err := s.Client()
	if err != nil {
		return nil, err
	}
	if s.Name != "cloudflare" {
		return c.Images(name), nil
	}
	return &cloudflareImages{
		client: httpx.Client{
			Provider: s.Name, BaseURL: strings.TrimSuffix(c.BaseURL, "/v1"), HTTP: c.HTTP, Header: c.Header, Authorize: c.Authorize,
			Classify: func(e *llm.APIError) {
				if e.Status == http.StatusBadRequest && strings.Contains(string(e.Body), "NSFW") {
					e.Kind = llm.ErrContentFiltered
				}
			},
		},
		name: name,
	}, nil
}

// CloudflareImage are settings for images by Workers AI. Put them in
// llm.Settings.Extra. Which ones there are depends on the model.
type CloudflareImage struct {
	Steps    int     // of the diffusion
	Guidance float64 // how closely to follow the prompt
	Negative string  // what must not be in the image
}

// ProviderOptions implements llm.ProviderOptions.
func (*CloudflareImage) ProviderOptions() {}

type cloudflareImages struct {
	client httpx.Client
	name   string
	fetch  safehttp.Fetcher
}

// references is how many images FLUX.2 takes as input. Other models take none.
const references = 4

func (m *cloudflareImages) flux2() bool { return strings.Contains(m.name, "/flux-2-") }

func (m *cloudflareImages) Info() llm.Info {
	info := llm.Info{Provider: m.client.Provider, Name: m.name, Profile: llm.Profile{ImageOutput: true}}
	if m.flux2() {
		info.Profile.InputTypes = []string{"image/"}
	}
	return info
}

func (m *cloudflareImages) Images(ctx context.Context, r *imagegen.Request) (*imagegen.Result, error) {
	body, err := m.body(r)
	if err != nil {
		return nil, err
	}
	req := httpx.Request{Path: "/run/" + m.name, Body: body, Settings: r.Settings, Model: m.name}
	if m.flux2() {
		form := httpx.NewForm()
		for _, k := range slices.Sorted(maps.Keys(body)) {
			form.Field(k, body[k])
		}
		for i, f := range r.Input {
			if len(f.Data) == 0 {
				got, err := m.fetch.Get(ctx, f.URL)
				if err != nil {
					return nil, err
				}
				f = llm.Data(got.Data, got.MediaType)
			}
			form.File(fmt.Sprintf("input_image_%d", i), fmt.Sprintf("%d.%s", i, f.Extension()), f.MediaType, f.Data)
		}
		if req, err = form.Request(req); err != nil {
			return nil, err
		}
	}
	resp, err := m.client.Do(ctx, req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, fmt.Errorf("%s: reading response: %w", m.client.Provider, err)
	}
	if !strings.HasPrefix(resp.Header.Get("Content-Type"), "image/") {
		var out struct {
			Result struct {
				Image []byte `json:"image"`
			} `json:"result"`
		}
		if err := jsonx.Unmarshal(data, &out); err != nil {
			return nil, m.bad(err.Error(), data)
		}
		data = out.Result.Image
	}
	image := llm.Data(data, "") // what the server says it is can be wrong
	if len(data) == 0 || !image.IsImage() {
		return nil, m.bad("there is no image in the response", nil)
	}
	return &imagegen.Result{
		Images: []imagegen.Image{{File: image}}, Usage: llm.Usage{Requests: 1},
		Provider: m.client.Provider, Model: m.name, ID: resp.Header.Get("Cf-Ai-Req-Id"),
	}, nil
}

func (m *cloudflareImages) bad(message string, body jsontext.Value) error {
	return &llm.APIError{Provider: m.client.Provider, Model: m.name, Kind: llm.ErrBadResponse, Message: message, Body: body}
}

// body returns the settings of a request.
func (m *cloudflareImages) body(r *imagegen.Request) (map[string]any, error) {
	id := m.Info().ID()
	most := 0
	if m.flux2() {
		most = references
	}
	for name, set := range map[string]bool{
		"a mask": r.Mask != nil, "more than one image at a time": r.Count > 1, "a quality": r.Quality != "", "a background": r.Background != "",
		"a format": r.Format != "", "a compression": r.Compression > 0, fmt.Sprintf("more than %d images as input", most): len(r.Input) > most,
		"uploaded files": slices.ContainsFunc(r.Input, func(f *llm.File) bool { return f.ID != "" }),
	} {
		if set {
			return nil, llm.Unsupportedf("%s with %s", name, id)
		}
	}
	body := map[string]any{"prompt": r.Prompt}
	if r.Size != "" || r.AspectRatio != "" {
		if strings.HasSuffix(m.name, "/flux-1-schnell") {
			return nil, llm.Unsupportedf("a size with %s", id)
		}
		width, height, err := size(r.Size, r.AspectRatio)
		if err != nil {
			return nil, err
		}
		body["width"], body["height"] = width, height
	}
	if s := r.Settings.Seed; s != nil {
		body["seed"] = *s
	}
	if o := llm.OptionsOf[*CloudflareImage](r.Settings); o != nil {
		if o.Steps > 0 {
			name := "num_steps"
			if strings.Contains(m.name, "/flux-") {
				name = "steps"
			}
			body[name] = o.Steps
		}
		if o.Guidance != 0 {
			body["guidance"] = o.Guidance
		}
		if o.Negative != "" {
			body["negative_prompt"] = o.Negative
		}
	}
	return body, nil
}

// size returns width and height of a size like "1024x768", or of a ratio like
// "16:9", whose longer side then has up to 1024 pixels.
func size(size, ratio string) (width, height int, err error) {
	text, separator := cmp.Or(size, ratio), "x"
	if size == "" {
		separator = ":"
	}
	a, b, _ := strings.Cut(text, separator)
	width, err1 := strconv.Atoi(a)
	height, err2 := strconv.Atoi(b)
	if err1 != nil || err2 != nil || width <= 0 || height <= 0 {
		return 0, 0, llm.Unsupportedf("the image size %q", text)
	}
	if size != "" {
		return width, height, nil
	}
	x, y := width, height
	for y != 0 { // the greatest common divisor
		x, y = y, x%y
	}
	width, height = width/x, height/x
	unit := 1024 / max(width, height)
	if unit == 0 {
		return 0, 0, llm.Unsupportedf("the aspect ratio %q", text)
	}
	return width * unit, height * unit, nil
}
