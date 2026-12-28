package compat

import (
	"encoding/base64"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"slices"
	"testing"

	"github.com/ventrion/dachs/embedding"
	"github.com/ventrion/dachs/imagegen"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/internal/replay"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/transcribe"
)

func TestCloudflareImages(t *testing.T) {
	t.Setenv("CLOUDFLARE_ACCOUNT_ID", "ACCOUNT")
	for _, x := range []struct {
		tape, model string
		r           imagegen.Request
	}{
		{"cloudflare_flux2", "@cf/black-forest-labs/flux-2-klein-4b", imagegen.Request{Prompt: "A simple blue circle on a white background.", Size: "256x256"}},
		{"cloudflare_edit", "@cf/black-forest-labs/flux-2-klein-4b", imagegen.Request{
			Prompt: "Paint the fruit in watercolor.", Size: "256x256", Input: []*llm.File{llm.Data([]byte("\xff\xd8\xff\xe0"), "image/jpeg")},
		}},
		{"cloudflare_lucid", "@cf/leonardo/lucid-origin", imagegen.Request{Prompt: "A scenic landscape with rolling green hills and a clear blue sky.", Size: "256x256"}},
		{"cloudflare_xl", "@cf/stabilityai/stable-diffusion-xl-base-1.0", imagegen.Request{Prompt: "A simple blue circle on a white background.", Size: "256x256"}},
	} {
		tape := replay.Load(t, x.tape)
		m, err := Service{Name: "cloudflare", Key: "test", HTTP: tape.Client()}.Images(x.model)
		if err != nil {
			t.Fatal(err)
		}
		r, err := m.Images(t.Context(), &x.r)
		if err != nil {
			t.Fatal(x.tape, err)
		}
		if len(r.Images) != 1 || len(r.Images[0].Data) < 200 || !r.Images[0].IsImage() || r.Provider != "cloudflare" {
			t.Errorf("%s: %+v", x.tape, r)
		}
		tape.Compare("input_image_0") // whose name we choose
	}
}

func TestCloudflareImageRequests(t *testing.T) {
	var sent map[string]any
	answer, status := `{"result":{"image":"`+base64.StdEncoding.EncodeToString([]byte("\x89PNG\r\n\x1a\n"))+`"},"success":true}`, 200
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		sent = body(t, r)
		w.Header().Set("Cf-Ai-Req-Id", "7")
		w.WriteHeader(status)
		fmt.Fprint(w, answer)
	}))
	defer s.Close()
	images := func(name string, r imagegen.Request) (*imagegen.Result, error) {
		m, err := Service{Name: "cloudflare", Key: "test", BaseURL: s.URL + "/v1"}.Images(name)
		if err != nil {
			t.Fatal(err)
		}
		r.Prompt = "a cat"
		return m.Images(t.Context(), &r)
	}
	settings := llm.Settings{Seed: new(3), Body: map[string]any{"strength": 0.5}, Extra: []llm.ProviderOptions{&CloudflareImage{Steps: 20, Guidance: 7.5, Negative: "dogs"}}}
	r, err := images("@cf/leonardo/phoenix-1.0", imagegen.Request{AspectRatio: "1920:1080", Settings: settings})
	if err != nil || r.ID != "7" || r.Images[0].MediaType != "image/png" {
		t.Error(r, err)
	}
	want := map[string]any{"prompt": "a cat", "width": 1024.0, "height": 576.0, "seed": 3.0, "num_steps": 20.0, "guidance": 7.5, "negative_prompt": "dogs", "strength": 0.5}
	if fmt.Sprint(sent) != fmt.Sprint(want) {
		t.Errorf("sent %v", sent)
	}
	if _, err := images("@cf/black-forest-labs/flux-1-schnell", imagegen.Request{Settings: settings}); err != nil || sent["steps"] != 20.0 {
		t.Error(sent, err)
	}

	for _, r := range []imagegen.Request{
		{Count: 2}, {Quality: "high"}, {Input: []*llm.File{llm.Data([]byte("GIF89a"), "")}}, {Size: "auto"}, {Size: "0x5"}, {AspectRatio: "4000:3"}, {AspectRatio: "wide"},
	} {
		if _, err := images("@cf/leonardo/phoenix-1.0", r); !errors.Is(err, llm.ErrUnsupported) {
			t.Errorf("%+v: %v", r, err)
		}
	}
	if _, err := images("@cf/black-forest-labs/flux-1-schnell", imagegen.Request{Size: "256x256"}); !errors.Is(err, llm.ErrUnsupported) {
		t.Error(err)
	}
	if _, err := images("@cf/black-forest-labs/flux-2-dev", imagegen.Request{Input: slices.Repeat([]*llm.File{llm.Data([]byte("GIF89a"), "")}, 5)}); !errors.Is(err, llm.ErrUnsupported) {
		t.Error(err)
	}
	for _, x := range []struct {
		status int
		answer string
		want   error
	}{
		{200, `{"result":{}}`, llm.ErrBadResponse}, {200, `not JSON`, llm.ErrBadResponse},
		{400, `{"errors":[{"message":"AiError: Input prompt contains NSFW content","code":3030}],"success":false}`, llm.ErrContentFiltered},
	} {
		status, answer = x.status, x.answer
		if _, err := images("@cf/leonardo/phoenix-1.0", imagegen.Request{}); !errors.Is(err, x.want) {
			t.Errorf("%s: %v", x.answer, err)
		}
	}
}

func body(t *testing.T, r *http.Request) map[string]any {
	var m map[string]any
	if err := jsonx.Read(r.Body, &m); err != nil {
		t.Error(err)
	}
	return m
}

func TestCloudflareEmbeddings(t *testing.T) {
	t.Setenv("CLOUDFLARE_ACCOUNT_ID", "ACCOUNT")
	tape := replay.Load(t, "cloudflare_embeddings")
	c, err := Service{Name: "cloudflare", Key: "test", HTTP: tape.Client()}.Client()
	if err != nil {
		t.Fatal(err)
	}
	r, err := c.Embeddings("@cf/baai/bge-m3").Embed(t.Context(), &embedding.Request{Texts: []string{"An order has shipped.", "A customer requested a refund."}})
	if err != nil || len(r.Vectors) != 2 || len(r.Vectors[1]) != 1024 {
		t.Fatal(r, err)
	}
	tape.Compare()
}

func TestRegistered(t *testing.T) {
	for _, name := range []string{"CLOUDFLARE_API_TOKEN", "CLOUDFLARE_ACCOUNT_ID", "TOGETHER_API_KEY", "AZURE_OPENAI_API_KEY", "AZURE_OPENAI_ENDPOINT"} {
		t.Setenv(name, "")
	}
	open := func() []error {
		_, a := imagegen.Open("cloudflare:@cf/leonardo/phoenix-1.0")
		_, b := embedding.Open("cloudflare:@cf/baai/bge-m3")
		_, c := embedding.Open("together:x")
		_, d := transcribe.Open("together:openai/whisper-large-v3")
		_, e := transcribe.Open("azure:whisper")
		return []error{a, b, c, d, e}
	}
	for i, err := range open() {
		if err == nil {
			t.Errorf("%d: opened without a key", i)
		}
	}
	t.Setenv("CLOUDFLARE_API_TOKEN", "x")
	t.Setenv("CLOUDFLARE_ACCOUNT_ID", "x")
	t.Setenv("TOGETHER_API_KEY", "x")
	t.Setenv("AZURE_OPENAI_API_KEY", "x")
	t.Setenv("AZURE_OPENAI_ENDPOINT", "https://x.openai.azure.com")
	if err := errors.Join(open()...); err != nil {
		t.Error(err)
	}
}
