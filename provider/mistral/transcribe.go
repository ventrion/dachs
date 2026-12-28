package mistral

import (
	"cmp"
	"context"
	"strings"

	"github.com/ventrion/dachs/internal/httpx"
	"github.com/ventrion/dachs/internal/safehttp"
	"github.com/ventrion/dachs/internal/speech"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/transcribe"
)

// Transcription returns a model that writes down speech, such as
// "voxtral-mini-latest". Timestamps are those of segments, not of words.
func (c Client) Transcription(name string) transcribe.Model {
	return &transcriber{
		client: httpx.Client{
			Provider: provider, BaseURL: cmp.Or(c.BaseURL, "https://api.mistral.ai/v1"), HTTP: c.HTTP, Header: c.Header,
			Authorize: httpx.Bearer(c.Key, keyVariable), Classify: classify,
		},
		name: name,
	}
}

type transcriber struct {
	client httpx.Client
	name   string
	fetch  safehttp.Fetcher
}

func (m *transcriber) Info() llm.Info { return llm.Info{Provider: provider, Name: m.name} }

func (m *transcriber) Transcribe(ctx context.Context, r *transcribe.Request) (*transcribe.Result, error) {
	if err := (speech.Support{Keywords: true, Timestamps: true, Diarize: true, Uploads: provider}).Check(m.Info(), r); err != nil {
		return nil, err
	}
	audio, err := speech.Audio(ctx, &m.fetch, r.Audio, true)
	if err != nil {
		return nil, err
	}
	form := httpx.NewForm()
	form.Field("model", m.name)
	switch {
	case audio.ID != "":
		form.Field("file_id", audio.ID)
	case len(audio.Data) > 0:
		form.File("file", "audio."+audio.Extension(), audio.MediaType, audio.Data)
	default:
		form.Field("file_url", audio.URL)
	}
	form.Field("language", r.Language)
	if r.Diarize {
		form.Field("diarize", true)
	}
	for _, k := range r.Keywords {
		form.Field("context_bias", k)
	}
	if r.Timestamps || r.Diarize { // speakers are told by segment
		form.Field("timestamp_granularities", "segment")
	}
	if r.Settings.Temperature != nil {
		form.Field("temperature", *r.Settings.Temperature)
	}
	req, err := form.Request(httpx.Request{Path: "/audio/transcriptions", Settings: r.Settings, Model: m.name})
	if err != nil {
		return nil, err
	}
	var out struct {
		Model    string `json:"model"`
		Text     string `json:"text"`
		Language string `json:"language"`
		Segments []struct {
			Text    string  `json:"text"`
			Start   float64 `json:"start"`
			End     float64 `json:"end"`
			Speaker string  `json:"speaker_id"`
		} `json:"segments"`
		Usage struct {
			Input   int     `json:"prompt_tokens"`
			Output  int     `json:"completion_tokens"`
			Seconds float64 `json:"prompt_audio_seconds"`
		} `json:"usage"`
	}
	if _, err := m.client.JSON(ctx, req, &out); err != nil {
		return nil, err
	}
	result := &transcribe.Result{
		Text: strings.TrimSpace(out.Text), Language: cmp.Or(r.Language, speech.Language(out.Language)), Duration: speech.Seconds(out.Usage.Seconds),
		Usage:    llm.Usage{Requests: 1, InputTokens: out.Usage.Input, OutputTokens: out.Usage.Output},
		Provider: provider, Model: cmp.Or(out.Model, m.name),
	}
	for _, s := range out.Segments {
		result.Segments = append(result.Segments, transcribe.Segment{
			Text: strings.TrimSpace(s.Text), Start: speech.Seconds(s.Start), End: speech.Seconds(s.End), Speaker: s.Speaker,
		})
	}
	return result, nil
}
