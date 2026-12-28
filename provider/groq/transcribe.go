package groq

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
// "whisper-large-v3" or "whisper-large-v3-turbo".
func (c Client) Transcription(name string) transcribe.Model {
	return &transcriber{
		client: httpx.Client{Provider: provider, BaseURL: c.baseURL(), HTTP: c.HTTP, Header: c.Header, Authorize: httpx.Bearer(c.Key, keyVariable)},
		name:   name,
	}
}

type transcriber struct {
	client httpx.Client
	name   string
	fetch  safehttp.Fetcher
}

func (m *transcriber) Info() llm.Info { return llm.Info{Provider: provider, Name: m.name} }

func (m *transcriber) Transcribe(ctx context.Context, r *transcribe.Request) (*transcribe.Result, error) {
	if err := (speech.Support{Prompt: true, Keywords: true, Timestamps: true}).Check(m.Info(), r); err != nil {
		return nil, err
	}
	audio, err := speech.Audio(ctx, &m.fetch, r.Audio, true)
	if err != nil {
		return nil, err
	}
	form := httpx.NewForm()
	form.Field("model", m.name)
	if len(audio.Data) > 0 {
		form.File("file", "audio."+audio.Extension(), audio.MediaType, audio.Data)
	} else {
		form.Field("url", audio.URL)
	}
	form.Field("language", r.Language)
	// The model takes spellings from the prompt.
	form.Field("prompt", strings.TrimSpace(r.Prompt+" "+strings.Join(r.Keywords, ", ")))
	if r.Settings.Temperature != nil {
		form.Field("temperature", *r.Settings.Temperature)
	}
	form.Field("response_format", "verbose_json")
	if r.Timestamps {
		form.Field("timestamp_granularities[]", "segment")
		form.Field("timestamp_granularities[]", "word")
	}
	req, err := form.Request(httpx.Request{Path: "/audio/transcriptions", Settings: r.Settings, Model: m.name})
	if err != nil {
		return nil, err
	}
	type segment struct {
		Text  string  `json:"text"`
		Word  string  `json:"word"`
		Start float64 `json:"start"`
		End   float64 `json:"end"`
	}
	var out struct {
		Text     string    `json:"text"`
		Language string    `json:"language"`
		Duration float64   `json:"duration"`
		Segments []segment `json:"segments"`
		Words    []segment `json:"words"`
		Groq     struct {
			ID string `json:"id"`
		} `json:"x_groq"`
	}
	if _, err := m.client.JSON(ctx, req, &out); err != nil {
		return nil, err
	}
	result := &transcribe.Result{
		Text: strings.TrimSpace(out.Text), Language: cmp.Or(r.Language, speech.Language(out.Language)), Duration: speech.Seconds(out.Duration),
		Usage: llm.Usage{Requests: 1}, Provider: provider, Model: m.name, ID: out.Groq.ID,
	}
	for _, s := range out.Segments {
		result.Segments = append(result.Segments, transcribe.Segment{Text: strings.TrimSpace(s.Text), Start: speech.Seconds(s.Start), End: speech.Seconds(s.End)})
	}
	for _, w := range out.Words {
		result.Words = append(result.Words, transcribe.Segment{Text: w.Word, Start: speech.Seconds(w.Start), End: speech.Seconds(w.End)})
	}
	return result, nil
}
