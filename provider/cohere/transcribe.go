package cohere

import (
	"cmp"
	"context"
	"fmt"
	"strings"

	"github.com/ventrion/dachs/internal/httpx"
	"github.com/ventrion/dachs/internal/safehttp"
	"github.com/ventrion/dachs/internal/speech"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/transcribe"
)

// needsLanguage is a model that neither finds out the language nor gives the
// time of words.
const needsLanguage = "cohere-transcribe-03-2026"

// Transcription returns a model that writes down speech, such as
// "cohere-transcribe-2.0" or "cohere-transcribe-2.0-nano". Timestamps are those
// of words.
func (c Client) Transcription(name string) transcribe.Model {
	return &transcriber{client: c.http(), name: name}
}

type transcriber struct {
	client *httpx.Client
	name   string
	fetch  safehttp.Fetcher
}

func (m *transcriber) Info() llm.Info {
	return llm.Info{Provider: provider, Name: m.name, Profile: llm.Profile{InputTypes: []string{"audio/"}}}
}

func (m *transcriber) Transcribe(ctx context.Context, r *transcribe.Request) (*transcribe.Result, error) {
	old := m.name == needsLanguage
	if err := (speech.Support{Timestamps: !old}).Check(m.Info(), r); err != nil {
		return nil, err
	}
	if old && r.Language == "" {
		return nil, fmt.Errorf("%s has to be told the language", m.Info().ID())
	}
	audio, err := speech.Audio(ctx, &m.fetch, r.Audio, false)
	if err != nil {
		return nil, err
	}
	form := httpx.NewForm()
	form.Field("model", m.name)
	form.Field("language", cmp.Or(r.Language, "auto"))
	if !old {
		form.Field("response_format", "verbose_json")
	}
	if r.Timestamps {
		form.Field("timestamp_granularities[]", "word")
	}
	if t := r.Settings.Temperature; t != nil {
		form.Field("temperature", *t)
	}
	if o := llm.OptionsOf[*Options](r.Settings); o != nil {
		form.Field("transcript_mode", o.Transcript)
	}
	form.File("file", "audio."+audio.Extension(), cmp.Or(audio.MediaType, "application/octet-stream"), audio.Data)
	req, err := form.Request(httpx.Request{Path: "/v2/audio/transcriptions", Settings: r.Settings, Model: m.name})
	if err != nil {
		return nil, err
	}
	type word struct {
		Word  string  `json:"word"`
		Text  string  `json:"text"`
		Start float64 `json:"start"`
		End   float64 `json:"end"`
	}
	var out struct {
		Text     string  `json:"text"`
		Language string  `json:"language"`
		Duration float64 `json:"duration"`
		Words    []word  `json:"words"`
		Segments []struct {
			word
			Words []word `json:"words"`
		} `json:"segments"`
	}
	header, err := m.client.JSON(ctx, req, &out)
	if err != nil {
		return nil, err
	}
	res := &transcribe.Result{
		Text: strings.TrimSpace(out.Text), Language: cmp.Or(r.Language, speech.Language(out.Language)), Duration: speech.Seconds(out.Duration),
		Usage: llm.Usage{Requests: 1}, Provider: provider, Model: m.name, ID: cmp.Or(header.Get("X-Request-Id"), header.Get("X-Debug-Trace-Id")),
	}
	segment := func(w word) transcribe.Segment {
		return transcribe.Segment{Text: strings.TrimSpace(cmp.Or(w.Word, w.Text)), Start: speech.Seconds(w.Start), End: speech.Seconds(w.End)}
	}
	for _, s := range out.Segments {
		res.Segments = append(res.Segments, segment(s.word))
		if out.Words == nil {
			for _, w := range s.Words {
				res.Words = append(res.Words, segment(w))
			}
		}
	}
	for _, w := range out.Words {
		res.Words = append(res.Words, segment(w))
	}
	return res, nil
}
