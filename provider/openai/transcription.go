package openai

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

// Transcription returns a model that writes down speech. Only whisper-1 has
// timestamps of words, and only gpt-4o-transcribe-diarize tells speakers apart.
func (c Client) Transcription(model string) transcribe.Model {
	return &transcription{client: c.http(), name: model}
}

type transcription struct {
	client *httpx.Client
	name   string
	fetch  safehttp.Fetcher
}

func (m *transcription) Info() llm.Info {
	return llm.Info{Provider: m.client.Provider, Name: m.name, Profile: llm.Profile{InputTypes: []string{"audio/"}}}
}

func (m *transcription) Transcribe(ctx context.Context, r *transcribe.Request) (*transcribe.Result, error) {
	form, err := m.form(ctx, r)
	if err != nil {
		return nil, err
	}
	req, err := form.Request(httpx.Request{Path: "/audio/transcriptions", Settings: r.Settings, Model: m.name})
	if err != nil {
		return nil, err
	}
	type stretch struct {
		Text    string  `json:"text"`
		Word    string  `json:"word"`
		Start   float64 `json:"start"`
		End     float64 `json:"end"`
		Speaker string  `json:"speaker"`
	}
	var out struct {
		Text      string  `json:"text"`
		Language  string  `json:"language"`
		Duration  float64 `json:"duration"`
		Languages []struct {
			Code string `json:"code"`
		} `json:"languages"`
		Segments []stretch `json:"segments"`
		Words    []stretch `json:"words"`
		Usage    struct {
			Input        int `json:"input_tokens"`
			Output       int `json:"output_tokens"`
			InputDetails struct {
				Audio int `json:"audio_tokens"`
			} `json:"input_token_details"`
			Seconds float64 `json:"seconds"` // if it is billed by duration
		} `json:"usage"`
	}
	if _, err := m.client.JSON(ctx, req, &out); err != nil {
		return nil, err
	}
	convert := func(list []stretch) []transcribe.Segment {
		var segments []transcribe.Segment
		for _, s := range list {
			segments = append(segments, transcribe.Segment{Text: strings.TrimSpace(s.Text + s.Word), Start: speech.Seconds(s.Start), End: speech.Seconds(s.End), Speaker: s.Speaker})
		}
		return segments
	}
	res := &transcribe.Result{
		Text: out.Text, Language: cmp.Or(r.Language, speech.Language(out.Language)), Duration: speech.Seconds(cmp.Or(out.Duration, out.Usage.Seconds)),
		Segments: convert(out.Segments), Words: convert(out.Words),
		Usage: llm.Usage{
			Requests: 1, InputTokens: out.Usage.Input, OutputTokens: out.Usage.Output, InputAudioTokens: out.Usage.InputDetails.Audio,
		},
		Provider: m.client.Provider, Model: m.name,
	}
	if len(out.Languages) > 0 {
		var codes []string
		for _, l := range out.Languages {
			codes = append(codes, l.Code)
		}
		res.Language, res.Details = codes[0], map[string]any{"languages": codes}
	}
	return res, nil
}

// form builds the request. The models differ in the fields they accept.
func (m *transcription) form(ctx context.Context, r *transcribe.Request) (*httpx.Form, error) {
	recent, diarizes, whisper := hasPrefix(m.name, "gpt-transcribe"), strings.Contains(m.name, "diarize"), strings.Contains(m.name, "whisper")
	support := speech.Support{Prompt: !diarizes, Keywords: !diarizes, Languages: recent, Timestamps: whisper || r.Diarize, Diarize: diarizes}
	if err := support.Check(m.Info(), r); err != nil {
		return nil, err
	}
	f, err := speech.Audio(ctx, &m.fetch, r.Audio, false)
	if err != nil {
		return nil, err
	}

	form := httpx.NewForm()
	form.Field("model", m.name)
	prompt, language := r.Prompt, "language"
	if recent {
		language = "languages[]"
		form.Field("keywords[]", r.Keywords)
	} else if len(r.Keywords) > 0 {
		prompt = strings.TrimSpace(prompt + "\n" + strings.Join(r.Keywords, ", "))
	}
	form.Field(language, speech.Languages(r))
	form.Field("prompt", prompt)
	if t := r.Settings.Temperature; t != nil {
		form.Field("temperature", *t)
	}
	format := "json"
	if whisper { // the other format has neither language nor duration
		format = "verbose_json"
	}
	if r.Timestamps && whisper {
		form.Field("timestamp_granularities[]", "segment")
		form.Field("timestamp_granularities[]", "word")
	}
	if r.Diarize {
		format = "diarized_json"
	}
	form.Field("response_format", format)
	if diarizes { // required for more than 30 seconds
		form.Field("chunking_strategy", "auto")
	}
	form.File("file", "audio."+(&llm.File{MediaType: f.MediaType, Name: f.Name}).Extension(), f.MediaType, f.Data)
	return form, nil
}
