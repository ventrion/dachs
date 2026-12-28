package google

import (
	"context"
	"strings"
	"time"

	"github.com/ventrion/dachs/internal/httpx"
	"github.com/ventrion/dachs/internal/speech"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/transcribe"
)

// Transcription returns a model that writes down speech, such as
// "gemini-transcribe-1". It is a service of the Gemini API only. Segments are
// returned if a request asks for speakers but not for timestamps.
func (c Client) Transcription(name string) transcribe.Model { return &transcriber{c.service(), name} }

type transcriber struct {
	service *service
	name    string
}

func (m *transcriber) Info() llm.Info {
	return llm.Info{Provider: m.service.Provider, Name: m.name, Profile: llm.Profile{InputTypes: []string{"audio/"}}}
}

// interaction is a response of the Interactions API, the only one through
// which Google offers these models.
type interaction struct {
	ID     string `json:"id"`
	Status string `json:"status"`
	Steps  []struct {
		Content []struct {
			Text        string `json:"text"`
			Annotations []struct {
				Type     string `json:"type"`
				Text     string `json:"text"`
				Speaker  string `json:"speaker"`
				Language string `json:"language_code"`
				Start    string `json:"start_offset"`
				End      string `json:"end_offset"`
			} `json:"annotations"`
		} `json:"content"`
	} `json:"steps"`
	Usage struct {
		Input   int `json:"total_input_tokens"`
		Output  int `json:"total_output_tokens"`
		Thought int `json:"total_thought_tokens"`
		Cached  int `json:"total_cached_tokens"`
		ByInput []struct {
			Modality string `json:"modality"`
			Tokens   int    `json:"tokens"`
		} `json:"input_tokens_by_modality"`
	} `json:"usage"`
}

func (m *transcriber) Transcribe(ctx context.Context, r *transcribe.Request) (*transcribe.Result, error) {
	if m.service.cloud {
		return nil, llm.Unsupportedf("transcription by Google Cloud; use the Gemini API")
	}
	if err := (speech.Support{Keywords: true, Languages: true, Timestamps: true, Diarize: true, Uploads: m.service.Provider}).Check(m.Info(), r); err != nil {
		return nil, err
	}
	file, err := m.service.file(ctx, r.Audio)
	if err != nil {
		return nil, err
	}
	audio := map[string]any{"type": "audio", "mime_type": mediaType(file)}
	if f, ok := file["fileData"].(map[string]any); ok {
		audio["uri"] = f["fileUri"]
	} else {
		audio["data"] = file["inlineData"].(map[string]any)["data"]
	}
	transcription := map[string]any{}
	if l := speech.Languages(r); len(l) > 0 {
		transcription["language_codes"] = l
	}
	if len(r.Keywords) > 0 {
		transcription["custom_vocabulary"] = r.Keywords
	}
	if r.Timestamps || r.Diarize {
		mode := map[string]any{"type": "verbatim"}
		if r.Timestamps {
			mode["timestamp_granularities"] = []string{"word"}
		}
		if r.Diarize {
			mode["diarization_mode"] = "speaker"
		}
		transcription["mode"] = mode
	}
	config := map[string]any{"transcription_config": transcription}
	if t := r.Settings.Temperature; t != nil {
		config["temperature"] = *t
	}

	var out interaction
	_, err = m.service.JSON(ctx, httpx.Request{Path: "/interactions", Settings: r.Settings, Model: m.name, Body: map[string]any{
		"model": m.name, "input": []any{audio}, "generation_config": config,
		"store": false, // or Google keeps the recording
	}}, &out)
	if err != nil {
		return nil, err
	}
	return m.result(&out, r.Timestamps)
}

func (m *transcriber) result(out *interaction, timestamps bool) (*transcribe.Result, error) {
	if out.Status != "" && out.Status != "completed" {
		return nil, &llm.APIError{Provider: m.service.Provider, Model: m.name, Kind: llm.ErrBadResponse, Message: "the transcription is " + out.Status}
	}
	res := &transcribe.Result{Provider: m.service.Provider, Model: m.name, ID: out.ID}
	var text strings.Builder
	languages := map[string]bool{}
	for _, step := range out.Steps {
		for _, c := range step.Content {
			text.WriteString(c.Text)
			for _, a := range c.Annotations {
				if a.Type != "word_info" {
					continue
				}
				if a.Language != "" {
					languages[a.Language] = true
					res.Language = a.Language
				}
				s := transcribe.Segment{Text: a.Text, Speaker: a.Speaker}
				s.Start, _ = time.ParseDuration(a.Start) // missing without timestamps
				s.End, _ = time.ParseDuration(a.End)
				if timestamps {
					res.Words = append(res.Words, s)
				} else {
					res.Segments = append(res.Segments, s)
				}
			}
		}
	}
	if len(languages) > 1 {
		res.Language = ""
	}
	res.Text = text.String()
	u := out.Usage
	res.Usage = llm.Usage{Requests: 1, InputTokens: u.Input, CacheReadTokens: u.Cached, OutputTokens: u.Output + u.Thought, ThinkingTokens: u.Thought}
	for _, c := range u.ByInput {
		if c.Modality == "audio" {
			res.Usage.InputAudioTokens += c.Tokens
		}
	}
	return res, nil
}
