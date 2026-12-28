// Package fishaudio turns speech into text with the models of Fish Audio.
//
//	m := fishaudio.New("transcribe-2-pro")
//	r, err := m.Transcribe(ctx, &transcribe.Request{Audio: llm.Data(mp3, "audio/mpeg"), Diarize: true})
//
// The key is taken from FISH_API_KEY unless it is set. Importing the package
// makes the provider "fishaudio" available to transcribe.Open.
package fishaudio

import (
	"cmp"
	"context"
	"net/http"
	"strings"

	"github.com/ventrion/dachs/internal/httpx"
	"github.com/ventrion/dachs/internal/safehttp"
	"github.com/ventrion/dachs/internal/speech"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/transcribe"
)

const (
	provider    = "fishaudio"
	keyVariable = "FISH_API_KEY"
	best        = "transcribe-2-pro"
)

func init() {
	transcribe.Register(provider, func(name string) (transcribe.Model, error) {
		if _, err := httpx.Key("", keyVariable); err != nil {
			return nil, err
		}
		return New(name), nil
	})
}

// New returns a model by Fish Audio.
func New(model string) transcribe.Model { return Client{}.Transcription(model) }

// Client holds the settings of a connection. The zero value uses the key in
// the environment.
type Client struct {
	// Key defaults to the environment variable FISH_API_KEY.
	Key string
	// BaseURL defaults to https://api.fish.audio.
	BaseURL string
	HTTP    *http.Client
	Header  http.Header // added to every request
}

// Options are settings only Fish Audio has. Put them in llm.Settings.Extra.
type Options struct {
	// NoAudioEvents leaves out remarks such as "[laughter]", which are otherwise
	// part of the text.
	NoAudioEvents bool
	// Speakers is the number of people that speak. If it is not certain, give
	// MinSpeakers and MaxSpeakers, or one of them. They need Diarize.
	Speakers, MinSpeakers, MaxSpeakers int
	// Spoken writes numbers, dates and amounts as words.
	Spoken bool
	// Clean leaves out filler words, stutters and false starts.
	Clean bool
}

// ProviderOptions implements llm.ProviderOptions.
func (*Options) ProviderOptions() {}

// Transcription returns a model that writes down speech, "transcribe-2-pro" or
// "transcribe-1-pro". Only the former takes keywords and the options Spoken
// and Clean. Segments are what each speaker says in turn.
//
// Fish Audio uses the old model transcribe-1 for every name it doesn't know,
// without saying so.
func (c Client) Transcription(name string) transcribe.Model {
	return &model{
		client: httpx.Client{
			Provider: provider, BaseURL: strings.TrimSuffix(cmp.Or(c.BaseURL, "https://api.fish.audio"), "/"), HTTP: c.HTTP, Header: c.Header,
			Authorize: httpx.Bearer(c.Key, keyVariable),
		},
		name: name,
	}
}

type model struct {
	client httpx.Client
	name   string
	fetch  safehttp.Fetcher
}

func (m *model) Info() llm.Info {
	return llm.Info{Provider: provider, Name: m.name, Profile: llm.Profile{InputTypes: []string{"audio/", "video/"}}}
}

func (m *model) Transcribe(ctx context.Context, r *transcribe.Request) (*transcribe.Result, error) {
	support := speech.Support{Keywords: m.name == best, Timestamps: true, Diarize: strings.HasSuffix(m.name, "-pro")}
	if err := support.Check(m.Info(), r); err != nil {
		return nil, err
	}
	o := cmp.Or(llm.OptionsOf[*Options](r.Settings), &Options{})
	if (o.Spoken || o.Clean) && m.name != best {
		return nil, llm.Unsupportedf("the options Spoken and Clean with %s", m.Info().ID())
	}
	audio, err := speech.Audio(ctx, &m.fetch, r.Audio, false)
	if err != nil {
		return nil, err
	}

	form := httpx.NewForm()
	form.File("audio", "audio."+audio.Extension(), cmp.Or(audio.MediaType, "application/octet-stream"), audio.Data)
	form.Field("language", r.Language)
	form.Field("keyterms", r.Keywords)
	set := func(name string, value any, ok bool) {
		if ok {
			form.Field(name, value)
		}
	}
	set("ignore_timestamps", false, r.Timestamps || r.Diarize)
	set("diarize", true, r.Diarize)
	set("num_speakers", o.Speakers, o.Speakers > 0)
	set("min_speakers", o.MinSpeakers, o.MinSpeakers > 0)
	set("max_speakers", o.MaxSpeakers, o.MaxSpeakers > 0)
	set("tag_audio_events", false, o.NoAudioEvents)
	set("text_format", "spoken", o.Spoken)
	set("verbatim", false, o.Clean)
	req, err := form.Request(httpx.Request{Path: "/v1/asr", Header: http.Header{"Model": {m.name}}, Settings: r.Settings, Model: m.name})
	if err != nil {
		return nil, err
	}

	type stretch struct {
		Text    string  `json:"text"`
		Speaker string  `json:"speaker"`
		Start   float64 `json:"start"`
		End     float64 `json:"end"`
	}
	var out struct {
		Text     *string   `json:"text"`
		Duration float64   `json:"duration"`
		Words    []stretch `json:"segments"`
		Turns    []stretch `json:"speaker_turns"`
		Code     string    `json:"language_code"`
		Language string    `json:"language"`
		ID       string    `json:"request_id"`
	}
	header, err := m.client.JSON(ctx, req, &out)
	if err != nil {
		return nil, err
	}
	if out.Text == nil {
		return nil, &llm.APIError{Provider: provider, Model: m.name, Kind: llm.ErrBadResponse, Message: "there is no text in the response"}
	}
	convert := func(list []stretch) []transcribe.Segment {
		var segments []transcribe.Segment
		for _, s := range list {
			segments = append(segments, transcribe.Segment{Text: s.Text, Speaker: s.Speaker, Start: speech.Seconds(s.Start), End: speech.Seconds(s.End)})
		}
		return segments
	}
	return &transcribe.Result{
		Text: strings.TrimSpace(*out.Text), Language: cmp.Or(r.Language, speech.Language(cmp.Or(out.Code, out.Language))), Duration: speech.Seconds(out.Duration),
		Segments: convert(out.Turns), Words: convert(out.Words), Usage: llm.Usage{Requests: 1},
		Provider: provider, Model: m.name, ID: cmp.Or(out.ID, header.Get("X-Request-Id")),
	}, nil
}
