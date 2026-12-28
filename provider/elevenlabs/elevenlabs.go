// Package elevenlabs turns speech into text with the Scribe models of
// ElevenLabs.
//
//	m := elevenlabs.New("scribe_v3")
//	r, err := m.Transcribe(ctx, &transcribe.Request{Audio: llm.Data(mp3, "audio/mpeg"), Diarize: true})
//
// The key is taken from ELEVENLABS_API_KEY unless it is set. Importing the
// package makes the provider "elevenlabs" available to transcribe.Open.
package elevenlabs

import (
	"cmp"
	"context"
	"encoding/json/jsontext"
	"net/http"
	"net/url"
	"slices"
	"strings"

	"github.com/ventrion/dachs/internal/httpx"
	"github.com/ventrion/dachs/internal/safehttp"
	"github.com/ventrion/dachs/internal/speech"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/transcribe"
)

const (
	provider    = "elevenlabs"
	keyVariable = "ELEVENLABS_API_KEY"
)

func init() {
	transcribe.Register(provider, func(name string) (transcribe.Model, error) {
		if _, err := httpx.Key("", keyVariable); err != nil {
			return nil, err
		}
		return New(name), nil
	})
}

// New returns a model by ElevenLabs.
func New(model string) transcribe.Model { return Client{}.Transcription(model) }

// Client holds the settings of a connection. The zero value uses the key in
// the environment.
type Client struct {
	// Key defaults to the environment variable ELEVENLABS_API_KEY.
	Key string
	// BaseURL defaults to https://api.elevenlabs.io. There are others for data
	// that has to stay in a region, such as
	// https://api.eu.residency.elevenlabs.io.
	BaseURL string
	HTTP    *http.Client
	Header  http.Header // added to every request
}

// Options are settings only ElevenLabs has. Put them in llm.Settings.Extra.
type Options struct {
	// NoAudioEvents leaves out remarks such as "(laughter)", which are otherwise
	// part of the text.
	NoAudioEvents bool
	// Speakers is the largest number of people that may speak, up to 32.
	Speakers int
	// Threshold is how different voices have to be, from 0.1 to 0.4. It needs
	// Diarize, and no number of Speakers.
	Threshold float64
	// Characters asks for the time of each character. They take the place of
	// the words in the result.
	Characters bool
	// Channels transcribes each of up to 5 channels on its own. The text has a
	// line for each, and the words of all are in the order they are said in.
	Channels bool
	// Format is "pcm_s16le_16" for samples without a header, with 16 bits, 16
	// kHz and one channel.
	Format string
	// Entities are kinds of information to look for, such as "pii" or "all".
	// What is found is in Result.Details.
	Entities []string
	// NoLogging makes ElevenLabs keep nothing. It takes an enterprise plan.
	NoLogging bool
}

// ProviderOptions implements llm.ProviderOptions.
func (*Options) ProviderOptions() {}

// Transcription returns a model that writes down speech, such as "scribe_v3",
// "scribe_v2" or "scribe_v2_medical". Only scribe_v3 can be told of more than
// one language, and scribe_v1 takes no keywords. There are no segments, only
// words.
func (c Client) Transcription(name string) transcribe.Model {
	return &model{
		client: httpx.Client{
			Provider: provider, BaseURL: strings.TrimSuffix(cmp.Or(c.BaseURL, "https://api.elevenlabs.io"), "/"), HTTP: c.HTTP, Header: c.Header,
			Authorize: func(_ context.Context, r *http.Request, _ []byte) error {
				key, err := httpx.Key(c.Key, keyVariable)
				r.Header.Set("Xi-Api-Key", key)
				return err
			},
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
	support := speech.Support{
		Keywords: !strings.HasPrefix(m.name, "scribe_v1"), Languages: strings.HasPrefix(m.name, "scribe_v3"), Timestamps: true, Diarize: true,
	}
	if err := support.Check(m.Info(), r); err != nil {
		return nil, err
	}
	audio, err := speech.Audio(ctx, &m.fetch, r.Audio, speech.Hosted(m.client.BaseURL, "elevenlabs.io"))
	if err != nil {
		return nil, err
	}
	o := cmp.Or(llm.OptionsOf[*Options](r.Settings), &Options{})

	form := httpx.NewForm()
	form.Field("model_id", m.name)
	if len(audio.Data) > 0 {
		form.File("file", "audio."+audio.Extension(), cmp.Or(audio.MediaType, "application/octet-stream"), audio.Data)
	} else {
		form.Field("cloud_storage_url", audio.URL)
	}
	if l := speech.Languages(r); len(l) > 0 {
		form.Field("language_code", l[0])
		form.Field("secondary_language_codes", l[1:])
	}
	form.Field("keyterms", r.Keywords)
	switch {
	case o.Characters:
		form.Field("timestamps_granularity", "character")
	case r.Timestamps:
		form.Field("timestamps_granularity", "word")
	}
	set := func(name string, value any, ok bool) {
		if ok {
			form.Field(name, value)
		}
	}
	set("diarize", true, r.Diarize)
	set("num_speakers", o.Speakers, o.Speakers > 0)
	set("diarization_threshold", o.Threshold, o.Threshold > 0)
	set("tag_audio_events", false, o.NoAudioEvents)
	set("use_multi_channel", true, o.Channels)
	form.Field("file_format", o.Format)
	form.Field("entity_detection", o.Entities)
	if t := r.Settings.Temperature; t != nil {
		form.Field("temperature", *t)
	}
	if s := r.Settings.Seed; s != nil {
		form.Field("seed", *s)
	}
	req := httpx.Request{Path: "/v1/speech-to-text", Settings: r.Settings, Model: m.name}
	if o.NoLogging {
		req.Query = url.Values{"enable_logging": {"false"}}
	}
	if req, err = form.Request(req); err != nil {
		return nil, err
	}
	var out response
	header, err := m.client.JSON(ctx, req, &out)
	if err != nil {
		return nil, err
	}
	res, err := out.result(m.name)
	if err != nil {
		return nil, err
	}
	res.Language, res.ID = cmp.Or(r.Language, res.Language), cmp.Or(res.ID, header.Get("Request-Id"))
	return res, nil
}

type transcript struct {
	Text        *string `json:"text"`
	Language    string  `json:"language_code"`
	Probability float64 `json:"language_probability"`
	Seconds     float64 `json:"audio_duration_secs"`
	Words       []struct {
		Text       string   `json:"text"`
		Start      *float64 `json:"start"`
		End        *float64 `json:"end"`
		Type       string   `json:"type"`
		Speaker    string   `json:"speaker_id"`
		Characters []struct {
			Text  string  `json:"text"`
			Start float64 `json:"start"`
			End   float64 `json:"end"`
		} `json:"characters"`
	} `json:"words"`
}

type response struct {
	transcript
	Transcripts []transcript   `json:"transcripts"` // one for each channel
	ID          string         `json:"transcription_id"`
	Entities    jsontext.Value `json:"entities"`
	Formats     jsontext.Value `json:"additional_formats"`
	Speakers    jsontext.Value `json:"speaker_names"`
}

func (r *response) result(name string) (*transcribe.Result, error) {
	channels := r.Transcripts
	if r.Text != nil {
		channels = []transcript{r.transcript}
	}
	if len(channels) == 0 {
		return nil, &llm.APIError{Provider: provider, Model: name, Kind: llm.ErrBadResponse, Message: "there is no text in the response"}
	}
	res := &transcribe.Result{
		Language: speech.Language(channels[0].Language), Duration: speech.Seconds(cmp.Or(channels[0].Seconds, r.Seconds)), Usage: llm.Usage{Requests: 1},
		Provider: provider, Model: name, ID: r.ID, Details: map[string]any{},
	}
	if p := channels[0].Probability; p > 0 {
		res.Details["language_probability"] = p
	}
	for k, v := range map[string]jsontext.Value{"entities": r.Entities, "additional_formats": r.Formats, "speaker_names": r.Speakers} {
		if len(v) > 0 && v.Kind() != 'n' {
			res.Details[k] = v
		}
	}
	var lines []string
	var events []transcribe.Segment
	for _, c := range channels {
		if c.Text != nil {
			lines = append(lines, *c.Text)
		}
		for _, w := range c.Words {
			if w.Type == "spacing" || w.Start == nil || w.End == nil {
				continue
			}
			s := transcribe.Segment{Text: w.Text, Start: speech.Seconds(*w.Start), End: speech.Seconds(*w.End), Speaker: w.Speaker}
			switch {
			case w.Type == "audio_event":
				events = append(events, s)
			case len(w.Characters) > 0:
				for _, x := range w.Characters {
					res.Words = append(res.Words, transcribe.Segment{Text: x.Text, Start: speech.Seconds(x.Start), End: speech.Seconds(x.End), Speaker: w.Speaker})
				}
			default:
				res.Words = append(res.Words, s)
			}
		}
	}
	if len(events) > 0 {
		res.Details["audio_events"] = events
	}
	res.Text = strings.Join(lines, "\n")
	if len(channels) > 1 {
		slices.SortStableFunc(res.Words, func(a, b transcribe.Segment) int { return cmp.Compare(a.Start, b.Start) })
	}
	return res, nil
}
