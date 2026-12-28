// Package deepgram turns speech into text with the models of Deepgram.
//
//	m := deepgram.New("nova-3")
//	r, err := m.Transcribe(ctx, &transcribe.Request{Audio: llm.FileURL("https://example.com/call.mp3"), Diarize: true})
//
// The key is taken from DEEPGRAM_API_KEY unless it is set. Importing the
// package makes the provider "deepgram" available to transcribe.Open.
//
// Deepgram takes everything but the recording in the URL, keywords included.
// Mind that when URLs are logged on the way, and see Options.RedactUsage.
package deepgram

import (
	"cmp"
	"context"
	"encoding/json/jsontext"
	"fmt"
	"net/http"
	"net/url"
	"slices"
	"strconv"
	"strings"

	"github.com/ventrion/dachs/internal/httpx"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/internal/safehttp"
	"github.com/ventrion/dachs/internal/speech"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/transcribe"
)

const (
	provider    = "deepgram"
	keyVariable = "DEEPGRAM_API_KEY"
)

func init() {
	transcribe.Register(provider, func(name string) (transcribe.Model, error) {
		if _, err := httpx.Key("", keyVariable); err != nil {
			return nil, err
		}
		return New(name), nil
	})
}

// New returns a model served by Deepgram.
func New(model string) transcribe.Model { return Client{}.Transcription(model) }

// Client holds the settings of a connection. The zero value uses the key in
// the environment.
type Client struct {
	// Key defaults to the environment variable DEEPGRAM_API_KEY.
	Key string
	// BaseURL defaults to https://api.deepgram.com. In the EU it is
	// https://api.eu.deepgram.com.
	BaseURL string
	HTTP    *http.Client
	Header  http.Header // added to every request
}

// Options are settings only Deepgram has. Put them in llm.Settings.Extra.
type Options struct {
	// Format writes numbers, dates, amounts and addresses the usual way, and
	// adds punctuation. Punctuate does only the latter.
	Format, Punctuate bool
	// Paragraphs splits the text, which is then found in Result.Details.
	Paragraphs bool
	// Detect finds out the language, among the given ones if there are any. It
	// has no effect if the request names a language.
	Detect          bool
	DetectLanguages []string
	// Channels transcribes each channel on its own. The text has a line for
	// each, and the words of all are in the order they are said in.
	Channels bool
	// Redact replaces information such as "pci", "ssn" or "numbers" in the
	// transcript. All but "numbers" and "aggressive_numbers" works with English
	// only.
	Redact []string
	// RedactUsage keeps keywords out of Deepgram's logs.
	RedactUsage bool
	// OptOut keeps the recording from being used to improve models.
	OptOut bool
	// Encoding, such as "linear16", and SampleRate describe samples without a
	// header.
	Encoding   string
	SampleRate int
	// Query holds further parameters by the names in Deepgram's documentation.
	Query url.Values
}

// ProviderOptions implements llm.ProviderOptions.
func (*Options) ProviderOptions() {}

// Transcription returns a model that writes down speech, such as "nova-3",
// "nova-3-medical" or "whisper-large". Only those of Nova 3 can be told of more
// than one language, and those of Whisper take no keywords.
func (c Client) Transcription(name string) transcribe.Model {
	return &model{
		client: httpx.Client{
			Provider: provider, BaseURL: strings.TrimSuffix(cmp.Or(c.BaseURL, "https://api.deepgram.com"), "/"), HTTP: c.HTTP, Header: c.Header,
			Authorize: func(_ context.Context, r *http.Request, _ []byte) error {
				key, err := httpx.Key(c.Key, keyVariable)
				r.Header.Set("Authorization", "Token "+key)
				return err
			},
			Classify: classify,
		},
		name: name,
	}
}

func classify(e *llm.APIError) {
	var body struct {
		Code    string `json:"err_code"`
		Message string `json:"err_msg"`
	}
	if jsonx.Unmarshal(e.Body, &body) != nil || body.Message == "" {
		return
	}
	e.Code, e.Message = body.Code, body.Message
}

type model struct {
	client httpx.Client
	name   string
	fetch  safehttp.Fetcher
}

func (m *model) Info() llm.Info {
	return llm.Info{Provider: provider, Name: m.name, Profile: llm.Profile{InputTypes: []string{"audio/", "video/"}}}
}

func (m *model) nova3() bool { return strings.HasPrefix(m.name, "nova-3") }

func (m *model) Transcribe(ctx context.Context, r *transcribe.Request) (*transcribe.Result, error) {
	support := speech.Support{Keywords: !strings.HasPrefix(m.name, "whisper"), Languages: m.nova3(), Timestamps: true, Diarize: true}
	if err := support.Check(m.Info(), r); err != nil {
		return nil, err
	}
	query, err := m.query(r)
	if err != nil {
		return nil, err
	}
	audio, err := speech.Audio(ctx, &m.fetch, r.Audio, speech.Hosted(m.client.BaseURL, "deepgram.com"))
	if err != nil {
		return nil, err
	}
	req := httpx.Request{Path: "/v1/listen", Query: query, Settings: r.Settings, Model: m.name}
	if len(audio.Data) > 0 {
		req.Body, req.Type = audio.Data, cmp.Or(audio.MediaType, "application/octet-stream")
	} else {
		req.Body = map[string]any{"url": audio.URL}
	}
	var out response
	header, err := m.client.JSON(ctx, req, &out)
	if err != nil {
		return nil, err
	}
	if len(out.Results.Channels) == 0 {
		return nil, &llm.APIError{Provider: provider, Model: m.name, Kind: llm.ErrBadResponse, Message: "there is no transcript in the response"}
	}
	res := out.result()
	res.Provider, res.Model = provider, m.name
	res.Language, res.ID = cmp.Or(r.Language, res.Language), cmp.Or(out.Metadata.ID, header.Get("Dg-Request-Id"))
	return res, nil
}

func (m *model) query(r *transcribe.Request) (url.Values, error) {
	o := cmp.Or(llm.OptionsOf[*Options](r.Settings), &Options{})
	q := url.Values{"model": {m.name}}
	set := func(name string, ok bool) {
		if ok {
			q.Set(name, "true")
		}
	}
	switch languages := speech.Languages(r); {
	case len(languages) > 1:
		q.Set("language", "multi")
		q["language_hint"] = languages
	case len(languages) == 1:
		q.Set("language", languages[0])
	case len(o.DetectLanguages) > 0:
		q["detect_language"] = o.DetectLanguages
	default:
		set("detect_language", o.Detect)
	}
	if len(r.Keywords) > 0 {
		name := "keywords"
		if m.nova3() {
			name = "keyterm"
		}
		q[name] = r.Keywords
	}
	set("diarize", r.Diarize)
	set("utterances", r.Timestamps)
	set("smart_format", o.Format)
	set("punctuate", o.Punctuate)
	set("paragraphs", o.Paragraphs)
	set("multichannel", o.Channels)
	set("redact_usage", o.RedactUsage)
	set("mip_opt_out", o.OptOut)
	if len(o.Redact) > 0 {
		q["redact"] = o.Redact
	}
	if o.Encoding != "" {
		q.Set("encoding", o.Encoding)
	}
	if o.SampleRate > 0 {
		q.Set("sample_rate", strconv.Itoa(o.SampleRate))
	}
	for k, v := range o.Query {
		q[k] = v
	}

	// Deepgram ignores what it cannot redact, which nobody would notice.
	english := func(l string) bool {
		return l == "false" || strings.EqualFold(l, "en") || len(l) > 3 && strings.EqualFold(l[:3], "en-")
	}
	numbers := func(s string) bool { return s == "numbers" || s == "aggressive_numbers" }
	if i := slices.IndexFunc(q["redact"], func(s string) bool { return !numbers(s) }); i >= 0 {
		for _, l := range slices.Concat(q["language"], q["detect_language"]) {
			if !english(l) {
				return nil, llm.Unsupportedf("redacting %s in a language that may not be English; Deepgram only redacts numbers then", q["redact"][i])
			}
		}
	}
	if q.Has("callback") {
		return nil, fmt.Errorf("%s: with a callback there is no transcript to return", provider)
	}
	return q, nil
}

type response struct {
	Metadata struct {
		ID       string  `json:"request_id"`
		Duration float64 `json:"duration"`
		Channels int     `json:"channels"`
	} `json:"metadata"`
	Results struct {
		Channels []struct {
			Detected     string  `json:"detected_language"`
			Confidence   float64 `json:"language_confidence"`
			Alternatives []struct {
				Transcript string         `json:"transcript"`
				Languages  []string       `json:"languages"`
				Paragraphs jsontext.Value `json:"paragraphs"`
				Words      []stretch      `json:"words"`
			} `json:"alternatives"`
		} `json:"channels"`
		Utterances []stretch `json:"utterances"`
	} `json:"results"`
}

type stretch struct {
	Transcript string  `json:"transcript"`
	Word       string  `json:"word"`
	Punctuated string  `json:"punctuated_word"`
	Start      float64 `json:"start"`
	End        float64 `json:"end"`
	Speaker    *int    `json:"speaker"`
}

func (s stretch) segment() transcribe.Segment {
	x := transcribe.Segment{Text: cmp.Or(s.Transcript, s.Punctuated, s.Word), Start: speech.Seconds(s.Start), End: speech.Seconds(s.End)}
	if s.Speaker != nil {
		x.Speaker = strconv.Itoa(*s.Speaker)
	}
	return x
}

func (r *response) result() *transcribe.Result {
	res := &transcribe.Result{Duration: speech.Seconds(r.Metadata.Duration), Usage: llm.Usage{Requests: 1}, Details: map[string]any{}}
	if n := r.Metadata.Channels; n > 1 {
		res.Details["channels"] = n
	}
	var lines []string
	for i, c := range r.Results.Channels {
		if len(c.Alternatives) == 0 {
			continue
		}
		best := c.Alternatives[0]
		if i == 0 {
			res.Language = speech.Language(c.Detected)
			if len(best.Languages) > 0 {
				res.Language = cmp.Or(res.Language, speech.Language(best.Languages[0]))
				res.Details["languages"] = best.Languages
			}
			if c.Confidence > 0 {
				res.Details["language_confidence"] = c.Confidence
			}
			if len(best.Paragraphs) > 0 {
				res.Details["paragraphs"] = best.Paragraphs
			}
		}
		lines = append(lines, best.Transcript)
		for _, w := range best.Words {
			res.Words = append(res.Words, w.segment())
		}
	}
	if len(r.Results.Channels) > 1 {
		slices.SortStableFunc(res.Words, func(a, b transcribe.Segment) int { return cmp.Compare(a.Start, b.Start) })
	}
	for _, u := range r.Results.Utterances {
		res.Segments = append(res.Segments, u.segment())
	}
	res.Text = strings.Join(lines, "\n")
	return res
}
