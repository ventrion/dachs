package deepgram

import (
	"errors"
	"net/url"
	"testing"
	"time"

	"github.com/ventrion/dachs/internal/replay"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/transcribe"
)

var audio = llm.Data([]byte("audio"), "audio/mpeg")

func options(o *Options) llm.Settings { return llm.Settings{Extra: []llm.ProviderOptions{o}} }

func TestReplay(t *testing.T) {
	run := func(tape string, r *transcribe.Request) *transcribe.Result {
		x := replay.Load(t, tape)
		got, err := Client{Key: "test", HTTP: x.Client()}.Transcription("nova-3").Transcribe(t.Context(), r)
		if err != nil {
			t.Fatal(err)
		}
		x.Compare()
		return got
	}
	r := run("nova", &transcribe.Request{Audio: audio, Diarize: true, Settings: options(&Options{Format: true})})
	if r.Text != "Hello. My name is Marcelo." || len(r.Words) != 5 || r.Words[0].Text != "Hello." || r.Words[0].Speaker != "0" || r.Duration != 4488*time.Millisecond || r.ID == "" {
		t.Errorf("%+v", r)
	}
	r = run("keywords", &transcribe.Request{Audio: audio, Language: "en", OtherLanguages: []string{"es"}, Keywords: []string{"Marcelo", "Pydantic"}, Timestamps: true})
	if r.Language != "en" || len(r.Segments) == 0 || len(r.Words) != 5 || r.Details["languages"] == nil {
		t.Errorf("%+v", r)
	}
	r = run("url", &transcribe.Request{Audio: llm.FileURL("https://cdn.openai.com/API/docs/audio/alloy.wav")})
	if r.Words[1].Text != "sun" || r.Duration != 6960*time.Millisecond {
		t.Errorf("%+v", r)
	}
}

func TestOptions(t *testing.T) {
	x := &replay.Tape{Exchanges: []replay.Exchange{{
		Method: "POST", Status: 200, Request: []byte(`{"type":"application/octet-stream"}`),
		URL: "https://api.deepgram.com/v1/listen?model=nova-2&keywords=Dachs:2&detect_language=en&detect_language=en-GB&multichannel=true&redact=pci&redact=numbers" +
			"&redact_usage=true&mip_opt_out=true&encoding=linear16&sample_rate=16000&paragraphs=true&punctuate=true&utterances=true&tag=test",
		Response: []byte(`{"metadata":{"channels":2,"duration":3},"results":{"channels":[
			{"detected_language":"en","language_confidence":0.9,"alternatives":[{"transcript":"One.","paragraphs":{"transcript":"One."},"words":[{"word":"one","punctuated_word":"One.","start":1,"end":2}]}]},
			{"alternatives":[{"transcript":"two","words":[{"word":"two","start":0,"end":1}]}]},{}]}}`),
	}}}
	r, err := Client{Key: "test", HTTP: x.Client()}.Transcription("nova-2").Transcribe(t.Context(), &transcribe.Request{
		Audio: &llm.File{Data: []byte("samples")}, Keywords: []string{"Dachs:2"}, Timestamps: true,
		Settings: options(&Options{
			Punctuate: true, Paragraphs: true, DetectLanguages: []string{"en", "en-GB"}, Channels: true, Redact: []string{"pci", "numbers"}, RedactUsage: true, OptOut: true,
			Encoding: "linear16", SampleRate: 16000, Query: url.Values{"tag": {"test"}},
		}),
	})
	if err != nil {
		t.Fatal(err)
	}
	if d := x.Diff(0); len(d) > 0 {
		t.Error(d)
	}
	if r.Text != "One.\ntwo" || r.Words[0].Text != "two" || r.Language != "en" || r.Details["channels"] != 2 || r.Details["paragraphs"] == nil {
		t.Errorf("%+v", r)
	}
}

func TestErrors(t *testing.T) {
	c := Client{Key: "test"}
	for _, x := range []struct {
		model string
		r     transcribe.Request
	}{
		{"whisper-large", transcribe.Request{Audio: audio, Keywords: []string{"x"}}},
		{"nova-2", transcribe.Request{Audio: audio, OtherLanguages: []string{"de"}}},
		{"nova-3", transcribe.Request{Audio: audio, Language: "de", Settings: options(&Options{Redact: []string{"numbers", "ssn"}})}},
		{"nova-3", transcribe.Request{Audio: audio, Settings: options(&Options{Detect: true, Redact: []string{"ssn"}})}},
		{"nova-3", transcribe.Request{Audio: audio, Language: "en", OtherLanguages: []string{"es"}, Settings: options(&Options{Redact: []string{"ssn"}})}},
	} {
		if _, err := c.Transcription(x.model).Transcribe(t.Context(), &x.r); !errors.Is(err, llm.ErrUnsupported) {
			t.Errorf("%s %+v: %v", x.model, x.r, err)
		}
	}
	if _, err := c.Transcription("nova-3").Transcribe(t.Context(), &transcribe.Request{Audio: audio, Settings: options(&Options{Query: url.Values{"callback": {"https://example.com"}}})}); err == nil {
		t.Error("a callback was accepted")
	}
	x := &replay.Tape{Exchanges: []replay.Exchange{
		{Method: "POST", URL: "/v1/listen", Status: 401, Response: []byte(`{"err_code":"INVALID_AUTH","err_msg":"Invalid credentials.","request_id":"1"}`)},
		{Method: "POST", URL: "/v1/listen", Status: 200, Response: []byte(`{"request_id":"1"}`)},
	}}
	m := Client{Key: "test", HTTP: x.Client()}.Transcription("nova-3")
	_, err := m.Transcribe(t.Context(), &transcribe.Request{Audio: audio})
	if e, ok := errors.AsType[*llm.APIError](err); !ok || !errors.Is(err, llm.ErrAuth) || e.Code != "INVALID_AUTH" || e.Message != "Invalid credentials." {
		t.Error(err)
	}
	if _, err := m.Transcribe(t.Context(), &transcribe.Request{Audio: audio}); !errors.Is(err, llm.ErrBadResponse) {
		t.Error(err)
	}
}
