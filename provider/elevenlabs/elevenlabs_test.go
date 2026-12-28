package elevenlabs

import (
	"errors"
	"slices"
	"testing"
	"time"

	"github.com/ventrion/dachs/internal/replay"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/transcribe"
)

func run(t *testing.T, tape, model string, r *transcribe.Request) *transcribe.Result {
	t.Helper()
	x := replay.Load(t, tape)
	if r.Audio == nil {
		r.Audio = llm.Data([]byte("audio"), "audio/mpeg")
	}
	got, err := Client{Key: "test", HTTP: x.Client()}.Transcription(model).Transcribe(t.Context(), r)
	if err != nil {
		t.Fatal(err)
	}
	x.Compare("file") // whose name we choose
	return got
}

func words(list []transcribe.Segment) (texts []string) {
	for _, w := range list {
		texts = append(texts, w.Text)
	}
	return texts
}

func TestReplay(t *testing.T) {
	hello := []string{"Hello,", "my", "name", "is", "Marcelo."}
	r := run(t, "scribe", "scribe_v2", &transcribe.Request{Timestamps: true, Diarize: true})
	want := transcribe.Segment{Text: "my", Start: 2400 * time.Millisecond, End: 2580 * time.Millisecond, Speaker: "speaker_0"}
	if r.Text != "Hello, my name is Marcelo." || r.Language != "en" || r.Duration != 4488*time.Millisecond || r.ID != "RuW1LRPHVQf7OciRSfkY" || !slices.Equal(words(r.Words), hello) || r.Words[1] != want {
		t.Errorf("%+v", r)
	}
	r = run(t, "keywords", "scribe_v3", &transcribe.Request{Language: "en", OtherLanguages: []string{"es"}, Keywords: []string{"Marcelo", "Pydantic"}})
	if r.Language != "en" || r.Details["language_probability"] != 1.0 || !slices.Equal(words(r.Words), hello) {
		t.Errorf("%+v", r)
	}
	r = run(t, "url", "scribe_v2", &transcribe.Request{Audio: llm.FileURL("https://cdn.openai.com/API/docs/audio/alloy.wav")})
	if r.Words[1].Text != "sun" || r.Duration != 6960*time.Millisecond {
		t.Errorf("%+v", r)
	}
	r = run(t, "channels", "scribe_v2", &transcribe.Request{
		Audio: llm.Data([]byte("audio"), "audio/wav"), Settings: llm.Settings{Extra: []llm.ProviderOptions{&Options{Channels: true}}},
	})
	if r.Text != "Hello, my name is Marcelo.\nHello, my name is Marcelo." || r.Duration != 5488*time.Millisecond || len(r.Words) != 10 ||
		!slices.IsSortedFunc(r.Words, func(a, b transcribe.Segment) int { return int(a.Start - b.Start) }) {
		t.Errorf("%+v", r)
	}
}

func TestOptions(t *testing.T) {
	x := &replay.Tape{Exchanges: []replay.Exchange{{
		Method: "POST", URL: "https://api.elevenlabs.io/v1/speech-to-text?enable_logging=false", Status: 200,
		Request: []byte(`{"model_id":"scribe_v2","timestamps_granularity":"character","num_speakers":"3","diarization_threshold":"0.2","tag_audio_events":"false",
			"file_format":"pcm_s16le_16","entity_detection":["pii","phi"],"temperature":"0","seed":"7","diarize":"yes","file":"audio.wav (audio/wav)"}`),
		Response: []byte(`{"text":"Hi (laughs)","entities":[{"text":"Hi"}],"words":[
			{"text":"Hi","start":0,"end":0.5,"type":"word","characters":[{"text":"H","start":0,"end":0.25},{"text":"i","start":0.25,"end":0.5}]},
			{"text":"(laughs)","start":1,"end":2,"type":"audio_event"},{"text":"?","type":"word"}]}`),
	}}}
	r, err := Client{Key: "test", HTTP: x.Client()}.Transcription("scribe_v2").Transcribe(t.Context(), &transcribe.Request{
		Audio: llm.Data([]byte("audio"), "audio/wav"), Diarize: true,
		Settings: llm.Settings{Temperature: new(0.0), Seed: new(7), Body: map[string]any{"diarize": "yes"}, Extra: []llm.ProviderOptions{&Options{
			Characters: true, Speakers: 3, Threshold: 0.2, NoAudioEvents: true, Format: "pcm_s16le_16", Entities: []string{"pii", "phi"}, NoLogging: true,
		}}},
	})
	if err != nil {
		t.Fatal(err)
	}
	if d := x.Diff(0); len(d) > 0 {
		t.Error(d)
	}
	if !slices.Equal(words(r.Words), []string{"H", "i"}) || len(r.Details["audio_events"].([]transcribe.Segment)) != 1 || r.Details["entities"] == nil {
		t.Errorf("%+v", r)
	}
}

func TestErrors(t *testing.T) {
	audio := llm.Data([]byte("audio"), "audio/wav")
	for model, r := range map[string]*transcribe.Request{
		"scribe_v1": {Audio: audio, Keywords: []string{"x"}}, "scribe_v2": {Audio: audio, OtherLanguages: []string{"de"}}, "scribe_v3": {Audio: audio, Prompt: "x"},
	} {
		if _, err := (Client{Key: "test"}).Transcription(model).Transcribe(t.Context(), r); !errors.Is(err, llm.ErrUnsupported) {
			t.Errorf("%s: %v", model, err)
		}
	}
	x := &replay.Tape{Exchanges: []replay.Exchange{
		{Method: "POST", URL: "/v1/speech-to-text", Status: 401, Response: []byte(`{"detail":{"status":"invalid_api_key","message":"Invalid API key"}}`)},
		{Method: "POST", URL: "/v1/speech-to-text", Status: 200, Response: []byte(`{"message":"later"}`)},
	}}
	m := Client{Key: "test", HTTP: x.Client()}.Transcription("scribe_v3")
	for _, want := range []error{llm.ErrAuth, llm.ErrBadResponse} {
		if _, err := m.Transcribe(t.Context(), &transcribe.Request{Audio: audio}); !errors.Is(err, want) {
			t.Error(err)
		}
	}
	t.Setenv(keyVariable, "")
	if _, err := transcribe.Open("elevenlabs:scribe_v3"); !errors.Is(err, llm.ErrAuth) {
		t.Error(err)
	}
}
