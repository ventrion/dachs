package fishaudio

import (
	"errors"
	"testing"
	"time"

	"github.com/ventrion/dachs/internal/replay"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/transcribe"
)

var audio = llm.Data([]byte("audio"), "audio/mpeg")

func options(o *Options) llm.Settings { return llm.Settings{Extra: []llm.ProviderOptions{o}} }

func TestReplay(t *testing.T) {
	run := func(tape, model string, r *transcribe.Request, expected ...string) *transcribe.Result {
		x := replay.Load(t, tape)
		r.Audio = audio
		got, err := Client{Key: "test", HTTP: x.Client()}.Transcription(model).Transcribe(t.Context(), r)
		if err != nil {
			t.Fatal(err)
		}
		x.Compare(expected...)
		if got.Text != "Hello, my name is Marcelo." || len(got.Words) != 5 || got.Duration != 4488*time.Millisecond || got.ID == "" {
			t.Errorf("%s: %+v", tape, got)
		}
		return got
	}
	run("words", "transcribe-2-pro", &transcribe.Request{
		Language: "en", Keywords: []string{"Marcelo"}, Timestamps: true, Diarize: true, Settings: options(&Options{Clean: true}),
	}, "tag_audio_events", "text_format") // the defaults, which we don't send
	r := run("speakers", "transcribe-2-pro", &transcribe.Request{Diarize: true})
	want := transcribe.Segment{Text: "Hello, my name is Marcelo.", Speaker: "speaker:0", Start: 1680 * time.Millisecond, End: 4 * time.Second}
	if len(r.Segments) != 1 || r.Segments[0] != want {
		t.Errorf("%+v", r)
	}
	run("first", "transcribe-1-pro", &transcribe.Request{Timestamps: true})
}

func TestOptions(t *testing.T) {
	x := &replay.Tape{Exchanges: []replay.Exchange{{
		Method: "POST", URL: "https://api.fish.audio/v1/asr", Status: 200,
		Request: []byte(`{"num_speakers":"2","min_speakers":"1","max_speakers":"3","tag_audio_events":"false","text_format":"spoken","verbatim":"false",
			"diarize":"true","ignore_timestamps":"false","audio":"audio.mp3 (audio/mpeg)"}`),
		Response: []byte(`{"text":" Hallo ","language":"German"}`),
	}}}
	r, err := Client{Key: "test", HTTP: x.Client()}.Transcription(best).Transcribe(t.Context(), &transcribe.Request{
		Audio: audio, Diarize: true, Settings: options(&Options{NoAudioEvents: true, Speakers: 2, MinSpeakers: 1, MaxSpeakers: 3, Spoken: true, Clean: true}),
	})
	if err != nil {
		t.Fatal(err)
	}
	if d := x.Diff(0); len(d) > 0 {
		t.Error(d)
	}
	if r.Text != "Hallo" || r.Language != "de" {
		t.Errorf("%+v", r)
	}
}

func TestErrors(t *testing.T) {
	for _, x := range []struct {
		model string
		r     transcribe.Request
	}{
		{"transcribe-1-pro", transcribe.Request{Keywords: []string{"x"}}}, {"transcribe-1", transcribe.Request{Diarize: true}},
		{"transcribe-1-pro", transcribe.Request{Settings: options(&Options{Clean: true})}}, {best, transcribe.Request{Prompt: "x"}},
	} {
		x.r.Audio = audio
		if _, err := (Client{Key: "test"}).Transcription(x.model).Transcribe(t.Context(), &x.r); !errors.Is(err, llm.ErrUnsupported) {
			t.Errorf("%s %+v: %v", x.model, x.r, err)
		}
	}
	x := &replay.Tape{Exchanges: []replay.Exchange{
		{Method: "POST", URL: "/v1/asr", Status: 402, Response: []byte(`{"status":402,"message":"Insufficient balance"}`)},
		{Method: "POST", URL: "/v1/asr", Status: 200, Response: []byte(`{}`)},
	}}
	m := Client{Key: "test", HTTP: x.Client()}.Transcription(best)
	if _, err := m.Transcribe(t.Context(), &transcribe.Request{Audio: audio}); err == nil || err.Error() == "" {
		t.Error(err)
	} else {
		t.Log(err)
	}
	if _, err := m.Transcribe(t.Context(), &transcribe.Request{Audio: audio}); !errors.Is(err, llm.ErrBadResponse) {
		t.Error(err)
	}
}
