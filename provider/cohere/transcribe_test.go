package cohere

import (
	"errors"
	"testing"
	"time"

	"github.com/ventrion/dachs/internal/replay"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/transcribe"
)

func TestTranscription(t *testing.T) {
	audio := llm.Data([]byte("audio"), "audio/mpeg")
	x := replay.Load(t, "transcribe")
	r, err := Client{Key: "test", HTTP: x.Client()}.Transcription("cohere-transcribe-2.0").Transcribe(t.Context(), &transcribe.Request{
		Audio: audio, Timestamps: true, Settings: llm.Settings{Extra: []llm.ProviderOptions{&Options{Transcript: "verbatim"}}},
	})
	if err != nil {
		t.Fatal(err)
	}
	x.Compare()
	if r.Text != "Hello, my name is Marcelo." || r.Language != "" || r.Duration != 4488*time.Millisecond || len(r.Words) != 5 || r.Words[4].End != 4*time.Second {
		t.Errorf("%+v", r)
	}

	x = replay.Load(t, "transcribe_2026")
	m := Client{Key: "test", HTTP: x.Client()}.Transcription("cohere-transcribe-03-2026")
	if _, err := m.Transcribe(t.Context(), &transcribe.Request{Audio: audio}); err == nil {
		t.Error("the language is missing, but there was no error")
	}
	if _, err := m.Transcribe(t.Context(), &transcribe.Request{Audio: audio, Language: "en", Timestamps: true}); !errors.Is(err, llm.ErrUnsupported) {
		t.Error(err)
	}
	r, err = m.Transcribe(t.Context(), &transcribe.Request{Audio: audio, Language: "en"})
	if err != nil {
		t.Fatal(err)
	}
	x.Compare()
	if r.Text != "Hello, my name is Marcelo." || r.Language != "en" {
		t.Errorf("%+v", r)
	}
}
