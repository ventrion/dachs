package speech

import (
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/ventrion/dachs/internal/safehttp"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/transcribe"
)

func TestLanguage(t *testing.T) {
	for name, want := range map[string]string{
		"English": "en", "eng": "en", "EN": "en", "ger": "de", "deu": "de", "cantonese": "yue", "yue": "yue", "en-US": "en-US", "Klingon": "Klingon",
		"": "", " auto ": "",
	} {
		if got := Language(name); got != want {
			t.Errorf("%q: %q", name, got)
		}
	}
}

func TestHosted(t *testing.T) {
	for address, want := range map[string]bool{
		"https://api.deepgram.com": true, "https://api.eu.deepgram.com/v1": true, "https://deepgram.com": true, "http://api.deepgram.com": false,
		"https://deepgram.com.example.org": false, "https://mydeepgram.com": false, "http://10.0.0.7:8080": false, "": false,
	} {
		if got := Hosted(address, "deepgram.com"); got != want {
			t.Errorf("%q: %t", address, got)
		}
	}
}

func TestCheck(t *testing.T) {
	audio, info := llm.Data([]byte("x"), "audio/wav"), llm.Info{Provider: "p", Name: "m"}
	for _, r := range []transcribe.Request{
		{Audio: audio, Prompt: "x"}, {Audio: audio, Keywords: []string{"x"}}, {Audio: audio, OtherLanguages: []string{"de"}}, {Audio: audio, Timestamps: true},
		{Audio: audio, Diarize: true}, {Audio: llm.Upload("p", "file")},
	} {
		if err := (Support{}).Check(info, &r); !errors.Is(err, llm.ErrUnsupported) {
			t.Errorf("%+v: %v", r, err)
		}
		if err := (Support{true, true, true, true, true, "p"}).Check(info, &r); err != nil {
			t.Error(err)
		}
	}
	for _, r := range []transcribe.Request{{}, {Audio: &llm.File{}}} {
		if err := (Support{}).Check(info, &r); err == nil {
			t.Error("no audio, but no error")
		}
	}
}

func TestAudio(t *testing.T) {
	web := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "audio/ogg")
		fmt.Fprint(w, "sound")
	}))
	defer web.Close()
	fetch := &safehttp.Fetcher{AllowPrivate: true}
	link := &llm.File{URL: web.URL}
	if f, err := Audio(t.Context(), fetch, link, true); err != nil || f != link {
		t.Error(f, err)
	}
	for _, urls := range []bool{true, false} {
		f, err := Audio(t.Context(), fetch, &llm.File{URL: web.URL, Download: urls}, urls)
		if err != nil || string(f.Data) != "sound" || f.MediaType != "audio/ogg" {
			t.Error(f, err)
		}
	}
	if _, err := Audio(t.Context(), &safehttp.Fetcher{}, link, false); err == nil {
		t.Error("read a private address")
	}
}
