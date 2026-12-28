// Package speech holds what the clients of transcription services share.
package speech

import (
	"cmp"
	"context"
	_ "embed"
	"fmt"
	"net/url"
	"strings"
	"sync"
	"time"

	"github.com/ventrion/dachs/internal/safehttp"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/transcribe"
)

// Support tells which parts of a request a model understands.
type Support struct {
	Prompt, Keywords, Languages, Timestamps, Diarize bool
	// Uploads is the provider whose uploaded files can be used, if any.
	Uploads string
}

// Check refuses a request that asks for more than the model can do.
func (s Support) Check(info llm.Info, r *transcribe.Request) error {
	id := info.ID()
	switch {
	case r.Audio == nil || r.Audio.ID == "" && r.Audio.URL == "" && len(r.Audio.Data) == 0:
		return fmt.Errorf("%s: there is no audio to transcribe", info.Provider)
	case r.Audio.ID != "" && r.Audio.Provider != s.Uploads:
		return llm.Unsupportedf("a file uploaded to %s with %s; use the data or a URL", r.Audio.Provider, id)
	case r.Prompt != "" && !s.Prompt:
		return llm.Unsupportedf("a prompt with %s", id)
	case len(r.Keywords) > 0 && !s.Keywords:
		return llm.Unsupportedf("keywords with %s", id)
	case len(r.OtherLanguages) > 0 && !s.Languages:
		return llm.Unsupportedf("more than one language with %s", id)
	case r.Timestamps && !s.Timestamps:
		return llm.Unsupportedf("timestamps with %s", id)
	case r.Diarize && !s.Diarize:
		return llm.Unsupportedf("telling speakers apart with %s", id)
	}
	return nil
}

// Audio returns a recording in the form in which it is sent. It is downloaded
// if it is a URL, unless the service takes URLs and the caller doesn't object.
func Audio(ctx context.Context, fetch *safehttp.Fetcher, f *llm.File, urls bool) (*llm.File, error) {
	if f.ID != "" || len(f.Data) > 0 || urls && !f.Download {
		return f, nil
	}
	got, err := fetch.Get(ctx, f.URL)
	if err != nil {
		return nil, err
	}
	kind := got.MediaType
	if kind == "" || f.MediaType != "" && (kind == "application/octet-stream" || kind == "text/plain") { // the server doesn't know
		kind = f.MediaType
	}
	return &llm.File{Name: f.Name, MediaType: kind, Data: got.Data}, nil
}

// Hosted reports whether an address belongs to a domain. A service that runs
// elsewhere can reach addresses that nobody but its operator should, so it is
// not told to download anything.
func Hosted(address, domain string) bool {
	u, err := url.Parse(address)
	return err == nil && u.Scheme == "https" && (u.Hostname() == domain || strings.HasSuffix(u.Hostname(), "."+domain))
}

// Languages returns all languages of a request.
func Languages(r *transcribe.Request) []string {
	if r.Language == "" {
		return r.OtherLanguages
	}
	return append([]string{r.Language}, r.OtherLanguages...)
}

// Seconds converts a number of seconds.
func Seconds(s float64) time.Duration { return time.Duration(s * float64(time.Second)) }

// From ISO 639, and the names that Whisper uses.
//
//go:embed languages.txt
var languages string

var codes = sync.OnceValue(func() map[string]string {
	m := map[string]string{}
	for line := range strings.Lines(languages) {
		code, names, _ := strings.Cut(strings.TrimSpace(line), ":")
		m[code] = code
		for name := range strings.SplitSeq(names, ",") {
			m[strings.TrimSpace(name)] = code
		}
	}
	return m
})

// Language returns the usual short code of a language: "en" for "English",
// "eng" and "EN". It returns what it doesn't know as it is, and "" for "auto".
func Language(name string) string {
	name = strings.TrimSpace(name)
	key := strings.ToLower(name)
	if key == "auto" {
		return ""
	}
	return cmp.Or(codes()[key], name)
}
