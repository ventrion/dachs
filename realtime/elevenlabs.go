package realtime

import (
	"cmp"
	"context"
	"net/http"
	"net/url"
	"regexp"
	"strings"

	"github.com/ventrion/dachs/internal/httpx"
	"github.com/ventrion/dachs/llm"
)

// ElevenLabs is a realtime model by ElevenLabs. It always speaks, takes no
// images, and finds the turns of the person by what they say, whether or not
// Turns.Semantic is set. To change its instructions or tools, the session has
// to connect again. ElevenLabs does not report any usage, so limits on tokens
// and costs have no effect; use agent.Timeout.
type ElevenLabs struct {
	// Model defaults to eleven_realtime_v1_mini.
	Model string
	// Voice is the name or ID of a voice.
	Voice string
	// AudioTags keeps the directions for the voice, such as [laughs], in what
	// the session reports and remembers.
	AudioTags bool

	// Key defaults to the environment variable ELEVENLABS_API_KEY.
	Key string
	// BaseURL defaults to https://api.elevenlabs.io/v1/convai.
	BaseURL string
	HTTP    *http.Client
	Header  http.Header // added to every request
}

func (m ElevenLabs) name() string { return cmp.Or(m.Model, "eleven_realtime_v1_mini") }

// Info implements [Model].
func (m ElevenLabs) Info() llm.Info {
	return llm.Info{Provider: "elevenlabs", Name: m.name(), Profile: llm.Profile{Tools: true, ParallelTool: true, NoSampling: true, InputTypes: []string{"text/"}}}
}

func (m ElevenLabs) client() *httpx.Client {
	return &httpx.Client{Provider: "elevenlabs", BaseURL: base(m.BaseURL, "https://api.elevenlabs.io/v1/convai"), HTTP: m.HTTP, Header: m.Header,
		Authorize: func(_ context.Context, r *http.Request, _ []byte) error {
			key, err := httpx.Key(m.Key, "ELEVENLABS_API_KEY")
			r.Header.Set("xi-api-key", key)
			return err
		}}
}

// Connect implements [Model].
func (m ElevenLabs) Connect(ctx context.Context, c *Config) (Conn, error) {
	client := m.client()
	return connectWire(ctx, client, client.BaseURL+"/realtime", url.Values{}, c, m.dialect(&c.Options))
}

func (m ElevenLabs) dialect(o *Options) dialect {
	format := Format{PCM, 24000}
	d := dialect{model: m.name(), hears: format, speaks: format, truncates: true, forgets: true, idle: true, clean: untagged}
	if m.AudioTags {
		d.clean = nil
	}
	d.session = func(p *llm.Prompt, update bool) (object, error) {
		turns := o.Turns
		turns.Semantic = !turns.Manual
		switch {
		case update:
			return nil, llmUnsupported("changing a conversation with ElevenLabs")
		case o.TextOutput:
			return nil, llmUnsupported("output of text by ElevenLabs")
		case o.Transcriber != "":
			return nil, llmUnsupported("another model for transcripts with ElevenLabs")
		}
		if err := noNativeTools(p); err != nil {
			return nil, err
		}
		detected, err := detection(turns)
		if err != nil {
			return nil, err
		}
		input := object{"format": wireFormat(format), "turn_detection": detected}
		if o.Language != "" {
			input["transcription"] = object{"language": o.Language}
		}
		output := object{"format": object{"type": "audio/pcm"}}
		if m.Voice != "" {
			output["voice"] = m.Voice
		}
		q := *p
		q.Settings.ParallelTools = nil // which is ignored
		s := sessionOf(&q, o, input, output, false)
		s["model"] = m.name()
		return s, nil
	}
	return d
}

var (
	audioTag = regexp.MustCompile(`\s*\[[a-z][a-zA-Z '’-]{1,49}\]`)
	// tagBegins is what may become an audio tag or the space before one.
	tagBegins = regexp.MustCompile(`\s*(\[([a-z][a-zA-Z '’-]{0,49}\]?)?)?$`)
)

// untagged removes the directions for the voice from a transcript. If it is not
// complete, so is what may still become one.
func untagged(text string, complete bool) string {
	if !complete {
		text = text[:tagBegins.FindStringIndex(text)[0]]
	}
	var b strings.Builder
	from := 0
	for _, at := range audioTag.FindAllStringIndex(text, -1) {
		if strings.HasPrefix(text[at[1]:], "(") {
			continue // a link
		}
		b.WriteString(text[from:at[0]])
		from = at[1]
		if b.Len() == 0 {
			from += len(text[from:]) - len(strings.TrimLeft(text[from:], " \n\t"))
		}
	}
	b.WriteString(text[from:])
	return b.String()
}
