package realtime

import (
	"cmp"
	"context"
	"net/http"
	"net/url"
	"os"
	"strings"
	"time"

	"github.com/ventrion/dachs/internal/httpx"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/provider/openai"
)

// OpenAI is a realtime model by OpenAI. It is told how much of its speech was
// heard, takes images and WAV files, and writes instead of speaking with
// [Options].TextOutput.
//
// OpenAI ends a connection after an hour. The session replaces it in a quiet
// moment before that. Settings that have no field here, such as "truncation",
// can be given in llm.Settings.Body, which is added to the session as OpenAI
// defines it.
type OpenAI struct {
	// Model defaults to gpt-realtime-2.
	Model string
	// Voice is a name such as "marin", or the ID of a voice of your own, which
	// begins with "voice_".
	Voice string
	// Speed is how fast it speaks, from 0.25 to 1.5.
	Speed float64
	// NoiseReduction is "near_field" for headsets, "far_field" for microphones
	// in laptops and rooms, or empty for none.
	NoiseReduction string
	// Client has the key and the address.
	Client openai.Client

	// Call is the ID of a call whose audio reaches OpenAI in another way, such
	// as WebRTC or a telephone line. The session then controls the call, but
	// carries no audio, and ends the call when it ends itself. See also [Answer].
	Call string
}

const (
	openAILife        = time.Hour
	openAITranscriber = "gpt-live-transcribe"
)

func (m OpenAI) name() string { return cmp.Or(m.Model, "gpt-realtime-2") }

// Info implements [Model].
func (m OpenAI) Info() llm.Info {
	name := m.name()
	reasons := name == "gpt-realtime-2" || strings.HasPrefix(name, "gpt-realtime-2.") || strings.HasPrefix(name, "gpt-realtime-2-")
	return llm.Info{Provider: cmp.Or(m.Client.Provider, "openai"), Name: name, Profile: llm.Profile{
		Tools: true, ParallelTool: true, SystemInHistory: true, NoSampling: true, Thinking: reasons,
		InputTypes: []string{"image/", "text/", "audio/wav"},
	}}
}

// Connect implements [Model].
func (m OpenAI) Connect(ctx context.Context, c *Config) (Conn, error) {
	return m.connect(ctx, c, openAIClient(m.Client), openAITranscriber)
}

func (m OpenAI) connect(ctx context.Context, c *Config, client *httpx.Client, transcriber string) (Conn, error) {
	query := url.Values{"model": {m.name()}}
	if m.Call != "" {
		query = url.Values{"call_id": {m.Call}}
		if c.Lost != nil {
			m.Voice = "" // it cannot be set again once the model has spoken
		}
	}
	return connectWire(ctx, client, client.BaseURL+"/realtime", query, c, m.dialect(&c.Options, transcriber))
}

func (m OpenAI) dialect(o *Options, transcriber string) dialect {
	format := Format{PCM, 24000}
	if o.Format.Encoding != PCM && o.Format.Rate == 8000 && m.Call == "" {
		format = o.Format // the model takes what telephones use
	}
	d := dialect{
		model: m.name(), transcriber: cmp.Or(o.Transcriber, transcriber), hears: format, speaks: format,
		remote: m.Call != "", images: true, recordings: true, system: true, truncates: true, life: openAILife,
	}
	d.session = func(p *llm.Prompt, update bool) (object, error) {
		if err := noNativeTools(p); err != nil {
			return nil, err
		}
		if update {
			return object{"type": "realtime", "instructions": instructions(p), "tools": functions(p)}, nil
		}
		turns, err := detection(o.Turns)
		if err != nil {
			return nil, err
		}
		input := object{"format": wireFormat(format), "turn_detection": turns}
		if !o.NoTranscript {
			input["transcription"] = object{"model": d.transcriber}
			if o.Language != "" {
				input["transcription"] = object{"model": d.transcriber, "language": o.Language}
			}
		}
		if m.NoiseReduction != "" {
			input["noise_reduction"] = object{"type": m.NoiseReduction}
		}
		output := object{"format": wireFormat(format)}
		if strings.HasPrefix(m.Voice, "voice_") {
			output["voice"] = object{"id": m.Voice}
		} else if m.Voice != "" {
			output["voice"] = m.Voice
		}
		if m.Speed != 0 {
			output["speed"] = m.Speed
		}
		return sessionOf(p, o, input, output, m.Info().Profile.Thinking), nil
	}
	return d
}

// sessionOf returns a session in the form of OpenAI's present API.
func sessionOf(p *llm.Prompt, o *Options, input, output object, thinks bool) object {
	s := object{"type": "realtime", "instructions": instructions(p), "output_modalities": []string{"audio"}, "audio": object{"input": input, "output": output}}
	if o.TextOutput {
		s["output_modalities"] = []string{"text"}
	}
	if len(p.Tools) > 0 {
		s["tools"] = functions(p)
	}
	if n := p.Settings.MaxTokens; n > 0 {
		s["max_output_tokens"] = n
	}
	if parallel := p.Settings.ParallelTools; parallel != nil {
		s["parallel_tool_calls"] = *parallel
	}
	if effort := p.Settings.Thinking; effort != "" && thinks {
		s["reasoning"] = object{"effort": highest(effort)}
	}
	return merge(s, p.Settings.Body)
}

// highest returns the effort, or the highest one that realtime models know.
func highest(e llm.Effort) llm.Effort {
	if e == llm.EffortMax {
		return llm.EffortXHigh
	}
	return e
}

func openAIClient(c openai.Client) *httpx.Client {
	h := c.Header.Clone()
	if h == nil {
		h = http.Header{}
	}
	for name, v := range map[string]string{"OpenAI-Organization": c.Organization, "OpenAI-Project": c.Project} {
		if v != "" {
			h.Set(name, v)
		}
	}
	x := &httpx.Client{Provider: cmp.Or(c.Provider, "openai"), HTTP: c.HTTP, Header: h, Authorize: c.Authorize,
		BaseURL: base(cmp.Or(c.BaseURL, os.Getenv("OPENAI_BASE_URL")), "https://api.openai.com/v1")}
	if x.Authorize == nil {
		x.Authorize = httpx.Bearer(c.Key, "OPENAI_API_KEY")
	}
	return x
}
