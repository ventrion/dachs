package realtime

import (
	"cmp"
	"context"
	"net/url"
	"os"
	"strings"

	"github.com/ventrion/dachs/internal/httpx"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/provider/compat"
	"github.com/ventrion/dachs/provider/openai"
)

// Azure is a realtime model by OpenAI on Azure. The other models that can speak
// there are used through [VoiceLive].
type Azure struct {
	// Model is the name of the deployment, which should be called like its
	// model. The default is gpt-realtime-2.
	Model string
	// Voice, Speed, NoiseReduction and Call are as for [OpenAI].
	Voice          string
	Speed          float64
	NoiseReduction string
	Call           string
	// Client has the address and the key. The realtime API is part of the v1
	// API, so APIVersion does not matter.
	//
	// The transcripts are written by a deployment, too. The one in
	// [Options].Transcriber has to exist; the default is gpt-realtime-whisper.
	Client compat.Azure
}

func (m Azure) model() OpenAI {
	return OpenAI{Model: m.Model, Voice: m.Voice, Speed: m.Speed, NoiseReduction: m.NoiseReduction, Call: m.Call, Client: openai.Client{Provider: "azure"}}
}

// Info implements [Model].
func (m Azure) Info() llm.Info { return m.model().Info() }

// Connect implements [Model].
func (m Azure) Connect(ctx context.Context, c *Config) (Conn, error) {
	client, err := azureClient(m.Client)
	if err != nil {
		return nil, err
	}
	return m.model().connect(ctx, c, client, azureTranscriber)
}

const azureTranscriber = "gpt-realtime-whisper"

// azureClient returns the client for the v1 API of a resource.
func azureClient(a compat.Azure) (*httpx.Client, error) {
	u, err := url.Parse(cmp.Or(a.Endpoint, os.Getenv("AZURE_OPENAI_ENDPOINT")))
	if err != nil {
		return nil, err
	}
	if u.Host != "" {
		// With this path, the client does not look for a version of the API.
		u.Path, u.RawQuery = "/openai/v1", ""
		a.Endpoint = u.String()
	}
	c, err := a.Client()
	if err != nil {
		return nil, err
	}
	return openAIClient(c), nil
}

// VoiceLive is a model that is connected through Azure AI Voice Live. Besides
// realtime models, it can be a chat model such as gpt-5, for which Azure
// recognizes and synthesizes the speech.
//
// Settings that have no field here can be given in llm.Settings.Body, such as
// a voice with a style: {"voice": {"type": "azure-standard", …}}.
type VoiceLive struct {
	// Model defaults to gpt-realtime-2.
	Model string
	// Voice is one of Azure, such as "en-US-AvaMultilingualNeural", or one of
	// OpenAI, such as "marin". Those of Azure have a hyphen in their name.
	Voice string
	// NoiseReduction is "azure_deep_noise_suppression", or for realtime models
	// also "near_field" or "far_field".
	NoiseReduction string
	// EchoCancellation removes the voice of the model from what the person says.
	EchoCancellation bool
	// APIVersion defaults to AZURE_VOICELIVE_API_VERSION, or else the version
	// this package has been written for.
	APIVersion string
	// Client has the address and the key. They default to
	// AZURE_VOICELIVE_ENDPOINT and AZURE_VOICELIVE_API_KEY, or else to those
	// for Azure OpenAI. Its APIVersion does not matter.
	Client compat.Azure
}

func (m VoiceLive) name() string { return cmp.Or(m.Model, "gpt-realtime-2") }

// native reports whether the model itself hears and speaks.
func (m VoiceLive) native() bool {
	return strings.Contains(m.name(), "realtime") && !strings.HasPrefix(m.name(), "phi")
}

// Info implements [Model].
func (m VoiceLive) Info() llm.Info {
	i := OpenAI{Model: m.Model, Client: openai.Client{Provider: "azure"}}.Info()
	if !m.native() {
		p, _ := openai.Describe(m.name())
		i.Profile.Thinking = p.Thinking
	}
	return i
}

// Connect implements [Model].
func (m VoiceLive) Connect(ctx context.Context, c *Config) (Conn, error) {
	a := m.Client
	a.Endpoint = cmp.Or(a.Endpoint, os.Getenv("AZURE_VOICELIVE_ENDPOINT"))
	a.Key = cmp.Or(a.Key, os.Getenv("AZURE_VOICELIVE_API_KEY"))
	client, err := azureClient(a)
	if err != nil {
		return nil, err
	}
	query := url.Values{"model": {m.name()}, "api-version": {cmp.Or(m.APIVersion, os.Getenv("AZURE_VOICELIVE_API_VERSION"), "2026-07-15")}}
	target := strings.TrimSuffix(client.BaseURL, "/openai/v1") + "/voice-live/realtime"
	return connectWire(ctx, client, target, query, c, m.dialect(&c.Options))
}

func (m VoiceLive) dialect(o *Options) dialect {
	transcriber := "azure-speech"
	if strings.HasPrefix(m.name(), "gpt-realtime") {
		transcriber = "whisper-1"
	}
	format := Format{PCM, 24000}
	d := dialect{
		model: m.name(), transcriber: cmp.Or(o.Transcriber, transcriber), hears: format, speaks: format,
		images: true, recordings: true, system: true, truncates: true, life: openAILife,
	}
	d.session = func(p *llm.Prompt, update bool) (object, error) {
		if err := noNativeTools(p); err != nil {
			return nil, err
		}
		s := object{"instructions": instructions(p)}
		if len(p.Tools) > 0 || update {
			s["tools"] = functions(p)
		}
		if update {
			return s, nil
		}
		turns, err := detection(o.Turns)
		if err != nil {
			return nil, err
		}
		if t, ok := turns.(object); ok && o.Turns.Semantic && !m.native() {
			t["type"] = "azure_semantic_vad" // the other one needs a model that hears
			if t["eagerness"] != nil {
				return nil, llmUnsupported("Turns.Semantic with a sensitivity for %s", m.name())
			}
		}
		s["modalities"] = []string{"text", "audio"}
		if o.TextOutput {
			s["modalities"] = []string{"text"}
		}
		s["input_audio_format"], s["output_audio_format"] = "pcm16", "pcm16"
		s["input_audio_sampling_rate"] = format.Rate
		s["turn_detection"] = turns
		if !o.NoTranscript {
			s["input_audio_transcription"] = object{"model": d.transcriber}
			if o.Language != "" {
				s["input_audio_transcription"] = object{"model": d.transcriber, "language": o.Language}
			}
		}
		if m.NoiseReduction != "" {
			s["input_audio_noise_reduction"] = object{"type": m.NoiseReduction}
		}
		if m.EchoCancellation {
			s["input_audio_echo_cancellation"] = object{"type": "server_echo_cancellation"}
		}
		if strings.Contains(m.Voice, "-") {
			s["voice"] = object{"type": "azure-standard", "name": m.Voice}
		} else if m.Voice != "" {
			s["voice"] = object{"type": "openai", "name": m.Voice}
		}
		if n := p.Settings.MaxTokens; n > 0 {
			s["max_response_output_tokens"] = n
		}
		if parallel := p.Settings.ParallelTools; parallel != nil && !*parallel {
			s["parallel_tool_calls"] = false // some models refuse true, which is the default
		}
		thinks := m.Info().Profile.Thinking
		if effort := p.Settings.Thinking; effort != "" && thinks {
			s["reasoning_effort"] = highest(effort)
		}
		if t := p.Settings.Temperature; t != nil && (m.native() || !thinks) {
			s["temperature"] = *t
		}
		return merge(s, p.Settings.Body), nil
	}
	return d
}
