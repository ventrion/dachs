package realtime

import (
	"cmp"
	"context"
	"net/url"
	"slices"
	"strings"

	"github.com/ventrion/dachs/internal/httpx"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/native"
	"github.com/ventrion/dachs/provider/xai"
)

// XAI is a voice model by xAI. It can search the web and posts on X, search
// files and use MCP servers by itself, with the tools WebSearch, XSearch,
// FileSearch and MCP of package native; xAI does not report that it does.
//
// It always speaks, takes no images, and is not told how much of its speech was
// heard, so it takes what it has said for heard until the session connects
// again. What xAI charges depends on the length of the conversation, and is in
// Usage.Details as "audio_seconds".
type XAI struct {
	// Model defaults to grok-voice-latest.
	Model string
	// Voice is a name such as "eve", or the ID of a voice of your own.
	Voice string
	// Speed is how fast it speaks, from 0.7 to 1.5.
	Speed float64
	// Client has the key and the address.
	Client xai.Client
}

func (m XAI) name() string { return cmp.Or(m.Model, "grok-voice-latest") }

// Info implements [Model].
func (m XAI) Info() llm.Info {
	return llm.Info{Provider: "xai", Name: m.name(), Profile: llm.Profile{
		Tools: true, ParallelTool: true, NoSampling: true,
		Thinking:    m.name() == "grok-voice-latest" || strings.HasPrefix(m.name(), "grok-voice-think-"),
		NativeTools: []string{native.KindWebSearch, native.KindXSearch, native.KindFileSearch, native.KindMCP},
		InputTypes:  []string{"text/"},
	}}
}

func (m XAI) client() *httpx.Client {
	return &httpx.Client{Provider: "xai", BaseURL: base(m.Client.BaseURL, "https://api.grok.com/v1"), HTTP: m.Client.HTTP, Header: m.Client.Header,
		Authorize: httpx.Bearer(m.Client.Key, "XAI_API_KEY")}
}

// Connect implements [Model].
func (m XAI) Connect(ctx context.Context, c *Config) (Conn, error) {
	client := m.client()
	return connectWire(ctx, client, client.BaseURL+"/realtime", url.Values{"model": {m.name()}}, c, m.dialect(&c.Options))
}

func (m XAI) dialect(o *Options) dialect {
	format := Format{PCM, 24000}
	switch {
	case o.Format.Encoding != PCM && o.Format.Rate == 8000,
		o.Format.Encoding == PCM && slices.Contains([]int{8000, 16000, 22050, 32000, 44100, 48000}, o.Format.Rate):
		format = o.Format
	}
	d := dialect{model: m.name(), transcriber: cmp.Or(o.Transcriber, "grok-transcribe"), hears: format, speaks: format, commitAsks: o.Turns.Manual}
	d.session = func(p *llm.Prompt, update bool) (object, error) {
		tools := functions(p)
		for _, t := range p.NativeTools {
			f, err := xaiTool(t)
			if err != nil {
				return nil, err
			}
			tools = append(tools, f)
		}
		s := object{"instructions": instructions(p)}
		if len(tools) > 0 || update {
			s["tools"] = tools
		}
		if update {
			return s, nil
		}
		switch {
		case o.TextOutput:
			return nil, llmUnsupported("output of text by a voice model of xAI")
		case o.Turns.Semantic:
			return nil, llmUnsupported("Turns.Semantic with xAI")
		}
		turns, err := detection(o.Turns)
		if err != nil {
			return nil, err
		}
		s["turn_detection"] = turns
		input, output := object{"format": wireFormat(format)}, object{"format": wireFormat(format)}
		if !o.NoTranscript {
			input["transcription"] = object{"model": d.transcriber}
			if o.Language != "" {
				input["transcription"] = object{"model": d.transcriber, "language_hint": o.Language}
			}
		}
		if m.Speed != 0 {
			output["speed"] = m.Speed
		}
		s["audio"] = object{"input": input, "output": output}
		if m.Voice != "" {
			s["voice"] = m.Voice
		}
		if effort := p.Settings.Thinking; effort != "" && m.Info().Profile.Thinking {
			if effort != llm.EffortNone {
				effort = llm.EffortHigh // the only other one
			}
			s["reasoning"] = object{"effort": effort}
		}
		return merge(s, p.Settings.Body), nil
	}
	return d
}

// xaiTool returns the definition of a tool that xAI runs. Some fields are not
// where its other APIs have them.
func xaiTool(t llm.NativeTool) (object, error) {
	tool := object{}
	put := func(k string, v any, set bool) {
		if set {
			tool[k] = v
		}
	}
	switch t := t.(type) {
	case *native.WebSearch:
		if len(t.AllowedDomains) > 0 && len(t.BlockedDomains) > 0 {
			return nil, llmUnsupported("both allowed and blocked domains for a web search by xAI")
		}
		tool["type"] = "web_search"
		put("allowed_domains", t.AllowedDomains, len(t.AllowedDomains) > 0)
		put("excluded_domains", t.BlockedDomains, len(t.BlockedDomains) > 0)
		if l := t.Location; l != nil {
			at := object{}
			for k, v := range map[string]string{"city": l.City, "region": l.Region, "country": l.Country, "timezone": l.Timezone} {
				if v != "" {
					at[k] = v
				}
			}
			tool["location"] = at
		}
	case *native.XSearch:
		if len(t.AllowedHandles) > 0 && len(t.BlockedHandles) > 0 {
			return nil, llmUnsupported("both allowed and blocked handles for a search on X")
		}
		tool["type"] = "x_search"
		put("allowed_x_handles", t.AllowedHandles, len(t.AllowedHandles) > 0)
		put("excluded_x_handles", t.BlockedHandles, len(t.BlockedHandles) > 0)
		put("from_date", t.From, t.From != "")
		put("to_date", t.To, t.To != "")
		put("enable_image_understanding", true, t.Images)
		put("enable_video_understanding", true, t.Videos)
	case *native.FileSearch:
		if t.Filter != nil {
			return nil, llmUnsupported("filters for a file search by xAI")
		}
		tool["type"], tool["vector_store_ids"] = "file_search", t.Stores
		put("max_num_results", t.MaxResults, t.MaxResults > 0)
	case *native.MCP:
		if t.URL == "" {
			return nil, llmUnsupported("MCP connectors with xAI; use the URL of a server")
		}
		tool["type"], tool["server_label"], tool["server_url"] = "mcp", t.Name, t.URL
		put("server_description", t.Description, t.Description != "")
		put("authorization", t.Token, t.Token != "")
		put("allowed_tools", t.AllowedTools, len(t.AllowedTools) > 0)
		put("headers", t.Headers, len(t.Headers) > 0)
	default:
		return nil, llmUnsupported("the native tool %s with a voice model of xAI", t.NativeKind())
	}
	return tool, nil
}
