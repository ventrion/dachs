package realtime_test

import (
	"context"
	"encoding/json/jsontext"
	"errors"
	"net/http"
	"slices"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/jsonschema"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/native"
	"github.com/ventrion/dachs/provider/compat"
	"github.com/ventrion/dachs/provider/google"
	"github.com/ventrion/dachs/provider/openai"
	"github.com/ventrion/dachs/provider/xai"
	"github.com/ventrion/dachs/realtime"
	"github.com/ventrion/dachs/tool"
)

// connected returns the model with a way to reach a provider.
func connected(m realtime.Model, c *http.Client) realtime.Model {
	switch m := m.(type) {
	case realtime.OpenAI:
		m.Client = openai.Client{Key: "secret", BaseURL: "https://openai.test/v1", HTTP: c}
		return m
	case realtime.Azure:
		m.Client = compat.Azure{Key: "secret", Endpoint: "https://azure.test", HTTP: c}
		return m
	case realtime.VoiceLive:
		m.Client = compat.Azure{Key: "secret", Endpoint: "https://azure.test", HTTP: c}
		return m
	case realtime.XAI:
		m.Client = xai.Client{Key: "secret", HTTP: c}
		return m
	case realtime.ElevenLabs:
		m.Key, m.HTTP = "secret", c
		return m
	case realtime.Gemini:
		m.Client.Key, m.Client.HTTP = "secret", c
		return m
	}
	panic("unknown model")
}

// setsUpAny answers what a session with any of these begins with.
func (p peer) setsUpAny() any {
	p.send(`{"type":"session.created"}`)
	m := <-p.messages
	if s, ok := m["setup"]; ok {
		p.send(`{"setupComplete":{}}`)
		return s
	}
	p.send(`{"type":"session.updated"}`)
	return m["session"]
}

func TestSettings(t *testing.T) {
	temperature := 0.5
	busy := llm.Settings{Temperature: &temperature, MaxTokens: 100, Thinking: llm.EffortMax, ParallelTools: new(false), Body: map[string]any{"audio": map[string]any{"output": map[string]any{"speed": 1.2}}, "extra": 1}}
	turns := realtime.Turns{Sensitivity: "high", Silence: 700 * time.Millisecond, Lead: 200 * time.Millisecond}
	phone := realtime.Format{Encoding: realtime.ALaw}
	nothing := func(context.Context, jsontext.Value) (any, error) { return nil, nil }
	odd := tool.Raw("odd", "An odd tool.", jsonschema.MustParse(`{"type":"object","properties":{
		"to":{"type":["string","null"],"format":"date","maxLength":10},"mode":{"enum":["a","b"]},"level":{"enum":[1,2]},
		"either":{"anyOf":[{"type":"string"},{"type":"integer","minimum":1,"exclusiveMaximum":9}]},"many":{"type":["integer","string"]},
		"maybe":{"oneOf":[{"type":"null"},{"type":"boolean"}]},"map":{"type":"object","additionalProperties":{"type":"string"}},
		"list":{"type":"array","items":{"$ref":"#/$defs/i"},"minItems":1,"uniqueItems":true},"fixed":{"const":"x"},"any":{}},
		"required":["to"],"additionalProperties":false,"$defs":{"i":{"type":"string","pattern":"^a","default":"a"}}}`), nothing)
	for name, c := range map[string]struct {
		model    realtime.Model
		options  realtime.Options
		settings llm.Settings
		tools    []agent.Option
		want     string
	}{
		"openai": {model: realtime.OpenAI{},
			want: `{"audio":{"input":{"format":{"rate":24000,"type":"audio/pcm"},"transcription":{"model":"gpt-live-transcribe"},"turn_detection":{"create_response":true,"interrupt_response":true,"type":"server_vad"}},"output":{"format":{"rate":24000,"type":"audio/pcm"}}},"instructions":"","output_modalities":["audio"],"type":"realtime"}`},
		"openai all": {model: realtime.OpenAI{Voice: "voice_1", Speed: 1.1, NoiseReduction: "near_field"}, options: realtime.Options{Turns: turns, Transcriber: "whisper-1", Language: "de"}, settings: busy,
			want: `{"audio":{"input":{"format":{"rate":24000,"type":"audio/pcm"},"noise_reduction":{"type":"near_field"},"transcription":{"language":"de","model":"whisper-1"},"turn_detection":{"create_response":true,"interrupt_response":true,"prefix_padding_ms":200,"silence_duration_ms":700,"threshold":0.3,"type":"server_vad"}},"output":{"format":{"rate":24000,"type":"audio/pcm"},"speed":1.2,"voice":{"id":"voice_1"}}},"extra":1,"instructions":"","max_output_tokens":100,"output_modalities":["audio"],"parallel_tool_calls":false,"reasoning":{"effort":"xhigh"},"type":"realtime"}`},
		"openai semantic": {model: realtime.OpenAI{Model: "gpt-realtime"}, options: realtime.Options{Turns: realtime.Turns{Semantic: true, Sensitivity: "low", Uninterrupted: true}, NoTranscript: true, TextOutput: true}, settings: busy,
			want: `{"audio":{"input":{"format":{"rate":24000,"type":"audio/pcm"},"turn_detection":{"create_response":true,"eagerness":"low","interrupt_response":false,"type":"semantic_vad"}},"output":{"format":{"rate":24000,"type":"audio/pcm"},"speed":1.2}},"extra":1,"instructions":"","max_output_tokens":100,"output_modalities":["text"],"parallel_tool_calls":false,"type":"realtime"}`},
		"openai phone": {model: realtime.OpenAI{}, options: realtime.Options{Format: phone, Turns: realtime.Turns{Manual: true}},
			want: `{"audio":{"input":{"format":{"type":"audio/pcma"},"transcription":{"model":"gpt-live-transcribe"},"turn_detection":null},"output":{"format":{"type":"audio/pcma"}}},"instructions":"","output_modalities":["audio"],"type":"realtime"}`},
		"openai idle": {model: realtime.OpenAI{}, options: realtime.Options{Format: realtime.Format{Rate: 16000}, Turns: realtime.Turns{Idle: 6 * time.Second, Sensitivity: "low"}},
			want: `{"audio":{"input":{"format":{"rate":24000,"type":"audio/pcm"},"transcription":{"model":"gpt-live-transcribe"},"turn_detection":{"create_response":true,"idle_timeout_ms":6000,"interrupt_response":true,"threshold":0.7,"type":"server_vad"}},"output":{"format":{"rate":24000,"type":"audio/pcm"}}},"instructions":"","output_modalities":["audio"],"type":"realtime"}`},
		"openai web": {model: realtime.OpenAI{}, tools: []agent.Option{agent.Native(&native.WebSearch{})},
			want: `!agent: not supported by the model: the native tool web_search in this realtime model`},
		"openai conflict": {model: realtime.OpenAI{}, options: realtime.Options{Turns: realtime.Turns{Semantic: true, Silence: time.Second}},
			want: `!agent: not supported by the model: Turns.Semantic together with Silence, Lead or Idle`},
		"azure": {model: realtime.Azure{Voice: "marin"},
			want: `{"audio":{"input":{"format":{"rate":24000,"type":"audio/pcm"},"transcription":{"model":"gpt-realtime-whisper"},"turn_detection":{"create_response":true,"interrupt_response":true,"type":"server_vad"}},"output":{"format":{"rate":24000,"type":"audio/pcm"},"voice":"marin"}},"instructions":"","output_modalities":["audio"],"type":"realtime"}`},
		"voicelive": {model: realtime.VoiceLive{Voice: "marin", NoiseReduction: "far_field"}, options: realtime.Options{Language: "de"}, settings: busy,
			want: `{"audio":{"output":{"speed":1.2}},"extra":1,"input_audio_format":"pcm16","input_audio_noise_reduction":{"type":"far_field"},"input_audio_sampling_rate":24000,"input_audio_transcription":{"language":"de","model":"whisper-1"},"instructions":"","max_response_output_tokens":100,"modalities":["text","audio"],"output_audio_format":"pcm16","parallel_tool_calls":false,"reasoning_effort":"xhigh","temperature":0.5,"turn_detection":{"create_response":true,"interrupt_response":true,"type":"server_vad"},"voice":{"name":"marin","type":"openai"}}`},
		"voicelive cascade": {model: realtime.VoiceLive{Model: "gpt-5", Voice: "en-US-AvaMultilingualNeural", EchoCancellation: true}, options: realtime.Options{Turns: realtime.Turns{Semantic: true}, TextOutput: true}, settings: busy,
			want: `{"audio":{"output":{"speed":1.2}},"extra":1,"input_audio_echo_cancellation":{"type":"server_echo_cancellation"},"input_audio_format":"pcm16","input_audio_sampling_rate":24000,"input_audio_transcription":{"model":"azure-speech"},"instructions":"","max_response_output_tokens":100,"modalities":["text"],"output_audio_format":"pcm16","parallel_tool_calls":false,"reasoning_effort":"xhigh","turn_detection":{"create_response":true,"interrupt_response":true,"type":"azure_semantic_vad"},"voice":{"name":"en-US-AvaMultilingualNeural","type":"azure-standard"}}`},
		"voicelive eager": {model: realtime.VoiceLive{Model: "gpt-5"}, options: realtime.Options{Turns: realtime.Turns{Semantic: true, Sensitivity: "high"}},
			want: `!agent: not supported by the model: Turns.Semantic with a sensitivity for gpt-5`},
		"voicelive web": {model: realtime.VoiceLive{}, tools: []agent.Option{agent.Native(&native.WebSearch{})},
			want: `!agent: not supported by the model: the native tool web_search in this realtime model`},
		"xai": {model: realtime.XAI{Voice: "eve", Speed: 1.2}, options: realtime.Options{Language: "de", Turns: turns}, settings: llm.Settings{Thinking: llm.EffortLow},
			want: `{"audio":{"input":{"format":{"rate":24000,"type":"audio/pcm"},"transcription":{"language_hint":"de","model":"grok-transcribe"}},"output":{"format":{"rate":24000,"type":"audio/pcm"},"speed":1.2}},"instructions":"","reasoning":{"effort":"high"},"turn_detection":{"create_response":true,"interrupt_response":true,"prefix_padding_ms":200,"silence_duration_ms":700,"threshold":0.3,"type":"server_vad"},"voice":"eve"}`},
		"xai phone": {model: realtime.XAI{}, options: realtime.Options{Format: realtime.Format{Encoding: realtime.MuLaw}, Turns: realtime.Turns{Manual: true}, NoTranscript: true}, settings: llm.Settings{Thinking: llm.EffortNone},
			want: `{"audio":{"input":{"format":{"type":"audio/pcmu"}},"output":{"format":{"type":"audio/pcmu"}}},"instructions":"","reasoning":{"effort":"none"},"turn_detection":null}`},
		"xai tools": {model: realtime.XAI{}, options: realtime.Options{Format: realtime.Format{Rate: 16000}}, tools: []agent.Option{agent.Native(
			&native.WebSearch{BlockedDomains: []string{"a.test"}, Location: &native.Location{City: "Bonn"}},
			&native.XSearch{AllowedHandles: []string{"x"}, From: "2026-01-01", To: "2026-02-01", Images: true, Videos: true},
			&native.FileSearch{Stores: []string{"c1"}, MaxResults: 3},
			&native.MCP{Name: "docs", URL: "https://mcp.test", Token: "t", AllowedTools: []string{"find"}},
		)},
			want: `{"audio":{"input":{"format":{"rate":16000,"type":"audio/pcm"},"transcription":{"model":"grok-transcribe"}},"output":{"format":{"rate":16000,"type":"audio/pcm"}}},"instructions":"","tools":[{"excluded_domains":["a.test"],"location":{"city":"Bonn"},"type":"web_search"},{"allowed_x_handles":["x"],"enable_image_understanding":true,"enable_video_understanding":true,"from_date":"2026-01-01","to_date":"2026-02-01","type":"x_search"},{"max_num_results":3,"type":"file_search","vector_store_ids":["c1"]},{"allowed_tools":["find"],"authorization":"t","server_label":"docs","server_url":"https://mcp.test","type":"mcp"}],"turn_detection":{"create_response":true,"interrupt_response":true,"type":"server_vad"}}`},
		"xai writes": {model: realtime.XAI{}, options: realtime.Options{TextOutput: true},
			want: `!agent: not supported by the model: output of text by a voice model of xAI`},
		"xai semantic": {model: realtime.XAI{}, options: realtime.Options{Turns: realtime.Turns{Semantic: true}},
			want: `!agent: not supported by the model: Turns.Semantic with xAI`},
		"xai domains": {model: realtime.XAI{}, tools: []agent.Option{agent.Native(&native.WebSearch{AllowedDomains: []string{"a"}, BlockedDomains: []string{"b"}})},
			want: `!agent: not supported by the model: both allowed and blocked domains for a web search by xAI`},
		"xai handles": {model: realtime.XAI{}, tools: []agent.Option{agent.Native(&native.XSearch{AllowedHandles: []string{"a"}, BlockedHandles: []string{"b"}})},
			want: `!agent: not supported by the model: both allowed and blocked handles for a search on X`},
		"xai code": {model: realtime.XAI{}, tools: []agent.Option{agent.Native(&native.CodeExecution{})},
			want: `!agent: not supported by the model: the native tool code_execution with a voice model of xAI`},
		"elevenlabs": {model: realtime.ElevenLabs{Voice: "v"}, options: realtime.Options{Language: "de"}, settings: busy,
			want: `{"audio":{"input":{"format":{"rate":24000,"type":"audio/pcm"},"transcription":{"language":"de"},"turn_detection":{"create_response":true,"interrupt_response":true,"type":"semantic_vad"}},"output":{"format":{"type":"audio/pcm"},"speed":1.2,"voice":"v"}},"extra":1,"instructions":"","max_output_tokens":100,"model":"eleven_realtime_v1_mini","output_modalities":["audio"],"type":"realtime"}`},
		"elevenlabs writes": {model: realtime.ElevenLabs{}, options: realtime.Options{TextOutput: true},
			want: `!agent: not supported by the model: output of text by ElevenLabs`},
		"elevenlabs whisper": {model: realtime.ElevenLabs{}, options: realtime.Options{Transcriber: "whisper-1"},
			want: `!agent: not supported by the model: another model for transcripts with ElevenLabs`},
		"elevenlabs web": {model: realtime.ElevenLabs{}, tools: []agent.Option{agent.Native(&native.WebSearch{})},
			want: `!agent: not supported by the model: the native tool web_search in this realtime model`},
		"gemini": {model: realtime.Gemini{Voice: "Kore"}, options: realtime.Options{Language: "de-DE", Turns: turns}, settings: llm.Settings{Temperature: &temperature, TopK: 4, MaxTokens: 100, Thinking: llm.EffortMax, Body: map[string]any{"proactivity": map[string]any{"proactiveAudio": true}}},
			want: `{"contextWindowCompression":{"slidingWindow":{}},"generationConfig":{"maxOutputTokens":100,"responseModalities":["AUDIO"],"speechConfig":{"voiceConfig":{"prebuiltVoiceConfig":{"voiceName":"Kore"}}},"temperature":0.5,"thinkingConfig":{"thinkingLevel":"HIGH"},"topK":4},"inputAudioTranscription":{"languageCodes":["de-DE"]},"model":"models/gemini-4-live","outputAudioTranscription":{},"proactivity":{"proactiveAudio":true},"realtimeInputConfig":{"automaticActivityDetection":{"endOfSpeechSensitivity":"END_SENSITIVITY_HIGH","prefixPaddingMs":200,"silenceDurationMs":700,"startOfSpeechSensitivity":"START_SENSITIVITY_HIGH"}},"sessionResumption":{}}`},
		"gemini 2.5": {model: realtime.Gemini{Model: "gemini-2.5-flash-native-audio"}, options: realtime.Options{Turns: realtime.Turns{Uninterrupted: true}, NoTranscript: true, Reconnects: -1}, settings: llm.Settings{Thinking: llm.EffortNone},
			want: `{"contextWindowCompression":{"slidingWindow":{}},"generationConfig":{"responseModalities":["AUDIO"],"thinkingConfig":{"thinkingBudget":0}},"model":"models/gemini-2.5-flash-native-audio","outputAudioTranscription":{},"realtimeInputConfig":{"activityHandling":"NO_INTERRUPTION"}}`},
		"gemini 2.5 async": {model: realtime.Gemini{Model: "gemini-2.5-flash-native-audio", AsyncTools: true}, options: realtime.Options{Turns: realtime.Turns{Manual: true}}, tools: []agent.Option{agent.Tools(odd)},
			want: `{"contextWindowCompression":{"slidingWindow":{}},"generationConfig":{"responseModalities":["AUDIO"]},"inputAudioTranscription":{},"model":"models/gemini-2.5-flash-native-audio","outputAudioTranscription":{},"realtimeInputConfig":{"automaticActivityDetection":{"disabled":true}},"sessionResumption":{},"tools":[{"functionDeclarations":[{"behavior":"NON_BLOCKING","description":"An odd tool.","name":"odd","parameters":{"properties":{"any":{},"either":{"anyOf":[{"type":"STRING"},{"description":"It has to match this JSON Schema, too: {\"exclusiveMaximum\":9}","minimum":1,"type":"INTEGER"}]},"fixed":{"enum":["x"],"type":"STRING"},"level":{"description":"One of these: [1,2]"},"list":{"description":"It has to match this JSON Schema, too: {\"uniqueItems\":true}","items":{"default":"a","pattern":"^a","type":"STRING"},"minItems":1,"type":"ARRAY"},"many":{"anyOf":[{"type":"INTEGER"},{"type":"STRING"}]},"map":{"description":"The names are free.","type":"OBJECT"},"maybe":{"nullable":true,"type":"BOOLEAN"},"mode":{"enum":["a","b"],"type":"STRING"},"to":{"description":"It has to match this JSON Schema, too: {\"format\":\"date\"}","maxLength":10,"nullable":true,"type":"STRING"}},"propertyOrdering":["to","mode","level","either","many","maybe","map","list","fixed","any"],"required":["to"],"type":"OBJECT"}}]}]}`},
		"gemini 2.0": {model: realtime.Gemini{Model: "gemini-live-2.5-flash"}, settings: llm.Settings{Thinking: llm.EffortHigh},
			want: `{"contextWindowCompression":{"slidingWindow":{}},"generationConfig":{"responseModalities":["AUDIO"]},"inputAudioTranscription":{},"model":"models/gemini-live-2.5-flash","outputAudioTranscription":{},"sessionResumption":{}}`},
		"gemini 3.1 async": {model: realtime.Gemini{Model: "gemini-3.1-flash-live-preview", AsyncTools: true},
			want: `!agent: not supported by the model: a conversation with gemini-3.1-flash-live-preview while tools run`},
		"gemini 3.8 thinks": {model: realtime.Gemini{Model: "gemini-3.8-live-extended-thinking"}, tools: []agent.Option{agent.Tools(weather)},
			want: `{"contextWindowCompression":{"slidingWindow":{}},"generationConfig":{"responseModalities":["AUDIO"],"thinkingConfig":{"thinkingLevel":"LOW"}},"inputAudioTranscription":{},"model":"models/gemini-3.8-live-extended-thinking","outputAudioTranscription":{},"sessionResumption":{},"tools":[{"functionDeclarations":[{"behavior":"NON_BLOCKING","description":"Tells the weather.","name":"weather","parameters":{"properties":{"City":{"type":"STRING"}},"required":["City"],"type":"OBJECT"}}]}]}`},
		"gemini 3.8": {model: realtime.Gemini{Model: "gemini-3.8-live"}, settings: llm.Settings{Thinking: llm.EffortHigh}, tools: []agent.Option{agent.Tools(weather)},
			want: `{"contextWindowCompression":{"slidingWindow":{}},"generationConfig":{"responseModalities":["AUDIO"]},"inputAudioTranscription":{},"model":"models/gemini-3.8-live","outputAudioTranscription":{},"sessionResumption":{},"tools":[{"functionDeclarations":[{"behavior":"BLOCKING","description":"Tells the weather.","name":"weather","parameters":{"properties":{"City":{"type":"STRING"}},"required":["City"],"type":"OBJECT"}}]}]}`},
		"gemini robot": {model: realtime.Gemini{Model: "gemini-robotics-er"},
			want: `{"contextWindowCompression":{"slidingWindow":{}},"generationConfig":{"responseModalities":["TEXT"]},"inputAudioTranscription":{},"model":"models/gemini-robotics-er","outputAudioTranscription":{},"sessionResumption":{}}`},
		"gemini semantic": {model: realtime.Gemini{}, options: realtime.Options{Turns: realtime.Turns{Semantic: true}},
			want: `!agent: not supported by the model: Turns.Semantic with Gemini`},
		"gemini idle": {model: realtime.Gemini{}, options: realtime.Options{Turns: realtime.Turns{Idle: time.Second}},
			want: `!agent: not supported by the model: Turns.Idle with Gemini`},
		"gemini whisper": {model: realtime.Gemini{}, options: realtime.Options{Transcriber: "whisper-1"},
			want: `!agent: not supported by the model: another model for transcripts with Gemini`},
		"gemini code": {model: realtime.Gemini{}, tools: []agent.Option{agent.Native(&native.CodeExecution{})},
			want: `!agent: not supported by the model: the native tool code_execution with Gemini's Live API`},
		"gemini domains": {model: realtime.Gemini{}, tools: []agent.Option{agent.Native(&native.WebSearch{AllowedDomains: []string{"a.test"}})},
			want: `!agent: not supported by the model: limiting Google Search to domains`},
		"gemini not": {model: realtime.Gemini{}, tools: []agent.Option{agent.Native(&native.WebSearch{BlockedDomains: []string{"a.test"}})},
			want: `!agent: not supported by the model: excluding domains from Google Search outside of Google Cloud`},
		"gemini cloud not": {model: realtime.Gemini{Client: google.Client{Cloud: true}}, tools: []agent.Option{agent.Native(&native.WebSearch{BlockedDomains: []string{"a.test"}})},
			want: `{"contextWindowCompression":{"slidingWindow":{}},"generationConfig":{"responseModalities":["AUDIO"]},"inputAudioTranscription":{},"model":"publishers/google/models/gemini-4-live","outputAudioTranscription":{},"sessionResumption":{},"tools":[{"googleSearch":{"excludeDomains":["a.test"]}}]}`},
		"gemini cloud tuned": {model: realtime.Gemini{Model: "projects/p/locations/l/endpoints/1", Client: google.Client{Cloud: true}},
			want: `{"contextWindowCompression":{"slidingWindow":{}},"generationConfig":{"responseModalities":["AUDIO"]},"inputAudioTranscription":{},"model":"projects/p/locations/l/endpoints/1","outputAudioTranscription":{},"sessionResumption":{}}`},
		"gemini without args": {model: realtime.Gemini{}, tools: []agent.Option{agent.Tools(tool.Raw("now", "", jsonschema.MustParse(`{"type":"object"}`), nothing))},
			want: `{"contextWindowCompression":{"slidingWindow":{}},"generationConfig":{"responseModalities":["AUDIO"]},"inputAudioTranscription":{},"model":"models/gemini-4-live","outputAudioTranscription":{},"sessionResumption":{},"tools":[{"functionDeclarations":[{"behavior":"BLOCKING","name":"now","parameters":{"properties":{},"type":"OBJECT"}}]}]}`},
	} {
		virtually(t, name, func(t *testing.T) {
			setup := make(chan string, 1)
			client := provider(t)
			if !strings.HasPrefix(c.want, "!") {
				client = provider(t, func(p peer) { setup <- string(jsonx.MustMarshal(p.setsUpAny())) })
			}
			s, err := realtime.Connect(t.Context(), talker(append(c.tools, agent.Settings(c.settings), realtime.Configure(c.options))...), connected(c.model, client))
			got := ""
			if err == nil {
				got = <-setup
				must(t, s.Close())
			} else if got = "!" + err.Error(); !errors.Is(err, llm.ErrUnsupported) {
				t.Errorf("error %v", err)
			}
			if got != c.want {
				t.Errorf("got\n%s\nwant\n%s", got, c.want)
			}
		})
	}
}

// What was said before, perhaps to other models, is told each model in the way
// it understands.
func TestHistories(t *testing.T) {
	recording := llm.Data(append(append([]byte("RIFF\x28\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\xc0\x5d\x00\x00\x80\xbb\x00\x00\x02\x00\x10\x00data\x04\x00\x00\x00"), 0, 0), 0, 0), "audio/wav")
	h := llm.History{
		&llm.Request{Parts: []llm.RequestPart{&llm.SystemPart{Text: "Be nice."}, &llm.UserPart{Content: []llm.Content{llm.Text("Look."), llm.Data([]byte("GIF89a"), "image/gif"), llm.Data([]byte("a note"), "text/plain")}}}},
		&llm.Response{Parts: []llm.ResponsePart{&llm.ThinkingPart{Text: "Hm."}, &llm.TextPart{Text: "I see."},
			&llm.ToolCallPart{Tool: "find", CallID: "call_with_a_very_long_id_of_another_provider", Args: `{"a":1}`}, &llm.ToolCallPart{Tool: "draw", CallID: "c2"}, &llm.ToolCallPart{Tool: "lose", CallID: "c3"}}},
		&llm.Request{Parts: []llm.RequestPart{&llm.UserPart{Content: []llm.Content{llm.Text(realtime.Spoken), recording}},
			&llm.ToolResultPart{Tool: "find", CallID: "call_with_a_very_long_id_of_another_provider", Text: "found"},
			&llm.ToolResultPart{Tool: "draw", CallID: "c2", Text: "drawn", Files: []*llm.File{llm.Data([]byte("GIF89a"), "image/gif")}},
			&llm.ToolResultPart{Tool: "lose", CallID: "c3", Text: "lost", Outcome: llm.Failed}}},
		&llm.Response{Parts: []llm.ResponsePart{&llm.SpeechPart{Transcript: "There it is."}}},
		&llm.Request{Parts: []llm.RequestPart{&llm.UserPart{Content: []llm.Content{llm.Text("Thanks."), recording}}, &llm.SystemPart{Text: "Say goodbye."}}},
		&llm.Response{Parts: []llm.ResponsePart{&llm.SpeechPart{Transcript: "Bye."}}},
	}
	for name, c := range map[string]struct {
		model realtime.Model
		want  string
	}{
		"openai": {model: realtime.OpenAI{}, want: `{"content":[{"text":"Look.","type":"input_text"},{"image_url":"data:image/gif;base64,R0lGODlh","type":"input_image"},{"text":"a note","type":"input_text"}],"role":"user","type":"message"}
{"content":[{"text":"I see.","type":"output_text"}],"role":"assistant","type":"message"}
{"arguments":"{\"a\":1}","call_id":"91c910065ac2de4f38f70529d7c1ad81","name":"find","type":"function_call"}
{"arguments":"{}","call_id":"c2","name":"draw","type":"function_call"}
{"arguments":"{}","call_id":"c3","name":"lose","type":"function_call"}
{"call_id":"91c910065ac2de4f38f70529d7c1ad81","output":"found","type":"function_call_output"}
{"call_id":"c2","output":"drawn","type":"function_call_output"}
{"content":[{"text":"The files that draw has returned:","type":"input_text"},{"image_url":"data:image/gif;base64,R0lGODlh","type":"input_image"}],"role":"user","type":"message"}
{"call_id":"c3","output":"lost","type":"function_call_output"}
{"content":[{"audio":"AAAAAA==","type":"input_audio"}],"role":"user","type":"message"}
{"content":[{"text":"There it is.","type":"output_text"}],"role":"assistant","type":"message"}
{"content":[{"text":"Thanks.","type":"input_text"}],"role":"user","type":"message"}
{"content":[{"text":"Say goodbye.","type":"input_text"}],"role":"system","type":"message"}
{"content":[{"text":"Bye.","type":"output_text"}],"role":"assistant","type":"message"}`},
		"xai": {model: realtime.XAI{}, want: `{"content":[{"text":"Look.","type":"input_text"}],"role":"user","type":"message"}
{"content":[{"text":"I see.","type":"output_text"}],"role":"assistant","type":"message"}
{"arguments":"{\"a\":1}","call_id":"91c910065ac2de4f38f70529d7c1ad81","name":"find","type":"function_call"}
{"arguments":"{}","call_id":"c2","name":"draw","type":"function_call"}
{"arguments":"{}","call_id":"c3","name":"lose","type":"function_call"}
{"call_id":"91c910065ac2de4f38f70529d7c1ad81","output":"found","type":"function_call_output"}
{"call_id":"c2","output":"The tool call was interrupted before it returned a result.","type":"function_call_output"}
{"call_id":"c3","output":"The tool call was interrupted before it returned a result.","type":"function_call_output"}
{"content":[{"text":"(The person said something. There is no transcript.)","type":"input_text"}],"role":"user","type":"message"}
{"content":[{"text":"There it is.","type":"output_text"}],"role":"assistant","type":"message"}
{"content":[{"text":"Thanks.","type":"input_text"}],"role":"user","type":"message"}
{"content":[{"text":"<system>\nSay goodbye.\n</system>","type":"input_text"}],"role":"user","type":"message"}
{"content":[{"text":"Bye.","type":"output_text"}],"role":"assistant","type":"message"}`},
		"gemini 2.5": {model: realtime.Gemini{Model: "gemini-2.5-flash-native-audio"}, want: `{"clientContent":{"turnComplete":false,"turns":[{"parts":[{"text":"Look."},{"inlineData":{"data":"R0lGODlh","mimeType":"image/gif"}},{"text":"a note"}],"role":"user"},{"parts":[{"text":"I see."},{"text":"[I called the tool find with {\"a\":1}]"},{"text":"[I called the tool draw with {}]"},{"text":"[I called the tool lose with {}]"}],"role":"model"},{"parts":[{"text":"The tool find that you called has returned:\nfound"}],"role":"user"},{"parts":[{"text":"The tool draw that you called has returned:\ndrawn"},{"inlineData":{"data":"R0lGODlh","mimeType":"image/gif"}}],"role":"user"},{"parts":[{"text":"The tool lose that you called has returned:\nlost"}],"role":"user"},{"parts":[{"text":"(The person said something. There is no transcript.)"}],"role":"user"},{"parts":[{"text":"There it is."}],"role":"model"},{"parts":[{"text":"Thanks."}],"role":"user"},{"parts":[{"text":"<system>\nSay goodbye.\n</system>"}],"role":"user"},{"parts":[{"text":"Bye."}],"role":"model"}]}}`},
		"gemini 3.1": {model: realtime.Gemini{Model: "gemini-3.1-flash-live-preview"}, want: `{"clientContent":{"turnComplete":false,"turns":[{"parts":[{"text":"Look."},{"inlineData":{"data":"R0lGODlh","mimeType":"image/gif"}},{"text":"a note"}],"role":"user"},{"parts":[{"text":"I see."},{"text":"[I called the tool find with {\"a\":1}]"},{"text":"[I called the tool draw with {}]"},{"text":"[I called the tool lose with {}]"}],"role":"model"},{"parts":[{"text":"The tool find that you called has returned:\nfound"}],"role":"user"},{"parts":[{"text":"The tool draw that you called has returned:\ndrawn"},{"inlineData":{"data":"R0lGODlh","mimeType":"image/gif"}}],"role":"user"},{"parts":[{"text":"The tool lose that you called has returned:\nlost"}],"role":"user"},{"parts":[{"inlineData":{"data":"AAAAAA==","mimeType":"audio/pcm;rate=16000"}}],"role":"user"},{"parts":[{"text":"There it is."}],"role":"model"},{"parts":[{"text":"Thanks."}],"role":"user"},{"parts":[{"text":"<system>\nSay goodbye.\n</system>"}],"role":"user"},{"parts":[{"text":"Bye."}],"role":"model"}]}}`},
		"gemini 4":   {model: realtime.Gemini{}, want: `{"clientContent":{"turnComplete":true,"turns":[{"parts":[{"text":"Look."},{"inlineData":{"data":"R0lGODlh","mimeType":"image/gif"}},{"text":"a note"}],"role":"user"},{"parts":[{"text":"I see."},{"functionCall":{"args":{"a":1},"id":"call_with_a_very_long_id_of_another_provider","name":"find"}},{"text":"[I called the tool draw with {}]"},{"functionCall":{"args":{},"id":"c3","name":"lose"}}],"role":"model"},{"parts":[{"functionResponse":{"id":"call_with_a_very_long_id_of_another_provider","name":"find","response":{"output":"found"}}},{"functionResponse":{"id":"c3","name":"lose","response":{"error":"lost"}}}],"role":"user"},{"parts":[{"text":"The tool draw that you called has returned:\ndrawn"},{"inlineData":{"data":"R0lGODlh","mimeType":"image/gif"}}],"role":"user"},{"parts":[{"text":"(The person said something. There is no transcript.)"}],"role":"user"},{"parts":[{"text":"There it is."}],"role":"model"},{"parts":[{"text":"Thanks."}],"role":"user"},{"parts":[{"text":"<system>\nSay goodbye.\n</system>"}],"role":"user"},{"parts":[{"text":"Bye."}],"role":"model"}]}}`},
		"gemini 1":   {model: realtime.Gemini{Model: "gemini-live-1-flash"}, want: `{"clientContent":{"turnComplete":false,"turns":[{"parts":[{"text":"This is our conversation so far."},{"text":"I said:"},{"text":"Look."},{"inlineData":{"data":"R0lGODlh","mimeType":"image/gif"}},{"text":"a note"},{"text":"You said:"},{"text":"I see."},{"text":"[I called the tool find with {\"a\":1}]"},{"text":"[I called the tool draw with {}]"},{"text":"[I called the tool lose with {}]"},{"text":"I said:"},{"text":"The tool find that you called has returned:\nfound"},{"text":"I said:"},{"text":"The tool draw that you called has returned:\ndrawn"},{"inlineData":{"data":"R0lGODlh","mimeType":"image/gif"}},{"text":"I said:"},{"text":"The tool lose that you called has returned:\nlost"},{"text":"I said:"},{"text":"(The person said something. There is no transcript.)"},{"text":"You said:"},{"text":"There it is."},{"text":"I said:"},{"text":"Thanks."},{"text":"I said:"},{"text":"<system>\nSay goodbye.\n</system>"},{"text":"You said:"},{"text":"Bye."}],"role":"user"}]}}`},
	} {
		virtually(t, name, func(t *testing.T) {
			var got []string
			m := connected(c.model, provider(t, func(p peer) {
				p.setsUpAny()
				for m := range p.messages {
					if item, ok := m["item"]; ok {
						m = item.(object)
					}
					got = append(got, string(jsonx.MustMarshal(m)))
				}
			}))
			messages := h
			if name == "xai" { // which does not see
				messages = slices.Clone(h)
				messages[0] = &llm.Request{Parts: []llm.RequestPart{&llm.UserPart{Content: []llm.Content{llm.Text("Look.")}}}}
				r := *h[2].(*llm.Request)
				r.Parts = r.Parts[:2]
				messages[2] = &r
			}
			s, err := realtime.Connect(t.Context(), talker(agent.History(messages)), m)
			must(t, err)
			time.Sleep(time.Second)
			must(t, s.Close())
			synctest.Wait()
			if got := strings.Join(got, "\n"); got != c.want {
				t.Errorf("got\n%s\nwant\n%s", got, c.want)
			}
		})
	}
}
