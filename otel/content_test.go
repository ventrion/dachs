package otel_test

import (
	"context"
	"errors"
	"iter"
	"strings"
	"testing"

	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/embedding"
	"github.com/ventrion/dachs/imagegen"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/native"
	"github.com/ventrion/dachs/otel"
	"github.com/ventrion/dachs/pricing"
	"github.com/ventrion/dachs/transcribe"
)

func TestMessages(t *testing.T) {
	history := llm.History{
		llm.UserText("forgotten"),
		&llm.Response{Parts: []llm.ResponsePart{&llm.CompactionPart{Summary: "so far"}}},
		&llm.Request{Parts: []llm.RequestPart{
			&llm.SystemPart{Text: "be nice"},
			&llm.UserPart{Content: []llm.Content{llm.Text("look"), llm.Data([]byte("abc"), "image/png"), llm.FileURL("https://x.org/a.mp3?key=1"), &llm.CachePoint{}, llm.Upload("openai", "f1")}},
		}},
		&llm.Response{FinishReason: llm.FinishToolCalls, Parts: []llm.ResponsePart{
			&llm.ThinkingPart{Text: "hm"},
			&llm.NativeCallPart{Tool: "web_search", CallID: "n", Args: `{"q":"a"}`}, &llm.NativeResultPart{Tool: "web_search", CallID: "n", Result: []string{"r"}},
			&llm.ToolCallPart{Tool: "a", CallID: "1", Args: `{"broken`}, &llm.ToolCallPart{Tool: "a", CallID: "2", Args: `{"long":1}`, Stub: `{}`},
		}},
		&llm.Request{Parts: []llm.RequestPart{
			&llm.ToolResultPart{Tool: "a", CallID: "1", Text: "again", Outcome: llm.Retried},
			&llm.ToolResultPart{Tool: "a", CallID: "2", Text: `{"n":1}`, Files: []*llm.File{llm.Data([]byte("abc"), "video/mp4")}},
			&llm.ToolResultPart{Tool: "a", CallID: "3", Text: `long`, Stub: "gone"},
			&llm.RetryPart{Text: "and this"},
			&llm.ContextPart{Source: "clock", Text: "noon"},
		}},
	}
	answer := agenttest.Respond(&llm.Response{Parts: []llm.ResponsePart{
		&llm.TextPart{Text: "ok"}, &llm.FilePart{File: llm.Data([]byte("abc"), "image/png")}, &llm.SpeechPart{Transcript: "la", Audio: llm.Data([]byte("abc"), "audio/wav")},
		&llm.CompactionPart{Summary: "s"}, &llm.NativeResultPart{Tool: "x", CallID: "y", Result: func() {}},
	}})
	last := `{"role":"tool","parts":[{"type":"tool_call_response","id":"1","name":"a","response":"again"},{"type":"tool_call_response","id":"2","name":"a","response":{"n":1}},` +
		`{"type":"blob","mime_type":"video/mp4","modality":"video","size":3},{"type":"tool_call_response","id":"3","name":"a","response":"gone"}]},` +
		`{"role":"user","parts":[{"type":"text","content":"and this"},{"type":"text","content":CONTEXT}]}]`
	all := `[{"role":"assistant","parts":[{"type":"compaction","content":"so far"}]},{"role":"system","parts":[{"type":"text","content":"be nice"}]},` +
		`{"role":"user","parts":[{"type":"text","content":"look"},{"type":"blob","mime_type":"image/png","modality":"image","size":3},` +
		`{"type":"uri","mime_type":"audio/mpeg","modality":"audio","uri":"https://x.org/a.mp3?key=1"},{"type":"file","modality":"document","file_id":"f1"}]},` +
		`{"role":"assistant","parts":[{"type":"reasoning","content":"hm"},{"type":"server_tool_call","id":"n","name":"web_search","server_tool_call":{"arguments":{"q":"a"},"type":"web_search"}},` +
		`{"type":"server_tool_call_response","id":"n","name":"web_search","server_tool_call_response":{"result":["r"],"type":"web_search"}},` +
		`{"type":"tool_call","id":"1","name":"a","arguments":"{\"broken"},{"type":"tool_call","id":"2","name":"a","arguments":{}}],"finish_reason":"tool_calls"},` + last
	fix := func(s string) string {
		return strings.ReplaceAll(s, "CONTEXT", quote((&llm.ContextPart{Source: "clock", Text: "noon"}).Render()))
	}

	b, c := newBackend(t)
	send := func(c otel.Config, more func(p *llm.Prompt)) map[string]any {
		t.Helper()
		b.spans.Reset()
		p := &llm.Prompt{Messages: history}
		if more != nil {
			more(p)
		}
		if _, err := otel.Model(agenttest.Func(answer), c).Generate(t.Context(), p); err != nil {
			t.Fatal(err)
		}
		return b.span("chat func", 0)
	}
	s := send(c, func(p *llm.Prompt) {
		p.NativeTools = []llm.NativeTool{&native.WebSearch{}}
		p.Output = &llm.OutputSpec{}
	})
	same(t, "input", s["gen_ai.input.messages"].(string), fix(all))
	out := s["gen_ai.output.messages"].(string)
	want := `[{"role":"assistant","parts":[{"type":"text","content":"ok"},{"type":"blob","mime_type":"image/png","modality":"image","size":3},{"type":"transcription","content":"la"},` +
		`{"type":"blob","mime_type":"audio/wav","modality":"audio","size":3},{"type":"compaction","content":"s"},{"type":"server_tool_call_response"`
	if !strings.HasPrefix(out, want) {
		t.Errorf("output is\n%s\nwant\n%s", out, want)
	}
	subset(t, s, map[string]any{"gen_ai.output.type": "json", "gen_ai.conversation.compacted": true})
	if !strings.Contains(s["gen_ai.tool.definitions"].(string), `"type":"web_search"`) {
		t.Error(s["gen_ai.tool.definitions"])
	}
	same(t, "events", b.tree(), "chat func <dachs.retry> <dachs.retry>\n")

	c.OnlyNew = true
	s = send(c, func(p *llm.Prompt) { p.WantsImage = true })
	same(t, "new input", s["gen_ai.input.messages"].(string), fix("["+last))
	same(t, "type", s["gen_ai.output.type"], "image")

	c.Files, c.Redact = true, func(s string) string { return strings.ReplaceAll(s, "ok", "**") }
	s = send(c, nil)
	if in := s["gen_ai.input.messages"].(string); !strings.Contains(in, `{"type":"blob","content":"YWJj","mime_type":"video/mp4"`) {
		t.Error("no files in", in)
	}
	if out := s["gen_ai.output.messages"].(string); !strings.Contains(out, `"content":"**"`) {
		t.Error("not redacted:", out)
	}
	send(c, func(p *llm.Prompt) { p.Messages = llm.History{&llm.Response{}} }) // to be continued by the model
}

func quote(s string) string {
	return `"` + strings.ReplaceAll(strings.ReplaceAll(s, `"`, `\"`), "\n", `\n`) + `"`
}

// brokenModel fails after the first event.
type brokenModel struct{ llm.Model }

func (m brokenModel) Stream(ctx context.Context, p *llm.Prompt) iter.Seq2[llm.StreamEvent, error] {
	return func(yield func(llm.StreamEvent, error) bool) {
		for ev := range m.Model.Stream(ctx, p) {
			yield(ev, nil)
			break
		}
		yield(nil, &llm.APIError{Status: 500})
	}
}

type fakeEmbeddings struct{ err error }

func (fakeEmbeddings) Info() embedding.Info {
	return embedding.Info{Provider: "openai", Name: "text-embedding-3-small"}
}
func (f fakeEmbeddings) Embed(context.Context, *embedding.Request) (*embedding.Result, error) {
	if f.err != nil {
		return nil, f.err
	}
	return &embedding.Result{Vectors: [][]float32{{1, 2, 3}}, Provider: "openai", Model: "text-embedding-3-small", ID: "e1", Usage: llm.Usage{InputTokens: 1_000_000}}, nil
}

type countingEmbeddings struct{ fakeEmbeddings }

func (countingEmbeddings) CountTokens(context.Context, string) (int, error) { return 7, nil }

type fakeImages struct{ err error }

func (fakeImages) Info() llm.Info { return llm.Info{Provider: "google", Name: "painter"} }
func (f fakeImages) Images(context.Context, *imagegen.Request) (*imagegen.Result, error) {
	if f.err != nil {
		return nil, f.err
	}
	return &imagegen.Result{Images: []imagegen.Image{{File: llm.Data([]byte("abc"), "image/png")}}, Usage: llm.Usage{OutputTokens: 5}}, nil
}

type fakeEars struct{ err error }

func (fakeEars) Info() llm.Info { return llm.Info{Provider: "bedrock", Name: "ears"} }
func (f fakeEars) Transcribe(context.Context, *transcribe.Request) (*transcribe.Result, error) {
	if f.err != nil {
		return nil, f.err
	}
	return &transcribe.Result{Text: "hello", Usage: llm.Usage{InputTokens: 8, InputAudioTokens: 8}}, nil
}

func TestOtherModels(t *testing.T) {
	b, c := newBackend(t)
	broken := &llm.APIError{Code: "bad_input"}
	audio := llm.Data([]byte("abc"), "audio/wav")
	for _, err := range []error{nil, broken} {
		_, e1 := otel.Embeddings(fakeEmbeddings{err}, c).Embed(t.Context(), &embedding.Request{Texts: []string{"a", "b"}})
		_, e2 := otel.Images(fakeImages{err}, c).Images(t.Context(), &imagegen.Request{Prompt: "a cat", Input: []*llm.File{llm.Data([]byte("abc"), "image/png")}})
		_, e3 := otel.Transcription(fakeEars{err}, c).Transcribe(t.Context(), &transcribe.Request{Audio: audio, Prompt: "names"})
		for _, got := range []error{e1, e2, e3} {
			if !errors.Is(got, err) {
				t.Error(got)
			}
		}
	}
	same(t, "spans", b.tree(), "embeddings text-embedding-3-small\nimage_generation painter\ntranscription ears\n"+
		"embeddings text-embedding-3-small !bad_input\nimage_generation painter !bad_input\ntranscription ears !bad_input\n")
	subset(t, b.span("embeddings text-embedding-3-small", 0), map[string]any{
		"gen_ai.operation.name": "embeddings", "gen_ai.provider.name": "openai", "gen_ai.embeddings.dimension.count": 3, "gen_ai.response.id": "e1",
		"gen_ai.input.messages": `[{"role":"user","parts":[{"type":"text","content":"a"},{"type":"text","content":"b"}]}]`,
		"operation.cost":        0.02, "gen_ai.usage.input_tokens": 1_000_000,
	})
	subset(t, b.span("image_generation painter", 0), map[string]any{
		"gen_ai.provider.name": "gcp.gemini", "gen_ai.output.type": "image", "gen_ai.usage.output_tokens": 5,
		"gen_ai.input.messages":  `[{"role":"user","parts":[{"type":"text","content":"a cat"},{"type":"blob","mime_type":"image/png","modality":"image","size":3}]}]`,
		"gen_ai.output.messages": `[{"role":"assistant","parts":[{"type":"blob","mime_type":"image/png","modality":"image","size":3}]}]`,
	})
	subset(t, b.span("transcription ears", 0), map[string]any{
		"gen_ai.provider.name":   "aws.bedrock",
		"gen_ai.input.messages":  `[{"role":"user","parts":[{"type":"text","content":"names"},{"type":"blob","mime_type":"audio/wav","modality":"audio","size":3}]}]`,
		"gen_ai.output.messages": `[{"role":"assistant","parts":[{"type":"text","content":"hello"}]}]`,
	})
	m := b.metrics()
	same(t, "embeddings", m["gen_ai.client.embeddings.duration"], []string{
		"1 error.type=bad_input operation.name=embeddings provider.name=openai request.model=text-embedding-3-small",
		"1 operation.name=embeddings provider.name=openai request.model=text-embedding-3-small response.model=text-embedding-3-small"})
	same(t, "tokens", m["gen_ai.client.embeddings.operation.input_tokens"], []string{"1000000 operation.name=embeddings provider.name=openai request.model=text-embedding-3-small response.model=text-embedding-3-small"})
	same(t, "others", len(m["gen_ai.client.inference.duration"]), 4)

	// Prices of the application count, and models that count tokens still do.
	c.Prices = pricing.Default().With("openai", "text-embedding-3-small", pricing.Prices{Input: 1})
	e := otel.Embeddings(countingEmbeddings{}, c)
	if _, err := e.Embed(t.Context(), &embedding.Request{Texts: []string{"a"}}); err != nil {
		t.Error(err)
	}
	same(t, "cost", b.span("embeddings text-embedding-3-small", 2)["operation.cost"], 1.0)
	if n, _ := e.(embedding.TokenCounter).CountTokens(t.Context(), ""); n != 7 {
		t.Error(n)
	}
	if _, ok := otel.Embeddings(fakeEmbeddings{}, c).(embedding.TokenCounter); ok {
		t.Error("it cannot count tokens")
	}
}

func TestProviders(t *testing.T) {
	b, c := newBackend(t)
	for name, want := range map[string]string{
		"openai-chat": "openai", "azure": "azure.ai.openai", "anthropic-foundry": "azure.ai.inference", "google-cloud": "gcp.vertex_ai", "xai": "x_ai", "moonshotai": "moonshot_ai", "groq": "groq", "": "unknown",
	} {
		b.spans.Reset()
		if _, err := otel.Model(namedModel{agenttest.Auto(), name}, c).Generate(t.Context(), &llm.Prompt{}); err != nil {
			t.Fatal(err)
		}
		same(t, name, b.span("chat m", 0)["gen_ai.provider.name"], any(want))
	}
}

type namedModel struct {
	llm.Model
	provider string
}

func (m namedModel) Info() llm.Info { return llm.Info{Provider: m.provider, Name: "m"} }
