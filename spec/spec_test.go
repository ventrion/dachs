package spec_test

import (
	"context"
	"encoding/json/jsontext"
	"errors"
	"strings"
	"testing"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/native"
	"github.com/ventrion/dachs/spec"
	"github.com/ventrion/dachs/tool"
)

type echo struct {
	Prefix string `json:"prefix" description:"Goes before the text"`
	Times  int    `json:"times,omitzero" minimum:"1" default:"2"`
}

func registry(m llm.Model) *spec.Registry {
	r := spec.New()
	r.Open = func(_ context.Context, want spec.Model) (llm.Model, error) {
		if want.Name != "test:model" {
			return nil, errors.New("no such model")
		}
		if _, err := want.Key.Value(); err != nil {
			return nil, err
		}
		return m, nil
	}
	r.Add("echo", "Repeats a text.", func(_ context.Context, c echo) (agent.Option, error) {
		return agent.Tools(tool.New("echo", "Repeats a text.", func(_ context.Context, in struct {
			Text string `json:"text"`
		}) (string, error) {
			return strings.Repeat(c.Prefix+in.Text, c.Times), nil
		})), nil
	})
	return r
}

func TestSpec(t *testing.T) {
	t.Setenv("SPEC_TEST_KEY", "k")
	s, err := spec.Parse([]byte(`{
		"$schema": "x",
		"model": {"name": "test:model", "key": {"env": "SPEC_TEST_KEY"}},
		"name": "helper",
		"instructions": ["Be kind.", "The user is {{.name}}.{{range .pets}} Has {{.}}.{{end}}"],
		"settings": {"max_tokens": 9, "temperature": 0.5},
		"request_timeout": "5s",
		"use": [{"echo": {"prefix": "-"}}, {"thinking": {"effort": "high"}}, "return_schemas", {"native_web_search": {"max_uses": 3}}],
		"data": {"type": "object", "properties": {"name": {"type": "string"}, "pets": {"type": "array"}}},
		"output": {"title": "answer", "type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]},
		"limits": {"requests": 7},
		"meta": {"team": "x"}
	}`))
	if err != nil {
		t.Fatal(err)
	}
	var prompts []*llm.Prompt
	model := agenttest.Script(
		agenttest.Call("echo", `{"text":"a"}`),
		agenttest.Call("answer", `{"n":4}`),
	)
	model.ModelInfo.Profile.NativeTools = []string{native.KindWebSearch}
	opts, err := registry(model).Options(t.Context(), s)
	if err != nil {
		t.Fatal(err)
	}
	opts = append(opts, agent.Use(agent.Hooks{Request: func(ctx context.Context, p *llm.Prompt, next agent.RequestFunc) (*llm.Response, error) {
		prompts = append(prompts, p)
		return next(ctx, p)
	}}))
	a, err := agent.New[any](nil, opts...)
	if err != nil {
		t.Fatal(err)
	}
	r, err := a.Run(t.Context(), "x", spec.Data(map[string]any{"name": "Ada", "pets": []string{"a cat"}}))
	if err != nil {
		t.Fatal(err)
	}
	if m, ok := r.Output.(map[string]any); !ok || m["n"] != 4.0 {
		t.Errorf("%#v", r.Output)
	}
	p := prompts[0]
	if len(p.Instructions) != 2 || p.Instructions[1].Text != "The user is Ada. Has a cat." {
		t.Errorf("%+v", p.Instructions)
	}
	if p.Settings.MaxTokens != 9 || *p.Settings.Temperature != 0.5 || p.Settings.Thinking != llm.EffortHigh || p.Settings.Timeout != 5*time.Second {
		t.Errorf("%+v", p.Settings)
	}
	if w, ok := p.NativeTools[0].(*native.WebSearch); !ok || w.MaxUses != 3 {
		t.Errorf("%+v", p.NativeTools)
	}
	if p.Tools[0].Returns == nil {
		t.Error("return schema is missing")
	}
	if got := prompts[1].Messages[len(prompts[1].Messages)-1].(*llm.Request).Parts[0].(*llm.ToolResultPart); !strings.Contains(string(jsonx.MustMarshal(got)), `"-a-a"`) {
		t.Errorf("%s", jsonx.MustMarshal(got))
	}

	if _, err := a.Run(t.Context(), "x", spec.Data(struct{}{})); err == nil || !strings.Contains(err.Error(), "spec.Data") {
		t.Error("missing data:", err)
	}
}

func TestErrors(t *testing.T) {
	for text, want := range map[string]string{
		`{"modell": "x"}`:      "modell",
		`{"model": "other:x"}`: "no such model",
		`{"model": {"name": "test:model", "key": {"env": "SPEC_TEST_MISSING"}}}`: "SPEC_TEST_MISSING",
		`{"model": {"name": "test:model", "key": "secret"}}`:                     "key",
		`{"use": ["nothing"]}`:                             "there are: caching, echo",
		`{"use": [{"echo": {"prefix": 3}}]}`:               "prefix",
		`{"use": [{"echo": {"prefix": "x", "extra": 1}}]}`: "extra",
		`{"use": ["echo"]}`:                                "prefix",
		`{"use": [{"echo": {}, "thinking": {}}]}`:          "one key",
		`{"use": [{"thinking": {"effort": "much"}}]}`:      "effort",
		`{"instructions": "{{.a"}`:                         "unclosed",
		`{"instructions": "{{.a}} {{if .b}}{{.c.d}}{{end}}", "data": {"properties": {"a": {}, "b": {}}}}`: ".c.d",
		`{"end": "never"}`:             "graceful",
		`{"timeout": 5}`:               "timeout",
		`{"fallback": ["test:model"]}`: "no model",
	} {
		s, err := spec.Parse([]byte(text))
		if err == nil {
			_, err = registry(agenttest.Script()).Options(t.Context(), s)
		}
		if err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%s: %v", text, err)
		}
	}
	// Without Open only the name of a model can be chosen.
	s, _ := spec.Parse([]byte(`{"model": {"name": "openai:x", "base_url": "http://example.com"}}`))
	if _, err := spec.New().Options(t.Context(), s); err == nil || !strings.Contains(err.Error(), "Registry.Open") {
		t.Error(err)
	}
}

func TestModel(t *testing.T) {
	m := agenttest.Script(agenttest.Text("ok"))
	r := spec.New()
	r.Open = func(_ context.Context, m2 spec.Model) (llm.Model, error) {
		if m2.Name != "b" {
			return nil, errors.New("no key for " + m2.Name)
		}
		return m, nil
	}
	s, err := spec.Parse([]byte(`{"model": {"name": "a, b", "instructions": "Be brief."}, "instructions": "Help."}`))
	if err != nil {
		t.Fatal(err)
	}
	if data := string(jsonx.MustMarshal(s.Model)); data != `{"name":"a, b","instructions":"Be brief."}` {
		t.Error(data)
	}
	opts, err := r.Options(t.Context(), s)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := agent.Must(agent.New[string](nil, opts...)).Run(t.Context(), "Hi"); err != nil {
		t.Fatal(err)
	}
	if i := m.Prompts()[0].Instructions; len(i) != 2 || i[1].Text != "Be brief." {
		t.Error(i)
	}
	if _, err := r.Model(t.Context(), spec.Model{Name: "a,c"}); err == nil || err.Error() != "a: no key for a\nc: no key for c" {
		t.Error(err)
	}
}

func TestSchema(t *testing.T) {
	s, err := registry(nil).Schema()
	if err != nil {
		t.Fatal(err)
	}
	for text, ok := range map[string]bool{
		`{"model": "openai:gpt-5.2", "use": ["thinking", {"echo": {"prefix": "x"}}], "timeout": "1m0s", "$schema": "x"}`: true,
		`{"model": {"name": "a:b", "base_url": "http://localhost"}, "instructions": ["a", "b"]}`:                         true,
		`{"use": ["unknown"]}`:               false,
		`{"use": [{"echo": {}}]}`:            false,
		`{"use": [{"echo": "text"}]}`:        false,
		`{"unknown": 1}`:                     false,
		`{"settings": {"thinking": "much"}}`: false,
	} {
		if _, err := s.ValidateJSON([]byte(text)); err == nil != ok {
			t.Errorf("%s: %v", text, err)
		}
	}
	// What is parsed can be written again.
	in := `{"model":"a:b","instructions":["x"],"use":["thinking",{"echo":{"prefix":"x"}}],"timeout":"1m30s"}`
	p, err := spec.Parse([]byte(in))
	if err != nil {
		t.Fatal(err)
	}
	if out, err := jsonx.Marshal(p); err != nil || string(out) != in {
		t.Errorf("%s, %v", out, err)
	}
	if !jsontext.Value(jsonx.MustMarshal(s)).IsValid() {
		t.Error("invalid schema")
	}
}
