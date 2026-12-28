package shape_test

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/ventrion/dachs/agent"
	at "github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/jsonschema"
	"github.com/ventrion/dachs/kit/shape"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/store"
)

const offers = `{"name":"offers","schema":{"type":"object","description":"Offers by price.","properties":{"best":{"type":"string","description":"The best"},"prices":{"type":"array","items":{"$ref":"#/$defs/price"}}},"required":["best"],"$defs":{"price":{"type":"number","minimum":0}}}}`

func texts(h llm.History) (list []string) {
	for _, m := range h {
		if r, ok := m.(*llm.Request); ok {
			for _, p := range r.Parts {
				switch p := p.(type) {
				case *llm.ToolResultPart:
					list = append(list, p.Text)
				case *llm.RetryPart:
					list = append(list, p.Text)
				}
			}
		}
	}
	return list
}

func tools(p *llm.Prompt) string {
	var names []string
	for _, t := range p.Tools {
		names = append(names, t.Name)
	}
	return strings.Join(names, " ")
}

func TestDesigned(t *testing.T) {
	data := &store.Memory{}
	c := shape.Config{Store: data, Space: "acme"}
	m := at.Script(
		at.Call("choose_output", `{}`),
		at.Text("Here it is."),
		at.Call("design_output", offers),
		at.Call("submit_output", `{"prices":[1]}`),
		at.Call("submit_output", `{"best":"A","prices":[-1]}`),
		at.Call("submit_output", `{"best":"A","prices":[1.5]}`),
	)
	a := agent.Must(agent.New[shape.Document](m, shape.Designed(c), agent.OutputRetries(3), agent.ToolRetries(3)))
	r, err := a.Run(t.Context(), "x")
	if err != nil {
		t.Fatal(err)
	}
	var got struct {
		Best   string    `json:"best"`
		Prices []float64 `json:"prices"`
	}
	if err := r.Output.Decode(&got); err != nil || got.Best != "A" || len(got.Prices) != 1 {
		t.Error(got, err)
	}
	if o := r.Output; o.Name != "offers" || o.Version != 1 || o.Schema.Property("best") == nil {
		t.Errorf("%+v", o)
	}
	for i, want := range []string{"none yet", "design_output", "no description: prices", "best", "0", "Delivered"} {
		if s := texts(r.Conversation.Messages)[i]; !strings.Contains(s, want) {
			t.Errorf("%d: %s", i, s)
		}
	}
	p := m.Prompts()
	if a, b := tools(p[2]), tools(p[3]); strings.Contains(a, "submit") || !strings.Contains(b, "submit_output") {
		t.Error(a, "|", b)
	}

	// The next agent finds it, and changes it.
	bigger := strings.Replace(offers, `"best":{`, `"worst":{"type":"string"},"best":{`, 1)
	m = at.Script(
		at.Call("choose_output", `{}`),
		at.Call("choose_output", `{"name":"offer"}`),
		at.Call("choose_output", `{"name":"offers"}`),
		at.Call("design_output", offers),
		at.Call("design_output", bigger),
		at.Call("submit_output", `{"best":"B","worst":"A"}`),
	)
	a = agent.Must(agent.New[shape.Document](m, shape.Designed(c)))
	if r, err = a.Run(t.Context(), "x"); err != nil {
		t.Fatal(err)
	}
	if r.Output.Version != 2 {
		t.Error(r.Output.Version)
	}
	for i, want := range []string{"- offers: Offers by price. (best, prices)", `no "offer"`, "version 1", "version 1", "version 2"} {
		if s := texts(r.Conversation.Messages)[i]; !strings.Contains(s, want) {
			t.Errorf("%d: %s", i, s)
		}
	}
	all, err := c.Shapes(t.Context())
	if err != nil || len(all) != 2 || all[0].Version != 2 {
		t.Error(all, err)
	}
	if other, _ := (shape.Config{Store: data, Space: "other"}).Shapes(t.Context()); len(other) != 0 {
		t.Error("shapes of somebody else")
	}
}

func TestConversation(t *testing.T) {
	// Without a store, the shape is a part of the conversation. Text is possible too.
	m := at.Script(at.Call("design_output", offers), at.Text("What about it?"), at.Call("submit_output", `{"best":"A"}`))
	a := agent.Must(agent.New[any](m, shape.Designed(shape.Config{Guide: "Design."}), agent.Output(agent.Text())))
	r, err := a.Run(t.Context(), "x")
	if err != nil || r.Output != "What about it?" {
		t.Fatal(r, err)
	}
	r, err = a.Run(t.Context(), "y", agent.Continue(r.Conversation))
	if err != nil {
		t.Fatal(err)
	}
	if d := r.Output.(shape.Document); d.Version != 1 || string(d.Data) != `{"best":"A"}` {
		t.Errorf("%+v", d)
	}

	start := &shape.Shape{Name: "s", Version: 7, Schema: jsonschema.Object(jsonschema.Prop("n", jsonschema.String("")))}
	b := agent.Must(agent.New[shape.Document](at.Script(at.Call("submit_output", `{"n":"1"}`)), shape.Designed(shape.Config{Start: start})))
	if r, err := b.Run(t.Context(), "x"); err != nil || r.Output.Version != 7 {
		t.Error(r, err)
	}
	for _, s := range []*shape.Shape{{}, {Name: "x"}, {Schema: start.Schema}} {
		if _, err := agent.New[shape.Document](at.Script(), shape.Designed(shape.Config{Start: s})); err == nil {
			t.Error("no error")
		}
	}
}

func TestLint(t *testing.T) {
	for want, schema := range map[string]string{
		"has to be object":     `{"type":"array"}`,
		"no properties":        `{"type":"object"}`,
		"does not refer":       `{"type":"object","properties":{"a":{"$ref":"https://example.com/x"}}}`,
		`"#/$defs/b"`:          `{"type":"object","properties":{"a":{"$ref":"#/$defs/b"}}}`,
		"pattern":              `{"type":"object","properties":{"a":{"type":"string","pattern":"(?<=x)y"}}}`,
		`keyword "x-go"`:       `{"type":"object","properties":{"a":{"type":"string","x-go":1}}}`,
		"not a JSON Schema":    `{"type":5}`,
		"too large":            fmt.Sprintf(`{"type":"object","properties":{"a":{"type":"string","description":%q}}}`, strings.Repeat("x", 70_000)),
		"nothing about prices": `{"type":"object","properties":{"price":{"type":"string"}}}`,
	} {
		m := at.Script(at.Call("design_output", `{"name":"x","schema":`+schema+`}`), at.Fail(errors.New("stop")))
		var h llm.History
		a := agent.Must(agent.New[shape.Document](m, shape.Designed(shape.Config{Check: func(_ context.Context, _ string, s *jsonschema.Schema) error {
			return llm.Retryf("nothing about prices")
		}})))
		_, err := a.Run(t.Context(), "x")
		if e, ok := errors.AsType[*agent.RunError](err); ok {
			h = e.Conversation.Messages
		}
		if s := strings.Join(texts(h), "\n"); !strings.Contains(s, want) {
			t.Errorf("%s: %s", want, s)
		}
	}
}
