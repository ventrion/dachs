package llm_test

import (
	"context"
	"errors"
	"iter"
	"strings"
	"testing"

	"github.com/ventrion/dachs/llm"
)

// echo answers with its instructions.
type echo struct{ err error }

func (echo) Info() llm.Info { return llm.Info{Provider: "echo", Name: "x"} }

func (e echo) Generate(_ context.Context, p *llm.Prompt) (*llm.Response, error) {
	var all []string
	for _, i := range p.Instructions {
		all = append(all, i.Text)
	}
	return &llm.Response{Parts: []llm.ResponsePart{&llm.TextPart{Text: strings.Join(all, "|")}}}, e.err
}

func (e echo) Stream(ctx context.Context, p *llm.Prompt) iter.Seq2[llm.StreamEvent, error] {
	r, err := e.Generate(ctx, p)
	if err != nil {
		return func(yield func(llm.StreamEvent, error) bool) { yield(nil, err) }
	}
	return llm.Replay(r)
}

func TestWithInstructions(t *testing.T) {
	first := llm.WithInstructions(echo{err: llm.ErrOverloaded}, "first")
	second := llm.WithInstructions(llm.WithInstructions(echo{}, "second"), "outer")
	own := []llm.Instruction{{Text: "own"}, {Text: "now", Dynamic: true}}
	p := &llm.Prompt{Instructions: own, Messages: llm.History{llm.UserText("Hi")}}
	m := llm.NewFallback(first, second)
	r, err := m.Generate(t.Context(), p)
	if err != nil || r.Text() != "own|outer|second|now" {
		t.Error(r, err)
	}
	if r, err := llm.Collect(m.Stream(t.Context(), p)); err != nil || r.Text() != "own|outer|second|now" {
		t.Error(r, err)
	}
	if len(p.Instructions) != 2 || p.Instructions[1] != own[1] {
		t.Error("the prompt was changed:", p.Instructions)
	}
	if r, err := llm.WithInstructions(echo{}, "x").Generate(t.Context(), &llm.Prompt{}); err != nil || r.Text() != "x" {
		t.Error(r, err)
	}
}

func init() {
	llm.Register("first-no-key", func(string) (llm.Model, error) { return nil, llm.ErrAuth })
	llm.Register("first-key", func(string) (llm.Model, error) { return echo{}, nil })
}

func TestOpenFirst(t *testing.T) {
	if m, err := llm.OpenFirst("first-no-key:a", "first-key:b", "typo"); err != nil || m != llm.Model(echo{}) {
		t.Error(m, err)
	}
	for want, ids := range map[string][]string{
		"first-no-key:a: authentication failed\nfirst-no-key:b: ": {"first-no-key:a", "first-no-key:b"},
		`unknown provider "fist-key"`:                             {"first-no-key:a", "fist-key:a", "first-key:b"},
		"provider:model":                                          {"gpt", "first-key:b"},
		"no models":                                               nil,
	} {
		if _, err := llm.OpenFirst(ids...); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%q: %v", ids, err)
		}
	}
	if _, err := llm.OpenFirst("first-no-key:a"); !errors.Is(err, llm.ErrAuth) {
		t.Error(err)
	}
}
