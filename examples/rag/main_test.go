package main

import (
	"context"
	"strings"
	"testing"
	"testing/fstest"

	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/embedding"
	"github.com/ventrion/dachs/llm"
)

// letters is an embedding model by which texts are alike that have the same letters.
type letters struct{}

func (letters) Info() embedding.Info { return embedding.Info{Name: "letters"} }

func (letters) Embed(_ context.Context, r *embedding.Request) (*embedding.Result, error) {
	res := &embedding.Result{}
	for _, text := range r.Texts {
		v := make([]float32, 26)
		for _, c := range strings.ToLower(text) {
			if c >= 'a' && c <= 'z' {
				v[c-'a']++
			}
		}
		res.Vectors = append(res.Vectors, v)
	}
	return res, nil
}

func Test(t *testing.T) {
	files := fstest.MapFS{
		"a.md":     {Data: []byte("# Zebras\nzz zz zz\n# Oxen\nxx xx xx\n")},
		"b/c.md":   {Data: []byte("quick qq qq\n## Yaks\nyy yy yy yy\n## Pumas\npp pp\n")},
		"code.txt": {Data: []byte("zzzzz")},
	}
	x, err := read(t.Context(), letters{}, files)
	if err != nil || len(x.sections) != 5 {
		t.Fatal(x, err)
	}
	m := agenttest.Script(agenttest.Call("search", `{"text":"zz"}`), agenttest.Text("See a.md."))
	a, err := newAgent(m, x)
	if err != nil {
		t.Fatal(err)
	}
	if res, err := a.Run(t.Context(), "What about zebras?"); err != nil || res.Output != "See a.md." {
		t.Fatal(res, err)
	}
	if r := m.Prompts()[1].Messages[2].(*llm.Request).Parts[0].(*llm.ToolResultPart); !strings.HasPrefix(r.Text, `[{"File":"a.md","Text":"# Zebras`) {
		t.Errorf("%s", r.Text)
	}
}
