// Rag answers questions about documents. The model searches them with a tool, by
// meaning, as often as it needs to.
//
//	go run ./examples/rag docs "How do I add a provider?"
package main

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"io/fs"
	"log"
	"os"
	"slices"
	"strings"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/embedding"
	"github.com/ventrion/dachs/llm"
	_ "github.com/ventrion/dachs/provider/all"
	"github.com/ventrion/dachs/tool"
)

type section struct {
	File, Text string
	vector     []float32
}

// index is small enough to be kept in memory. Use the vector search of your
// database if yours is not; only Search changes.
type index struct {
	model    embedding.Model
	sections []section
}

// read splits the Markdown files below a directory at their headings.
func read(ctx context.Context, model embedding.Model, files fs.FS) (*index, error) {
	x := &index{model: model}
	err := fs.WalkDir(files, ".", func(name string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() || !strings.HasSuffix(name, ".md") {
			return err
		}
		data, err := fs.ReadFile(files, name)
		for i, text := range strings.Split("\n"+string(data), "\n#") {
			if i > 0 {
				text = "#" + text
			}
			if text = strings.TrimSpace(text); text != "" {
				x.sections = append(x.sections, section{File: name, Text: text})
			}
		}
		return err
	})
	if err != nil {
		return nil, err
	}
	var texts []string
	for _, s := range x.sections {
		texts = append(texts, s.Text)
	}
	vectors, err := embedding.Documents(ctx, model, texts...)
	for i, v := range vectors {
		x.sections[i].vector = v
	}
	return x, err
}

type query struct {
	Text string `json:"text" description:"What to look for, in your own words"`
}

func (x *index) Search(ctx context.Context, q query) ([]section, error) {
	v, err := embedding.Query(ctx, x.model, q.Text)
	if err != nil {
		return nil, err
	}
	best := slices.Clone(x.sections)
	slices.SortStableFunc(best, func(a, b section) int {
		return cmp.Compare(embedding.Cosine(v, b.vector), embedding.Cosine(v, a.vector))
	})
	return best[:min(len(best), 4)], nil
}

func newAgent(model llm.Model, x *index) (*agent.Agent[string], error) {
	return agent.New[string](model,
		agent.Instructions("Answer questions about the documents. Search first, and name the files your answer comes from. If they do not say it, say so."),
		agent.Tools(tool.New("search", "Search the documents.", x.Search, tool.OfKind(tool.Searches))),
	)
}

func run(ctx context.Context, model llm.Model) error {
	if len(os.Args) < 3 {
		return errors.New("usage: rag directory question")
	}
	vectors, err := embedding.Open(cmp.Or(os.Getenv("DACHS_EMBEDDINGS"), "openai:text-embedding-3-small"))
	if err != nil {
		return err
	}
	x, err := read(ctx, vectors, os.DirFS(os.Args[1]))
	if err != nil {
		return err
	}
	a, err := newAgent(model, x)
	if err != nil {
		return err
	}
	s := a.Stream(ctx, strings.Join(os.Args[2:], " "))
	for text := range s.Text() {
		fmt.Print(text)
	}
	fmt.Println()
	_, err = s.Result()
	return err
}

func main() {
	model, err := llm.Open(cmp.Or(os.Getenv("DACHS_MODEL"), "anthropic:claude-sonnet-5-6"))
	if err != nil {
		log.Fatal(err)
	}
	if err := run(context.Background(), model); err != nil {
		log.Fatal(err)
	}
}
