package search

import (
	"context"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/embedding"
	"github.com/ventrion/dachs/spec"
	"github.com/ventrion/dachs/store"
	"github.com/ventrion/dachs/workspace"
)

// Register adds the ability search_workspace to a registry, for agents that are
// described by a spec. s keeps the index and must be for ws alone; it can be
// nil. The package of the provider for embeddings must be linked in.
//
//	{"search_workspace": {"embedder": "openai:text-embedding-3-small", "judge": "openai:gpt-5.2-mini", "hidden": [".env*"]}}
func Register(r *spec.Registry, ws workspace.Workspace, s store.Store) {
	r.Add("search_workspace", "Gives the agent a tool that finds the places in the workspace that answer a question.", func(ctx context.Context, c struct {
		Embedder string      `json:"embedder,omitzero" description:"Model for embeddings, such as openai:text-embedding-3-small, to find what is said in other words. The files are sent to it"`
		Judge    *spec.Model `json:"judge,omitempty" description:"A small model that drops what does not belong to the answer"`
		Hidden   []string    `json:"hidden,omitempty" description:"Patterns of files that are never read, as in a .gitignore file"`
	}) (agent.Option, error) {
		o := Options{Hidden: c.Hidden}
		var err error
		if c.Embedder != "" {
			if o.Embedder, err = embedding.Open(c.Embedder); err != nil {
				return nil, err
			}
			if s != nil {
				// Vectors of different models have nothing in common.
				o.Store = store.Sub(s, store.Key(c.Embedder))
			}
		}
		if c.Judge != nil {
			if o.Judge, err = r.Model(ctx, *c.Judge); err != nil {
				return nil, err
			}
		}
		return Workspace(ws, o), nil
	})
}
