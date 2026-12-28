package mcp

import (
	"context"
	"fmt"

	sdk "github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/ventrion/dachs/llm"
)

// Read returns the contents of a resource as llm.Text and *llm.File values,
// which agent.Attach and llm.User accept. The method Resources of the [Server.Session]
// lists what there is.
func (s *Server) Read(ctx context.Context, uri string) ([]llm.Content, error) {
	var res *sdk.ReadResourceResult
	err := s.do(ctx, s.Timeout, "reading "+uri, true, func(ctx context.Context, l *link) (err error) {
		ctx = context.WithValue(ctx, callKey{}, true)
		res, err = l.session.ReadResource(ctx, &sdk.ReadResourceParams{URI: uri})
		return err
	})
	if err != nil {
		return nil, err
	}
	var out []llm.Content
	for _, c := range res.Contents {
		out = append(out, resourceContent(c))
	}
	return out, nil
}

// Prompt returns a prompt of the server as a conversation, for agent.History.
// The method Prompts of the [Server.Session] lists what there is.
func (s *Server) Prompt(ctx context.Context, name string, args map[string]string) (llm.History, error) {
	var res *sdk.GetPromptResult
	err := s.do(ctx, s.Timeout, "getting prompt "+name, true, func(ctx context.Context, l *link) (err error) {
		ctx = context.WithValue(ctx, callKey{}, true)
		res, err = l.session.GetPrompt(ctx, &sdk.GetPromptParams{Name: name, Arguments: args})
		return err
	})
	if err != nil {
		return nil, err
	}
	var h llm.History
	for _, m := range res.Messages {
		content, err := s.contentOf(ctx, m.Content)
		if err != nil {
			return nil, err
		}
		switch m.Role {
		case "user":
			h = append(h, llm.User(content...))
		case "assistant":
			r := &llm.Response{}
			for _, c := range content {
				switch c := c.(type) {
				case llm.Text:
					r.Parts = append(r.Parts, &llm.TextPart{Text: string(c)})
				case *llm.File:
					r.Parts = append(r.Parts, &llm.FilePart{File: c})
				}
			}
			h = append(h, r)
		default:
			return nil, fmt.Errorf("mcp: %s: prompt %s has a message of %q", s.name(), name, m.Role)
		}
	}
	return h, nil
}
