package google

import (
	"context"
	"errors"
	"iter"

	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
)

// Model returns a model that writes text, calls tools or makes images.
//
// Of the settings, LogitBias, ParallelTools and Cache have no equivalent and
// are ignored, as are Temperature, TopP, TopK and the penalties by models that
// no longer support them. So are the sizes and limits of native tools, but a
// list of domains is refused where it cannot be enforced.
//
// Before Gemini 3, models cannot combine native tools with other tools, or
// tools with output constrained by a schema. Such requests are refused.
//
// Models of the Gemini API also implement llm.Batcher.
func (c Client) Model(name string) llm.Model {
	m := c.model(name)
	if m.service.cloud {
		return m
	}
	return &batcher{m}
}

func (c Client) model(name string) *model {
	m := &model{service: c.service(), name: name}
	m.profile, m.traits = describe(name, m.service.cloud)
	return m
}

type model struct {
	service *service
	name    string
	profile llm.Profile
	traits  traits
}

func (m *model) Info() llm.Info {
	return llm.Info{Provider: m.service.Provider, Name: m.name, Profile: m.profile}
}

func (m *model) Generate(ctx context.Context, p *llm.Prompt) (*llm.Response, error) {
	req, err := m.request(ctx, p, false)
	if err != nil {
		return nil, err
	}
	var g generation
	if _, err := m.service.JSON(ctx, req, &g); err != nil {
		return nil, err
	}
	return m.response(&g)
}

// response converts a complete response, which is a stream with a single chunk.
func (m *model) response(g *generation) (*llm.Response, error) {
	var failure error
	r := reader{model: m, a: llm.NewAssembler(func(_ llm.StreamEvent, err error) bool {
		failure = err
		return true
	})}
	r.add(g)
	r.finish()
	if failure != nil {
		return nil, failure
	}
	return r.a.Response, nil
}

func (m *model) Stream(ctx context.Context, p *llm.Prompt) iter.Seq2[llm.StreamEvent, error] {
	return func(yield func(llm.StreamEvent, error) bool) {
		r := reader{model: m, a: llm.NewAssembler(yield)}
		req, err := m.request(ctx, p, true)
		if err != nil {
			r.a.Fail(err)
			return
		}
		for event, err := range m.service.Events(ctx, req) {
			if err != nil {
				r.a.Fail(err)
				return
			}
			var chunk generation
			if err := jsonx.Unmarshal(event.Data, &chunk); err != nil {
				r.a.Fail(m.badResponse(err.Error(), event.Data))
				return
			}
			if r.add(&chunk); r.a.Stopped() {
				return
			}
		}
		r.finish()
	}
}

// lateError returns an error that came inside a successful response. The status
// is the one Google would have answered with otherwise.
func (m *model) lateError(status int, body []byte) error {
	err := m.service.Error(status, nil, body, m.name)
	if e, ok := errors.AsType[*llm.APIError](err); ok {
		e.Status = 0
	}
	return err
}

func (m *model) badResponse(message string, body []byte) error {
	return &llm.APIError{Provider: m.service.Provider, Model: m.name, Kind: llm.ErrBadResponse, Message: message, Body: body}
}

// CountTokens implements llm.TokenCounter.
func (m *model) CountTokens(ctx context.Context, p *llm.Prompt) (int, error) {
	req, err := m.request(ctx, p, false)
	if err != nil {
		return 0, err
	}
	if req.Path, err = m.service.path(ctx, m.name, "countTokens"); err != nil {
		return 0, err
	}
	body := req.Body.(map[string]any)
	if m.service.cloud {
		// Only these are counted, and anything else is refused.
		count := map[string]any{}
		for _, k := range []string{"contents", "systemInstruction", "tools", "generationConfig"} {
			if v, ok := body[k]; ok {
				count[k] = v
			}
		}
		req.Body = count
	} else {
		body["model"] = resource(m.name, false)
		req.Body = map[string]any{"generateContentRequest": body}
	}
	req.Settings.Body = nil // meant for another method
	var out struct {
		Total int `json:"totalTokens"`
	}
	if _, err := m.service.JSON(ctx, req, &out); err != nil {
		return 0, err
	}
	return out.Total, nil
}
