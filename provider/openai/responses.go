package openai

import (
	"cmp"
	"context"
	"encoding/json/jsontext"
	"iter"
	"net/http"
	"net/url"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/ventrion/dachs/internal/httpx"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/internal/safehttp"
	"github.com/ventrion/dachs/llm"
)

// Responses returns a model served by the Responses API. It implements
// [llm.TokenCounter], [llm.Compactor] and [llm.Batcher].
func (c Client) Responses(model string) llm.Model {
	m := &responses{client: c.http(), name: model}
	m.profile, m.quirks = c.describe(model)
	m.client.Classify = m.quirks.Classify
	if c.Describe == nil && !strings.HasPrefix(model, "gpt-6.3-astra") { // the only model known to hear
		m.profile.InputTypes = slices.DeleteFunc(slices.Clone(m.profile.InputTypes), func(t string) bool { return t == "audio/" })
	}
	m.batcher = batcher{
		client: m.client, name: model, endpoint: "/v1/responses",
		request: func(ctx context.Context, p *llm.Prompt) (map[string]any, error) { return m.body(ctx, p, false) },
		response: func(body []byte) (*llm.Response, error) {
			var out apiResponse
			if err := jsonx.Unmarshal(body, &out); err != nil {
				return nil, m.malformed(err.Error(), body)
			}
			return m.parse(&out)
		},
	}
	return m
}

type responses struct {
	batcher
	client  *httpx.Client
	name    string
	profile llm.Profile
	quirks  Quirks
	fetch   safehttp.Fetcher
}

func (m *responses) Info() llm.Info {
	return llm.Info{Provider: m.client.Provider, Name: m.name, Profile: m.profile}
}

func (m *responses) Generate(ctx context.Context, p *llm.Prompt) (*llm.Response, error) {
	out, err := m.complete(ctx, p)
	if err != nil {
		return nil, err
	}
	return m.parse(out)
}

// parse evaluates a complete response.
func (m *responses) parse(out *apiResponse) (*llm.Response, error) {
	var failure error
	r := m.reader(func(_ llm.StreamEvent, err error) bool { failure = err; return true })
	r.about(out)
	if r.finish(out); failure != nil {
		return nil, failure
	}
	return r.a.Response, nil
}

// complete returns the whole response to a prompt.
func (m *responses) complete(ctx context.Context, p *llm.Prompt) (*apiResponse, error) {
	if id := m.suspended(p); id != "" {
		return m.await(ctx, p, &apiResponse{ID: id, Status: "queued"})
	}
	body, err := m.body(ctx, p, false)
	if err != nil {
		return nil, err
	}
	var out apiResponse
	if _, err := m.client.JSON(ctx, httpx.Request{Path: "/responses", Body: body, Settings: p.Settings, Model: m.name}, &out); err != nil {
		return nil, err
	}
	if !out.pending() {
		return &out, nil
	}
	if err := pause(ctx, pollEvery(p)); err != nil {
		m.abandon(ctx, out.ID)
		return nil, err
	}
	done, err := m.await(ctx, p, &out)
	if err != nil {
		m.abandon(ctx, out.ID)
	}
	return done, err
}

// suspended returns the ID of the response that p ends with, if OpenAI has not
// been seen to complete it.
func (m *responses) suspended(p *llm.Prompt) string {
	if len(p.Messages) == 0 {
		return ""
	}
	r, ok := p.Messages[len(p.Messages)-1].(*llm.Response)
	if !ok || r.State != llm.Suspended || r.Provider != m.client.Provider {
		return ""
	}
	return r.ID
}

func pollEvery(p *llm.Prompt) time.Duration {
	return cmp.Or(options(p.Settings).PollEvery, 2*time.Second)
}

func pause(ctx context.Context, d time.Duration) error {
	select {
	case <-ctx.Done():
		return context.Cause(ctx)
	case <-time.After(d):
		return nil
	}
}

// maxFailures is how many times in a row reading a background response may
// fail for a reason that can pass.
const maxFailures = 5

// await reads a response that is made in the background until it is complete.
func (m *responses) await(ctx context.Context, p *llm.Prompt, r *apiResponse) (*apiResponse, error) {
	req := m.retrieve(p, r.ID)
	for failures := 0; ; {
		var out apiResponse
		_, err := m.client.JSON(ctx, req, &out)
		switch {
		case err == nil && !out.pending():
			return &out, nil
		case err == nil:
			failures = 0
		case !llm.IsTransient(err) || failures == maxFailures:
			return nil, err
		default:
			failures++
		}
		if err := pause(ctx, pollEvery(p)); err != nil {
			return nil, err
		}
	}
}

// retrieve returns the request for a stored response.
func (m *responses) retrieve(p *llm.Prompt, id string) httpx.Request {
	q := url.Values{}
	if include := m.include(p, false); len(include) > 0 {
		q["include[]"] = include
	}
	return httpx.Request{Method: http.MethodGet, Path: "/responses/" + url.PathEscape(id), Query: q, Settings: p.Settings, Model: m.name}
}

// abandon stops a background response whose ID nobody will get to know.
func (m *responses) abandon(ctx context.Context, id string) {
	ctx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 10*time.Second)
	defer cancel()
	// If this fails, the response is completed in vain. There is nothing else to do.
	_, _ = m.client.JSON(ctx, httpx.Request{Path: "/responses/" + url.PathEscape(id) + "/cancel", Model: m.name}, nil)
}

func (m *responses) Stream(ctx context.Context, p *llm.Prompt) iter.Seq2[llm.StreamEvent, error] {
	return func(yield func(llm.StreamEvent, error) bool) {
		r := m.reader(yield)
		if m.suspended(p) != "" { // it may not have been created as a stream, so wait for the whole
			out, err := m.complete(ctx, p)
			if err != nil {
				r.fail(err)
				return
			}
			r.about(out)
			r.finish(out)
			return
		}
		body, err := m.body(ctx, p, false)
		if err != nil {
			r.fail(err)
			return
		}
		body["stream"] = true
		background := body["background"] == true
		req := httpx.Request{Path: "/responses", Body: body, Settings: p.Settings, Model: m.name}
		for failures := 0; ; failures++ {
			before := r.sequence
			err := r.stream(m.client.Events(ctx, req))
			if r.finished {
				return
			}
			id := r.a.Response.ID
			if !background || id == "" {
				r.a.Fail(err)
				return
			}
			// The connection is lost, but the response goes on.
			if r.sequence > before {
				failures = 0
			}
			if llm.IsTransient(err) && failures < maxFailures {
				err = pause(ctx, pollEvery(p))
			}
			if err != nil || r.a.Stopped() {
				m.abandon(ctx, id)
				r.a.Fail(err)
				return
			}
			req = m.retrieve(p, id)
			req.Query.Set("stream", "true")
			req.Query.Set("starting_after", strconv.Itoa(r.sequence))
		}
	}
}

// stream reads events until the response is finished or nobody listens. It
// returns the reason if neither happens.
func (r *itemReader) stream(events iter.Seq2[httpx.Event, error]) error {
	for ev, err := range events {
		if err != nil {
			return err
		}
		if r.event(ev.Data); r.finished || r.a.Stopped() {
			return nil
		}
	}
	return r.model.malformed("the stream ended before the response was complete", nil)
}

// CountTokens implements [llm.TokenCounter].
func (m *responses) CountTokens(ctx context.Context, p *llm.Prompt) (int, error) {
	var out struct {
		Tokens int `json:"input_tokens"`
	}
	err := m.ask(ctx, p, "/responses/input_tokens", false, &out, "input", "instructions", "tools", "tool_choice", "parallel_tool_calls",
		"previous_response_id", "conversation", "reasoning", "text", "truncation")
	return out.Tokens, err
}

// Compact implements [llm.Compactor].
func (m *responses) Compact(ctx context.Context, p *llm.Prompt) (*llm.Response, error) {
	r := m.reader(func(llm.StreamEvent, error) bool { return true })
	var out apiResponse
	err := m.ask(ctx, p, "/responses/compact", true, &out, "input", "instructions",
		"previous_response_id", "service_tier", "prompt_cache_key", "prompt_cache_retention", "prompt_cache_options")
	if err != nil {
		return nil, err
	}
	r.about(&out)
	var kept []any
	for _, raw := range out.Output {
		var item map[string]any
		if err := jsonx.Unmarshal(raw, &item); err != nil {
			return nil, m.malformed(err.Error(), raw)
		}
		if item["type"] == "compaction" {
			r.item(raw)
			break
		}
		kept = append(kept, item)
	}
	if len(r.a.Response.Parts) == 0 {
		return nil, m.malformed("there is no compaction in the response", jsontext.Value(jsonx.MustMarshal(out.Output)))
	}
	if len(kept) > 0 {
		r.a.Response.Parts[0].(*llm.CompactionPart).Origin.Details = map[string]any{"kept": kept}
	}
	r.detail("compaction", true) // the ID is not one of a response that can be continued
	if out.Usage != nil {
		r.a.Response.Usage = out.Usage.convert()
	}
	r.a.Finish()
	return r.a.Response, nil
}

// ask sends the given fields of the request for a response to an endpoint that
// does something else with them.
func (m *responses) ask(ctx context.Context, p *llm.Prompt, path string, compact bool, out any, fields ...string) error {
	all, err := m.body(ctx, p, compact)
	if err != nil {
		return err
	}
	body := map[string]any{"model": m.name}
	for _, k := range fields {
		if v, ok := all[k]; ok {
			body[k] = v
		}
	}
	s := p.Settings
	s.Body = nil // meant for the request for a response
	_, err = m.client.JSON(ctx, httpx.Request{Path: path, Body: body, Settings: s, Model: m.name}, out)
	return err
}
