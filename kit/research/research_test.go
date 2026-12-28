package research_test

import (
	"context"
	"errors"
	"fmt"
	"regexp"
	"slices"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/kit/research"
	"github.com/ventrion/dachs/kit/web"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/native"
	"github.com/ventrion/dachs/spec"
	"github.com/ventrion/dachs/store"
	"github.com/ventrion/dachs/tool"
)

func must(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}

// pages is a small web: a search finds the page named like its first word.
var pages = web.Options{
	Search: func(_ context.Context, q web.Query) ([]web.Result, error) {
		time.Sleep(time.Second)
		name, _, _ := strings.Cut(q.Text, " ")
		return []web.Result{{URL: "https://example.com/" + name, Title: "On " + name}}, nil
	},
	Fetch: func(_ context.Context, url string) (*web.Page, error) {
		return &web.Page{URL: url, Title: "Page", Text: "Facts."}, nil
	},
}

func say(text string) *llm.Response {
	return &llm.Response{Parts: []llm.ResponsePart{&llm.TextPart{Text: text}}}
}

func calls(tool string, args ...string) *llm.Response {
	r := &llm.Response{}
	for i, a := range args {
		c := agenttest.ToolCall(tool, a)
		c.CallID = fmt.Sprintf("%s-%d", tool, i)
		r.Parts = append(r.Parts, c)
	}
	return r
}

func has(p *llm.Prompt, name string) bool {
	return slices.ContainsFunc(p.Tools, func(t llm.ToolSpec) bool { return t.Name == name })
}

// last returns the results in the last message, and what has to be corrected.
func last(p *llm.Prompt) (results []*llm.ToolResultPart, retry string) {
	for _, part := range p.Messages[len(p.Messages)-1].(*llm.Request).Parts {
		switch part := part.(type) {
		case *llm.ToolResultPart:
			results = append(results, part)
		case *llm.RetryPart:
			retry += part.Text
		}
	}
	return results, retry
}

var found = regexp.MustCompile(`\[(\d+)\] On (\w+)`)

// helper is a model that searches for the question and cites what it finds.
func helper(p *llm.Prompt) *llm.Response {
	results, _ := last(p)
	if len(results) == 0 {
		question := p.Messages[len(p.Messages)-1].(*llm.Request).Parts
		for _, part := range question {
			if u, ok := part.(*llm.UserPart); ok {
				return calls("web_search", fmt.Sprintf(`{"query":%q}`, u.Text()))
			}
		}
	}
	m := found.FindStringSubmatch(results[0].Text)
	return say(fmt.Sprintf("%s is good [%s](https://example.com/%s).", m[2], m[1], m[2]))
}

func TestResearch(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		step := 0
		var asked []*llm.Prompt
		m := agenttest.Func(func(_ context.Context, p *llm.Prompt) (*llm.Response, error) {
			if !has(p, "research") {
				return helper(p), nil
			}
			asked = append(asked, p)
			results, retry := last(p)
			switch step++; step {
			case 1:
				return calls("research", `{"question":"bolt"}`, `{"question":"badger"}`, `{"question":"bolt again"}`, `{"question":" "}`), nil
			case 2:
				var text []string
				for _, r := range results {
					text = append(text, r.Text)
				}
				if all := strings.Join(text, "\n"); strings.Count(all, "<material>") != 3 || !strings.Contains(all, "badger is good") || !strings.Contains(all, "The question is empty") {
					t.Error(all)
				}
				return say("Use bbolt [1](https://example.com/other), not [7](https://example.com/x)."), nil
			case 3:
				if !strings.Contains(retry, "The address of source 1 is https://example.com/b") || !strings.Contains(retry, "There is no source 7.") {
					t.Error(retry)
				}
				one, two := "bolt", "badger"
				if strings.Contains(retry, "1 is https://example.com/badger") {
					one, two = two, one
				}
				return say(fmt.Sprintf("Use [1](https://example.com/%s#top) or [2](<https://example.com/%s>).", one, two)), nil
			}
			return nil, errors.New("too many requests")
		})
		nested := 0
		a, err := agent.New[string](m, research.New(research.Options{Web: pages}), agent.OnEvent(func(_ context.Context, ev agent.Event) {
			if n, ok := ev.(*agent.Nested); ok && n.Agent == "researcher" {
				nested++
			}
		}))
		must(t, err)
		start := time.Now()
		res, err := a.Run(t.Context(), "Which database?")
		must(t, err)
		if d := time.Since(start); d != time.Second {
			t.Errorf("the parts were looked into one after the other: %v", d)
		}
		sources := web.Sources(res.Conversation.Messages)
		if cited := web.Cited(res.Output, sources); len(sources) != 2 || len(cited) != 2 || cited[0].ID != 1 {
			t.Errorf("%v\n%v", sources, cited)
		}
		if nested == 0 {
			t.Error("the helpers cannot be watched")
		}
		for _, name := range []string{"web_search", "web_fetch", "write_plan"} {
			if !has(asked[0], name) {
				t.Errorf("%s is missing", name)
			}
		}

		// The numbers are known in the next run, too.
		step = 0
		next := agenttest.Func(func(ctx context.Context, p *llm.Prompt) (*llm.Response, error) {
			if step++; step == 1 {
				return calls("web_search", `{"query":"sqlite"}`), nil
			}
			results, _ := last(p)
			return say(results[0].Text), nil
		})
		res, err = a.Run(t.Context(), "And sqlite?", agent.Continue(res.Conversation), agent.Model(next))
		must(t, err)
		if !strings.Contains(res.Output, "[3] On sqlite") {
			t.Error(res.Output)
		}
	})
}

// TestRestart interrupts a workflow while one of two helpers is still searching.
func TestRestart(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		var mu sync.Mutex
		var searched []string
		o := pages
		o.Search = func(ctx context.Context, q web.Query) ([]web.Result, error) {
			if q.Text == "badger" {
				time.Sleep(2 * time.Second) // until the other one has finished
			}
			mu.Lock()
			searched = append(searched, q.Text)
			second := len(searched) == 2
			mu.Unlock()
			if second {
				cancel()
				return nil, ctx.Err()
			}
			return pages.Search(ctx, q)
		}
		m := agenttest.Func(func(_ context.Context, p *llm.Prompt) (*llm.Response, error) {
			results, _ := last(p)
			switch {
			case !has(p, "research"):
				return helper(p), nil
			case len(results) == 0:
				return calls("research", `{"question":"bolt"}`, `{"question":"badger"}`), nil
			}
			return say(results[0].Text + results[1].Text), nil
		})
		a, err := agent.New[string](m, research.New(research.Options{Web: o}), durable.Agent())
		must(t, err)
		db := &store.Memory{}
		run := func(ctx context.Context) (string, error) {
			return (&durable.Engine{Store: db}).Workflow("w", func(ctx context.Context, in string) (string, error) {
				res, err := a.Run(ctx, in)
				if err != nil {
					return "", err
				}
				return res.Output, nil
			}).Run(ctx, "1", "x")
		}
		if _, err := run(ctx); !errors.Is(err, context.Canceled) {
			t.Fatal(err)
		}
		got, err := run(t.Context())
		must(t, err)
		if !strings.Contains(got, "[1](https://example.com/bolt)") || !strings.Contains(got, "[2](https://example.com/badger)") || !slices.Equal(searched, []string{"bolt", "badger", "badger"}) {
			t.Errorf("%s\n%v", got, searched)
		}
	})
}

func TestTrouble(t *testing.T) {
	broken := errors.New("the provider is down")
	for name, c := range map[string]struct {
		helper func(p *llm.Prompt) (*llm.Response, error)
		limits agent.Limits
		opts   research.Options
		want   string // what the agent is told
		err    string
	}{
		"invents sources": {
			helper: func(*llm.Prompt) (*llm.Response, error) { return say("See [5](https://example.com/z)."), nil },
			want:   "has not managed",
		},
		"does not stop": {
			helper: func(p *llm.Prompt) (*llm.Response, error) {
				if p.ToolChoice.Mode == llm.ChooseNone {
					return say("That is all."), nil
				}
				return calls("web_search", `{"query":"more"}`), nil
			},
			opts: research.Options{Requests: 4},
			want: "That is all.",
		},
		"does not even stop then": {
			helper: func(p *llm.Prompt) (*llm.Response, error) { return calls("web_search", `{"query":"more"}`), nil },
			opts:   research.Options{Requests: 4},
			want:   "has not managed",
		},
		"uses up the whole run": {
			helper: func(p *llm.Prompt) (*llm.Response, error) { return calls("web_search", `{"query":"more"}`), nil },
			limits: agent.Limits{Requests: 6},
			err:    "limit of 6 requests",
		},
		"provider": {
			helper: func(*llm.Prompt) (*llm.Response, error) { return nil, broken },
			err:    broken.Error(),
		},
	} {
		t.Run(name, func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				var told string
				lead := agenttest.Func(func(_ context.Context, p *llm.Prompt) (*llm.Response, error) {
					results, _ := last(p)
					if len(results) == 0 {
						return calls("research", `{"question":"x"}`), nil
					}
					told = results[0].Text
					return say("Done."), nil
				})
				c.opts.Web = pages
				c.opts.Model = agenttest.Func(func(_ context.Context, p *llm.Prompt) (*llm.Response, error) { return c.helper(p) })
				a, err := agent.New[string](lead, research.New(c.opts), agent.Limit(c.limits))
				must(t, err)
				_, err = a.Run(t.Context(), "x")
				if c.err == "" && (err != nil || !strings.Contains(told, c.want)) || c.err != "" && (err == nil || !strings.Contains(err.Error(), c.err)) {
					t.Errorf("%v, %q", err, told)
				}
			})
		})
	}
}

// TestApproval has a tool of a helper wait for a decision.
func TestApproval(t *testing.T) {
	archive := tool.New("archive", "Orders a document.", func(context.Context, struct{}) (string, error) { return "a document", nil }, tool.NeedsApproval())
	m := agenttest.Func(func(_ context.Context, p *llm.Prompt) (*llm.Response, error) {
		results, _ := last(p)
		switch {
		case len(results) > 0:
			return say("Read " + results[0].Text), nil
		case has(p, "research"):
			return calls("research", `{"question":"x"}`), nil
		}
		return calls("archive", `{}`), nil
	})
	a, err := agent.New[string](m, research.New(research.Options{Web: pages, Helper: []agent.Option{agent.Tools(archive)}}))
	must(t, err)
	_, err = a.Run(t.Context(), "x")
	p, ok := errors.AsType[*agent.Paused](err)
	if !ok || p.Calls[0].Tool != "archive" {
		t.Fatal(err)
	}
	res, err := a.Run(t.Context(), "", agent.Resume(p.Conversation, agent.Decisions{p.Calls[0].CallID: agent.Approve()}))
	must(t, err)
	if !strings.Contains(res.Output, "Read a document") {
		t.Error(res.Output)
	}
}

func TestOptions(t *testing.T) {
	if _, err := agent.New[string](agenttest.Script(), research.New(research.Options{})); err == nil || !strings.Contains(err.Error(), "Search or Native") {
		t.Error(err)
	}
	if _, err := agent.New[string](agenttest.Script(), research.New(research.Options{Web: web.Options{Search: pages.Search, Domains: web.Domains{Allowed: []string{"http://"}}}})); err == nil {
		t.Error("a wrong domain is accepted")
	}

	// With a tool of the provider.
	o := research.Options{Web: web.Options{Native: true}, Alone: true}
	m := agenttest.Script(agenttest.Text("See [9](https://example.com/)."))
	a, err := agent.New[string](m, research.New(o))
	must(t, err)
	if _, err := a.Run(t.Context(), "x"); !errors.Is(err, llm.ErrUnsupported) {
		t.Error(err)
	}
	m.ModelInfo.Profile = agenttest.Profile()
	m.ModelInfo.Profile.NativeTools = []string{native.KindWebSearch}
	_, err = a.Run(t.Context(), "x")
	must(t, err)
	p := m.Prompts()[0]
	if has(p, "research") || len(p.NativeTools) != 1 {
		t.Errorf("%v, %v", p.Tools, p.NativeTools)
	}

	// An output with a structure is possible, too.
	b, err := agent.New[struct{ Answer string }](agenttest.Auto(), research.New(research.Options{Web: web.Options{Search: func(context.Context, web.Query) ([]web.Result, error) { return nil, nil }}, Alone: true}))
	must(t, err)
	_, err = b.Run(t.Context(), "x")
	must(t, err)
}

// TestAddresses checks what counts as the same page.
func TestAddresses(t *testing.T) {
	for cited, ok := range map[string]bool{
		"https://example.com/Go_(language)":         true,
		"https://example.com/Go_(language)#History": true,
		"https://example.com/Go_(language":          true,
		"https://example.com/Go":                    false,
		"http://example.com/Go_(language)":          false,
		"https://evil.example/Go_(language)":        false,
	} {
		o := web.Options{Search: func(context.Context, web.Query) ([]web.Result, error) {
			return []web.Result{{URL: "https://example.com/Go_(language)"}}, nil
		}}
		a, err := agent.New[string](agenttest.Script(agenttest.Call("web_search", `{"query":"go"}`), agenttest.Text("[1]("+cited+")")),
			research.New(research.Options{Web: o, Alone: true}), agent.OutputRetries(0))
		must(t, err)
		_, err = a.Run(t.Context(), "x")
		if (err == nil) != ok {
			t.Errorf("%s: %v", cited, err)
		}
	}
}

func TestSpec(t *testing.T) {
	r := spec.New()
	research.Register(r)
	t.Setenv("EXA_API_KEY", "")
	for config, want := range map[string]bool{
		`{"web":{"search":"duckduckgo"},"requests":5}`:                                       true,
		`{"web":{"search":"duckduckgo"},"alone":true,"instructions":"Be a good researcher"}`: false,
	} {
		s, err := spec.Parse([]byte(`{"use": [{"research": ` + config + `}]}`))
		must(t, err)
		opts, err := r.Options(t.Context(), s)
		must(t, err)
		m := agenttest.Script(agenttest.Text("x"))
		a, err := agent.New[string](m, opts...)
		must(t, err)
		_, err = a.Run(t.Context(), "x")
		must(t, err)
		if has(m.Prompts()[0], "research") != want {
			t.Errorf("%s: %v", config, m.Prompts()[0].Tools)
		}
	}
	s, err := spec.Parse([]byte(`{"use": [{"research": {"web":{"search":"exa"}}}]}`))
	must(t, err)
	if _, err := r.Options(t.Context(), s); err == nil {
		t.Error("the missing key is not noticed")
	}
}
