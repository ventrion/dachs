package mcp

import (
	"context"
	"errors"
	"net"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	sdk "github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/llm"
)

func TestReadAndList(t *testing.T) {
	srv := newServer(nil)
	srv.AddResource(&sdk.Resource{URI: "file:///both", Name: "both"}, func(context.Context, *sdk.ReadResourceRequest) (*sdk.ReadResourceResult, error) {
		return &sdk.ReadResourceResult{Contents: []*sdk.ResourceContents{{URI: "file:///both", Text: "words"}, {URI: "file:///p.png", MIMEType: "image/png", Blob: png}}}, nil
	})
	srv.AddResourceTemplate(&sdk.ResourceTemplate{URITemplate: "user://{id}", Name: "user"}, func(_ context.Context, r *sdk.ReadResourceRequest) (*sdk.ReadResourceResult, error) {
		return &sdk.ReadResourceResult{Contents: []*sdk.ResourceContents{{URI: r.Params.URI, Text: r.Params.URI}}}, nil
	})
	s, _ := connected(t, srv, "")
	got, err := s.Read(t.Context(), "file:///both")
	want := []llm.Content{llm.Text("words"), &llm.File{Data: png, MediaType: "image/png", Name: "p.png"}}
	if err != nil || !reflect.DeepEqual(got, want) {
		t.Errorf("%+v, %v", got, err)
	}
	if got, err := s.Read(t.Context(), "user://7"); err != nil || got[0] != llm.Text("user://7") {
		t.Errorf("%+v, %v", got, err)
	}
	if _, err := s.Read(t.Context(), "nope://"); err == nil || !strings.Contains(err.Error(), "reading nope://") {
		t.Errorf("err = %v", err)
	}
	session, err := s.Session(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	n := 0
	for _, err := range session.Resources(t.Context(), nil) {
		if err != nil {
			t.Fatal(err)
		}
		n++
	}
	for _, err := range session.ResourceTemplates(t.Context(), nil) {
		if err != nil {
			t.Fatal(err)
		}
		n++
	}
	if n != 2 {
		t.Errorf("%d resources and templates", n)
	}
}

func TestWatch(t *testing.T) {
	both(t, func(t *testing.T, version string) {
		noLeaks(t)
		ignore := func(context.Context, *sdk.SubscribeRequest) error { return nil }
		var gone atomic.Bool
		srv := newServer(&sdk.ServerOptions{SubscribeHandler: ignore, UnsubscribeHandler: func(context.Context, *sdk.UnsubscribeRequest) error {
			gone.Store(true)
			return nil
		}})
		var content atomic.Value
		content.Store("one")
		srv.AddResource(&sdk.Resource{URI: "x://a", Name: "a"}, func(context.Context, *sdk.ReadResourceRequest) (*sdk.ReadResourceResult, error) {
			return &sdk.ReadResourceResult{Contents: []*sdk.ResourceContents{{URI: "x://a", Text: content.Load().(string)}}}, nil
		})
		var cut func()
		s := &Server{ProtocolVersion: version, Transport: func(context.Context) (sdk.Transport, error) {
			here, there := net.Pipe()
			cut = func() { here.Close() }
			_, err := srv.Connect(context.Background(), &sdk.IOTransport{Reader: there, Writer: there}, nil)
			return &sdk.IOTransport{Reader: here, Writer: here}, err
		}}
		defer s.Close()
		ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
		defer cancel()
		var got []string
		for c, err := range s.Watch(ctx, "x://a") {
			if err != nil {
				t.Fatal(err)
			}
			got = append(got, string(c[0].(llm.Text)))
			switch len(got) {
			case 1:
				content.Store("two")
				if err := srv.ResourceUpdated(ctx, &sdk.ResourceUpdatedNotificationParams{URI: "x://a"}); err != nil {
					t.Fatal(err)
				}
			case 2: // what changes while there is no connection is seen as well
				content.Store("three")
				cut()
			}
			if len(got) == 3 {
				break
			}
		}
		if !reflect.DeepEqual(got, []string{"one", "two", "three"}) {
			t.Errorf("got %q", got)
		}
		if version == legacy && !gone.Load() {
			t.Error("the subscription was not ended")
		}

		stopped, stop := context.WithCancel(t.Context())
		defer stop()
		for _, err := range s.Watch(stopped, "x://a") {
			stop()
			if err != nil {
				if !errors.Is(err, context.Canceled) {
					t.Errorf("err = %v", err)
				}
				return
			}
		}
		t.Error("the sequence has ended without an error")
	})
}

// Over HTTP newer servers have no connection that breaks, only a stream that ends.
func TestWatchSurvivesRestart(t *testing.T) {
	both(t, func(t *testing.T, version string) {
		noLeaks(t)
		ignore := &sdk.ServerOptions{
			SubscribeHandler:   func(context.Context, *sdk.SubscribeRequest) error { return nil },
			UnsubscribeHandler: func(context.Context, *sdk.UnsubscribeRequest) error { return nil },
		}
		var current atomic.Pointer[http.Handler]
		start := func(content string) {
			srv := newServer(ignore)
			srv.AddResource(&sdk.Resource{URI: "x://a", Name: "a"}, func(context.Context, *sdk.ReadResourceRequest) (*sdk.ReadResourceResult, error) {
				return &sdk.ReadResourceResult{Contents: []*sdk.ResourceContents{{URI: "x://a", Text: content}}}, nil
			})
			var h http.Handler = sdk.NewStreamableHTTPHandler(func(*http.Request) *sdk.Server { return srv }, nil)
			current.Store(&h)
			abandon(t, srv)
		}
		start("old")
		web := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { (*current.Load()).ServeHTTP(w, r) }))
		defer web.Close()
		s := &Server{URL: web.URL, ProtocolVersion: version}
		defer s.Close()
		ctx, cancel := context.WithTimeout(t.Context(), 20*time.Second)
		defer cancel()
		for c, err := range s.Watch(ctx, "x://a") {
			if err != nil {
				t.Fatal(err)
			}
			if c[0] == llm.Text("new") {
				break
			}
			start("new")
			web.CloseClientConnections()
		}
		cancel()
		s.Close()
	})
}

func TestWatchWithoutSupport(t *testing.T) {
	both(t, func(t *testing.T, version string) {
		srv := newServer(nil)
		srv.AddResource(&sdk.Resource{URI: "x://a", Name: "a"}, func(context.Context, *sdk.ReadResourceRequest) (*sdk.ReadResourceResult, error) { return nil, nil })
		s, _ := connected(t, srv, version)
		n := 0
		for _, err := range s.Watch(t.Context(), "x://a") {
			if n++; err == nil {
				t.Error("no error")
			}
		}
		if n != 1 {
			t.Errorf("%d values", n)
		}
	})
}

func TestPrompt(t *testing.T) {
	srv := newServer(nil)
	srv.AddPrompt(&sdk.Prompt{Name: "review", Arguments: []*sdk.PromptArgument{{Name: "lang"}}}, func(_ context.Context, r *sdk.GetPromptRequest) (*sdk.GetPromptResult, error) {
		return &sdk.GetPromptResult{Messages: []*sdk.PromptMessage{
			{Role: "user", Content: &sdk.TextContent{Text: "Review " + r.Params.Arguments["lang"]}},
			{Role: "assistant", Content: &sdk.TextContent{Text: "Show me."}},
			{Role: "assistant", Content: &sdk.ImageContent{Data: png, MIMEType: "image/png"}},
			{Role: "user", Content: &sdk.EmbeddedResource{Resource: &sdk.ResourceContents{URI: "a://b", Text: "code"}}},
		}}, nil
	})
	srv.AddPrompt(&sdk.Prompt{Name: "odd"}, func(context.Context, *sdk.GetPromptRequest) (*sdk.GetPromptResult, error) {
		return &sdk.GetPromptResult{Messages: []*sdk.PromptMessage{{Role: "system", Content: &sdk.TextContent{Text: "x"}}}}, nil
	})
	s, _ := connected(t, srv, "")
	h, err := s.Prompt(t.Context(), "review", map[string]string{"lang": "Go"})
	if err != nil {
		t.Fatal(err)
	}
	want := llm.History{
		llm.User(llm.Text("Review Go")), &llm.Response{Parts: []llm.ResponsePart{&llm.TextPart{Text: "Show me."}}},
		&llm.Response{Parts: []llm.ResponsePart{&llm.FilePart{File: &llm.File{Data: png, MediaType: "image/png"}}}}, llm.User(llm.Text("code")),
	}
	if !reflect.DeepEqual(h, want) {
		t.Errorf("history = %+v", h)
	}
	m := agenttest.Script(agenttest.Text("fine"))
	if _, err := newAgent(t, m).Run(t.Context(), "", agent.History(h)); err != nil {
		t.Error(err)
	}
	if _, err := s.Prompt(t.Context(), "odd", nil); err == nil || !strings.Contains(err.Error(), `"system"`) {
		t.Errorf("err = %v", err)
	}
	if _, err := s.Prompt(t.Context(), "none", nil); err == nil {
		t.Error("no error for a prompt that does not exist")
	}
}
