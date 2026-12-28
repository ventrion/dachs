package web_test

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"

	"github.com/ventrion/dachs/kit/web"
	"github.com/ventrion/dachs/llm"
)

type service interface {
	Search(context.Context, web.Query) ([]web.Result, error)
}

type reader interface {
	Fetch(context.Context, string) (*web.Page, error)
}

// recorded is a service that gives one answer and keeps the last request.
type recorded struct {
	web.Service
	request string
	header  http.Header
}

func answer(t *testing.T, status int, body string) *recorded {
	r := &recorded{}
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, q *http.Request) {
		data, _ := io.ReadAll(q.Body)
		r.request, r.header = q.Method+" "+q.URL.RequestURI()+" "+string(data), q.Header
		w.WriteHeader(status)
		io.WriteString(w, body)
	}))
	t.Cleanup(s.Close)
	r.Service = web.Service{Key: "secret", BaseURL: s.URL}
	return r
}

func TestServices(t *testing.T) {
	plain := web.Query{Text: "go vet", Max: 5}
	only := web.Query{Text: "go", Max: 500, Allowed: []string{"go.dev", "x.org"}, Blocked: []string{"y.org"}}
	not := web.Query{Text: "go", Max: 2, Blocked: []string{"y.org"}, Within: "week"}
	one := []web.Result{{URL: "https://go.dev/", Title: "Go", Text: "a … b", Date: "2026-01-02"}}
	for _, c := range []struct {
		name, header, body string
		service            func(web.Service) service
		requests           [3]string // the start of the request for each query
		want               []web.Result
	}{
		{
			"exa", "X-Api-Key: secret",
			`{"results":[{"title":"Go","url":"https://go.dev/","publishedDate":"2026-01-02T03:04:05.000Z","author":null,"highlights":["a","b"]}]}`,
			func(s web.Service) service { return web.Exa(s) },
			[3]string{
				`POST /search {"contents":{"highlights":true},"numResults":5,"query":"go vet","type":"auto"}`,
				`POST /search {"contents":{"highlights":true},"includeDomains":["go.dev","x.org"],"numResults":100,"query":"go","type":"auto"}`,
				`POST /search {"contents":{"highlights":true},"excludeDomains":["y.org"],"numResults":2,"query":"go","startPublishedDate":"20`,
			}, one,
		},
		{
			"firecrawl", "Authorization: Bearer secret",
			`{"success":true,"data":{"web":[{"url":"https://go.dev/","title":"Go","description":"a … b","position":1}]},"creditsUsed":2}`,
			func(s web.Service) service { return web.Firecrawl(s) },
			[3]string{
				`POST /v2/search {"limit":5,"query":"go vet"}`,
				`POST /v2/search {"includeDomains":["go.dev","x.org"],"limit":100,"query":"go"}`,
				`POST /v2/search {"excludeDomains":["y.org"],"limit":2,"query":"go","tbs":"qdr:w"}`,
			}, []web.Result{{URL: "https://go.dev/", Title: "Go", Text: "a … b"}},
		},
		{
			"you", "X-Api-Key: secret",
			`{"results":{"web":[{"url":"https://go.dev/","title":"Go","description":"d","snippets":["a","b"],"page_age":"2026-01-02T00:00:00"}],"news":[]},"metadata":{"latency":0.1}}`,
			func(s web.Service) service { return web.You(s) },
			[3]string{
				`POST /v1/search {"count":5,"query":"go vet"}`,
				`POST /v1/search {"count":100,"include_domains":["go.dev","x.org"],"query":"go"}`,
				`POST /v1/search {"count":2,"exclude_domains":["y.org"],"freshness":"week","query":"go"}`,
			}, one,
		},
		{
			"keenable", "X-Api-Key: secret",
			`{"results":[{"title":"Go","url":"https://go.dev/","description":"","snippet":"a … b","published_at":"2026-01-02T00:00:00Z"}]}`,
			func(s web.Service) service { return web.Keenable(s) },
			[3]string{
				`POST /v1/search {"max_results":5,"query":"go vet","snippet_max_length":1500}`,
				`POST /v1/search {"max_results":50,"query":"go (site:go.dev OR site:x.org)","snippet_max_length":1500}`,
				`POST /v1/search {"max_results":2,"published_after":"20`,
			}, one,
		},
		{
			"tavily", "Authorization: Bearer secret",
			`{"query":"go","results":[{"title":"Go","url":"https://go.dev/","content":"a … b","score":0.9,"raw_content":null,"published_date":"2026-01-02"}]}`,
			func(s web.Service) service { return web.Tavily(s) },
			[3]string{
				`POST /search {"max_results":5,"query":"go vet"}`,
				`POST /search {"include_domains":["go.dev","x.org"],"max_results":20,"query":"go"}`,
				`POST /search {"exclude_domains":["y.org"],"max_results":2,"query":"go","time_range":"week"}`,
			}, one,
		},
		{
			"brave", "X-Subscription-Token: secret",
			`{"web":{"results":[{"title":"Go","url":"https://go.dev/","description":"a","extra_snippets":["b"],"page_age":"2026-01-02T00:00:00"}]}}`,
			func(s web.Service) service { return web.Brave(s) },
			[3]string{
				`GET /res/v1/web/search?count=5&extra_snippets=true&q=go+vet&result_filter=web&text_decorations=false `,
				`GET /res/v1/web/search?count=20&extra_snippets=true&q=go+%28site%3Ago.dev+OR+site%3Ax.org%29&`,
				`GET /res/v1/web/search?count=2&extra_snippets=true&freshness=pw&q=go+-site%3Ay.org&`,
			}, one,
		},
		{
			"duckduckgo", "Content-Type: application/x-www-form-urlencoded",
			`<html><body><div class="result results_links web-result"><h2 class="result__title"><a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fgo.dev%2F&amp;rut=12">G<b>o</b></a></h2>
			<a class="result__url" href="//duckduckgo.com/l/?uddg=x"> go.dev </a><a class="result__snippet" href="//duckduckgo.com/l/?uddg=x">a &#8230; <b>b</b></a></div>
			<div class="result result--ad"><a class="result__a" href="https://duckduckgo.com/y.js?ad_domain=x">Buy</a></div>
			<div><a class="result__a" href="https://direct.example/">D</a></div><a class="result__a" href="http://[">E</a></body></html>`,
			func(s web.Service) service { return web.DuckDuckGo(s) },
			[3]string{`POST /html/ q=go+vet`, `POST /html/ q=go+%28site%3Ago.dev+OR+site%3Ax.org%29`, `POST /html/ df=w&q=go+-site%3Ay.org`},
			[]web.Result{{URL: "https://go.dev/", Title: "Go", Text: "a … b"}, {Title: "Buy"}, {URL: "https://direct.example/", Title: "D"}, {Title: "E"}},
		},
	} {
		r := answer(t, 200, c.body)
		s := c.service(r.Service)
		for i, q := range []web.Query{plain, only, not} {
			got, err := s.Search(t.Context(), q)
			must(t, err)
			if !reflect.DeepEqual(got, c.want) {
				t.Errorf("%s: %+v", c.name, got)
			}
			if !strings.HasPrefix(r.request, c.requests[i]) {
				t.Errorf("%s:\n got %s\nwant %s", c.name, r.request, c.requests[i])
			}
			if name, value, _ := strings.Cut(c.header, ": "); r.header.Get(name) != value {
				t.Errorf("%s: %v", c.name, r.header)
			}
		}

		for status, kind := range map[int]error{401: llm.ErrAuth, 402: llm.ErrQuota, 403: llm.ErrAuth, 429: llm.ErrRateLimited, 500: llm.ErrOverloaded} {
			_, err := c.service(answer(t, status, `{"error":"no"}`).Service).Search(t.Context(), plain)
			if !errors.Is(err, kind) {
				t.Errorf("%s: status %d is %v", c.name, status, err)
			}
		}
		if c.name != "duckduckgo" {
			if _, err := c.service(answer(t, 200, `<html>`).Service).Search(t.Context(), plain); !errors.Is(err, llm.ErrBadResponse) {
				t.Errorf("%s: %v", c.name, err)
			}
		}
		if _, err := c.service(answer(t, 200, strings.Repeat(" ", 11<<20)).Service).Search(t.Context(), plain); !errors.Is(err, llm.ErrBadResponse) || !strings.Contains(err.Error(), "too large") {
			t.Errorf("%s: %v", c.name, err)
		}
		// The key does not go to another address.
		other := answer(t, 200, c.body)
		moved := httptest.NewServer(http.RedirectHandler(other.BaseURL, http.StatusTemporaryRedirect))
		t.Cleanup(moved.Close)
		if _, err := c.service(web.Service{Key: "secret", BaseURL: moved.URL}).Search(t.Context(), plain); err == nil || other.request != "" {
			t.Errorf("%s follows redirects: %v %s", c.name, err, other.request)
		}
	}
}

func TestServicesReadPages(t *testing.T) {
	const address = "https://go.dev/a?b=c"
	for _, c := range []struct {
		name, body, request string
		service             func(web.Service) reader
	}{
		{"exa", `{"results":[{"title":"T","url":"https://go.dev/a","text":"Body"}],"statuses":[{"id":"x","status":"success"}]}`,
			`POST /contents {"text":true,"urls":["https://go.dev/a?b=c"]}`, func(s web.Service) reader { return web.Exa(s) }},
		{"firecrawl", `{"success":true,"data":{"markdown":"Body","metadata":{"title":"T","url":"https://go.dev/a","statusCode":200}}}`,
			`POST /v2/scrape {"formats":["markdown"],"url":"https://go.dev/a?b=c"}`, func(s web.Service) reader { return web.Firecrawl(s) }},
		{"you", `[{"url":"https://go.dev/a","title":"T","html":null,"markdown":"Body"}]`,
			`POST /v1/contents {"formats":["markdown"],"urls":["https://go.dev/a?b=c"]}`, func(s web.Service) reader { return web.You(s) }},
		{"keenable", `{"url":"https://go.dev/a","title":"T","content":"Body","description":"d"}`,
			`GET /v1/fetch?url=https%3A%2F%2Fgo.dev%2Fa%3Fb%3Dc `, func(s web.Service) reader { return web.Keenable(s) }},
	} {
		r := answer(t, 200, c.body)
		p, err := c.service(r.Service).Fetch(t.Context(), address)
		must(t, err)
		if *p != (web.Page{URL: "https://go.dev/a", Title: "T", Text: "Body"}) || r.request != c.request {
			t.Errorf("%s: %+v\n%s", c.name, p, r.request)
		}
		if _, err := c.service(answer(t, 401, `{"message":"no"}`).Service).Fetch(t.Context(), address); !errors.Is(err, llm.ErrAuth) {
			t.Errorf("%s: %v", c.name, err)
		}
	}
	for _, c := range []struct {
		service reader
		want    string
	}{
		{web.Exa(answer(t, 200, `{"results":[],"statuses":[{"id":"x","status":"error","error":{"tag":"CRAWL_NOT_FOUND","httpStatusCode":404}}]}`).Service), "CRAWL_NOT_FOUND"},
		{web.Exa(answer(t, 200, `{}`).Service), "not available"},
		{web.You(answer(t, 200, `[]`).Service), "could not read"},
		{web.Firecrawl(answer(t, 200, `{"success":true,"data":{"markdown":"Not found","metadata":{"title":["a","b"],"statusCode":404}}}`).Service), "HTTP status 404"},
		{web.Firecrawl(answer(t, 403, `{"success":false,"error":"We do not support this site."}`).Service), "does not read pages of this site"},
	} {
		_, err := c.service.Fetch(t.Context(), address)
		if _, ok := errors.AsType[*llm.FailureError](err); !ok || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%T: %v", c.service, err)
		}
	}
	if _, err := web.Firecrawl(answer(t, 200, `{"success":false,"error":"busy"}`).Service).Fetch(t.Context(), address); !errors.Is(err, llm.ErrBadResponse) || !strings.Contains(err.Error(), "busy") {
		t.Error(err)
	}
}

func TestServiceKeys(t *testing.T) {
	variables := []string{"EXA_API_KEY", "FIRECRAWL_API_KEY", "FIRECRAWL_API_URL", "YDC_API_KEY", "KEENABLE_API_KEY", "TAVILY_API_KEY", "BRAVE_API_KEY"}
	for _, v := range variables {
		t.Setenv(v, "")
	}
	q := web.Query{Text: "x", Max: 1}
	for _, s := range []service{web.Exa{}, web.Firecrawl{}, web.You{}, web.Tavily{}, web.Brave{}} {
		if _, err := s.Search(t.Context(), q); !errors.Is(err, llm.ErrAuth) {
			t.Errorf("%T: %v", s, err)
		}
	}
	for _, s := range []reader{web.Exa{}, web.Firecrawl{}, web.You{}} {
		if _, err := s.Fetch(t.Context(), "https://x.example"); !errors.Is(err, llm.ErrAuth) {
			t.Errorf("%T: %v", s, err)
		}
	}
	// These two can do without.
	r := answer(t, 200, `{"results":[]}`)
	_, err := web.Keenable{BaseURL: r.BaseURL}.Search(t.Context(), q)
	must(t, err)
	if !strings.HasPrefix(r.request, "POST /v1/search/public ") || r.header.Get("X-Keenable-Title") == "" || r.header.Get("X-Api-Key") != "" {
		t.Errorf("%s %v", r.request, r.header)
	}
	r = answer(t, 200, `{"success":true,"data":{}}`)
	t.Setenv("FIRECRAWL_API_URL", r.BaseURL)
	_, err = web.Firecrawl{}.Search(t.Context(), q)
	must(t, err)
	if r.request == "" || r.header.Get("Authorization") != "" {
		t.Errorf("%s %v", r.request, r.header)
	}
	r = answer(t, 200, `{"results":[]}`)
	t.Setenv("EXA_API_KEY", "from env")
	_, err = web.Exa{BaseURL: r.BaseURL}.Search(t.Context(), web.Query{Text: "x", Max: 1, Within: "year"})
	must(t, err)
	if r.header.Get("X-Api-Key") != "from env" {
		t.Errorf("%v", r.header)
	}
}

func TestDuckDuckGoAsksForAPerson(t *testing.T) {
	for _, page := range []string{`<form id="challenge-form">`, `<div class="anomaly-modal__modal">`} {
		if _, err := web.DuckDuckGo(answer(t, 202, page).Service).Search(t.Context(), web.Query{Text: "x"}); !errors.Is(err, llm.ErrRateLimited) {
			t.Error(err)
		}
	}
}

func ExampleCited() {
	sources := []web.Source{{ID: 1, URL: "https://a.example"}, {ID: 2, URL: "https://b.example"}}
	for _, s := range web.Cited("Water is wet [2](https://b.example).", sources) {
		fmt.Println(s.URL)
	}
	// Output: https://b.example
}
