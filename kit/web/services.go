package web

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"html"
	"io"
	"net/http"
	"net/url"
	"os"
	"regexp"
	"slices"
	"strings"
	"time"

	"github.com/ventrion/dachs/internal/httpx"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
)

const maxResponse = 10 << 20

// Service holds the settings of a connection to one of the services in this
// package. The zero value takes the key from the environment.
type Service struct {
	Key     string
	BaseURL string // without a trailing slash
	HTTP    *http.Client
}

// send makes a request and decodes the response into out.
func (s Service) send(ctx context.Context, name, base string, req httpx.Request, out any) error {
	data, err := s.get(ctx, name, base, req)
	if err != nil {
		return err
	}
	if err := jsonx.Unmarshal(data, out); err != nil {
		return &llm.APIError{Provider: name, Kind: llm.ErrBadResponse, Message: err.Error()}
	}
	return nil
}

func (s Service) get(ctx context.Context, name, base string, req httpx.Request) ([]byte, error) {
	client := *cmp.Or(s.HTTP, http.DefaultClient)
	client.CheckRedirect = func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse } // the key is not for others
	req.Settings.Timeout = time.Minute
	c := httpx.Client{Provider: name, BaseURL: cmp.Or(s.BaseURL, base), HTTP: &client}
	resp, err := c.Do(ctx, req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(io.LimitReader(resp.Body, maxResponse+1))
	if err != nil {
		return nil, fmt.Errorf("%s: reading the response: %w", name, err)
	}
	if len(data) > maxResponse {
		return nil, &llm.APIError{Provider: name, Kind: llm.ErrBadResponse, Message: "the response is too large"}
	}
	return data, nil
}

// domains are the fields for the domains of a query. No service takes both.
func (q Query) domains(allowed, blocked string) map[string]any {
	switch {
	case len(q.Allowed) > 0:
		return map[string]any{allowed: q.Allowed}
	case len(q.Blocked) > 0:
		return map[string]any{blocked: q.Blocked}
	}
	return map[string]any{}
}

// operators returns the text of a query with its domains, for services that
// have no fields for them.
func (q Query) operators() string {
	var b strings.Builder
	b.WriteString(q.Text)
	for i, d := range q.Allowed {
		b.WriteString([]string{" OR ", " ("}[btoi(i == 0)] + "site:" + d)
	}
	if len(q.Allowed) > 0 {
		b.WriteString(")")
		return b.String()
	}
	for _, d := range q.Blocked[:min(len(q.Blocked), 10)] { // the others are dropped from the results
		b.WriteString(" -site:" + d)
	}
	return b.String()
}

// Exa searches with exa.ai. The key defaults to EXA_API_KEY.
type Exa Service

const exaURL = "https://api.exa.ai"

func (e Exa) header() (http.Header, error) {
	key, err := httpx.Key(e.Key, "EXA_API_KEY")
	return http.Header{"X-Api-Key": {key}}, err
}

type exaResult struct {
	URL        string   `json:"url"`
	Title      string   `json:"title"`
	Date       string   `json:"publishedDate"`
	Text       string   `json:"text"`
	Highlights []string `json:"highlights"`
}

// Search is for [Options.Search].
func (e Exa) Search(ctx context.Context, q Query) ([]Result, error) {
	h, err := e.header()
	if err != nil {
		return nil, err
	}
	body := q.domains("includeDomains", "excludeDomains")
	body["query"], body["type"], body["numResults"] = q.Text, "auto", min(q.Max, 100)
	body["contents"] = map[string]any{"highlights": true}
	if q.Within != "" {
		body["startPublishedDate"] = recent(q.Within).UTC().Format(time.RFC3339)
	}
	var out struct {
		Results []exaResult `json:"results"`
	}
	if err := Service(e).send(ctx, "exa", exaURL, httpx.Request{Path: "/search", Header: h, Body: body}, &out); err != nil {
		return nil, err
	}
	var list []Result
	for _, r := range out.Results {
		list = append(list, Result{URL: r.URL, Title: r.Title, Date: day(r.Date), Text: cmp.Or(strings.Join(r.Highlights, " … "), r.Text)})
	}
	return list, nil
}

// Fetch is for [Options.Fetch].
func (e Exa) Fetch(ctx context.Context, address string) (*Page, error) {
	h, err := e.header()
	if err != nil {
		return nil, err
	}
	var out struct {
		Results  []exaResult `json:"results"`
		Statuses []struct {
			Error struct {
				Tag    string `json:"tag"`
				Status int    `json:"httpStatusCode"`
			} `json:"error"`
		} `json:"statuses"`
	}
	req := httpx.Request{Path: "/contents", Header: h, Body: map[string]any{"urls": []string{address}, "text": true}}
	if err := Service(e).send(ctx, "exa", exaURL, req, &out); err != nil {
		return nil, err
	}
	if len(out.Results) == 0 {
		reason := "it is not available"
		if len(out.Statuses) > 0 && out.Statuses[0].Error.Tag != "" {
			reason = out.Statuses[0].Error.Tag
		}
		return nil, llm.Failf("Exa could not read the page: %s.", reason)
	}
	r := out.Results[0]
	return &Page{URL: r.URL, Title: r.Title, Text: r.Text}, nil
}

// Firecrawl searches with firecrawl.dev. The key defaults to FIRECRAWL_API_KEY,
// and the address to FIRECRAWL_API_URL for those who host it themselves; then
// it can do without a key.
type Firecrawl Service

var unsupported = regexp.MustCompile(`(?i)unsupported_site|not support this site`)

func (f Firecrawl) send(ctx context.Context, path string, body, out any) error {
	f.BaseURL = cmp.Or(f.BaseURL, os.Getenv("FIRECRAWL_API_URL"))
	h := http.Header{}
	key, err := httpx.Key(f.Key, "FIRECRAWL_API_KEY")
	if err == nil {
		h.Set("Authorization", "Bearer "+key)
	} else if f.BaseURL == "" {
		return err
	}
	var answer struct {
		Success bool   `json:"success"`
		Error   string `json:"error"`
		Data    any    `json:"data"`
	}
	answer.Data = out
	err = Service(f).send(ctx, "firecrawl", "https://api.firecrawl.dev", httpx.Request{Path: path, Header: h, Body: body}, &answer)
	if api, ok := errors.AsType[*llm.APIError](err); ok && api.Status == http.StatusForbidden && unsupported.MatchString(api.Code+" "+api.Message) {
		return llm.Failf("Firecrawl does not read pages of this site.") // and it is not about the key
	}
	if err == nil && !answer.Success {
		return &llm.APIError{Provider: "firecrawl", Kind: llm.ErrBadResponse, Message: cmp.Or(answer.Error, "no success")}
	}
	return err
}

// Search is for [Options.Search].
func (f Firecrawl) Search(ctx context.Context, q Query) ([]Result, error) {
	body := q.domains("includeDomains", "excludeDomains")
	body["query"], body["limit"] = q.Text, min(q.Max, 100)
	if q.Within != "" {
		body["tbs"] = "qdr:" + q.Within[:1]
	}
	var out struct {
		Web []struct {
			URL         string `json:"url"`
			Title       string `json:"title"`
			Description string `json:"description"`
		} `json:"web"`
	}
	if err := f.send(ctx, "/v2/search", body, &out); err != nil {
		return nil, err
	}
	var list []Result
	for _, r := range out.Web {
		list = append(list, Result{URL: r.URL, Title: r.Title, Text: r.Description})
	}
	return list, nil
}

// Fetch is for [Options.Fetch].
func (f Firecrawl) Fetch(ctx context.Context, address string) (*Page, error) {
	var out struct {
		Markdown string `json:"markdown"`
		Metadata struct {
			Title  any    `json:"title"` // a list if the page has several
			URL    string `json:"url"`
			Status int    `json:"statusCode"`
		} `json:"metadata"`
	}
	if err := f.send(ctx, "/v2/scrape", map[string]any{"url": address, "formats": []string{"markdown"}}, &out); err != nil {
		return nil, err
	}
	if out.Metadata.Status >= 400 {
		return nil, llm.Failf("The site answers with HTTP status %d.", out.Metadata.Status)
	}
	title, _ := out.Metadata.Title.(string)
	return &Page{URL: out.Metadata.URL, Title: title, Text: out.Markdown}, nil
}

// You searches with you.com. The key defaults to YDC_API_KEY.
type You Service

func (y You) send(ctx context.Context, path string, body, out any) error {
	key, err := httpx.Key(y.Key, "YDC_API_KEY")
	if err != nil {
		return err
	}
	return Service(y).send(ctx, "you", "https://ydc-index.io", httpx.Request{Path: path, Header: http.Header{"X-Api-Key": {key}}, Body: body}, out)
}

// Search is for [Options.Search].
func (y You) Search(ctx context.Context, q Query) ([]Result, error) {
	body := q.domains("include_domains", "exclude_domains")
	body["query"], body["count"] = q.Text, min(q.Max, 100)
	if q.Within != "" {
		body["freshness"] = q.Within
	}
	var out struct {
		Results struct {
			Web []struct {
				URL         string   `json:"url"`
				Title       string   `json:"title"`
				Description string   `json:"description"`
				Snippets    []string `json:"snippets"`
				Date        string   `json:"page_age"`
			} `json:"web"`
		} `json:"results"`
	}
	if err := y.send(ctx, "/v1/search", body, &out); err != nil {
		return nil, err
	}
	var list []Result
	for _, r := range out.Results.Web {
		list = append(list, Result{URL: r.URL, Title: r.Title, Date: day(r.Date), Text: cmp.Or(strings.Join(r.Snippets, " … "), r.Description)})
	}
	return list, nil
}

// Fetch is for [Options.Fetch].
func (y You) Fetch(ctx context.Context, address string) (*Page, error) {
	var out []struct {
		URL      string `json:"url"`
		Title    string `json:"title"`
		Markdown string `json:"markdown"`
	}
	if err := y.send(ctx, "/v1/contents", map[string]any{"urls": []string{address}, "formats": []string{"markdown"}}, &out); err != nil {
		return nil, err
	}
	if len(out) == 0 {
		return nil, llm.Failf("You.com could not read the page.")
	}
	return &Page{URL: out[0].URL, Title: out[0].Title, Text: out[0].Markdown}, nil
}

// Keenable searches with keenable.ai. The key defaults to KEENABLE_API_KEY.
// Without one it uses what the service offers to everybody, within limits.
type Keenable Service

func (k Keenable) send(ctx context.Context, req httpx.Request, out any) error {
	if key, err := httpx.Key(k.Key, "KEENABLE_API_KEY"); err == nil {
		req.Header = http.Header{"X-Api-Key": {key}}
	} else {
		req.Path += "/public"
		req.Header = http.Header{"X-Keenable-Title": {httpx.UserAgent}}
	}
	return Service(k).send(ctx, "keenable", "https://api.keenable.ai", req, out)
}

// Search is for [Options.Search].
func (k Keenable) Search(ctx context.Context, q Query) ([]Result, error) {
	body := map[string]any{"query": q.operators(), "max_results": min(q.Max, 50), "snippet_max_length": maxExcerpt}
	if q.Within != "" {
		body["published_after"] = recent(q.Within).UTC().Format(time.DateOnly)
	}
	var out struct {
		Results []struct {
			URL         string `json:"url"`
			Title       string `json:"title"`
			Description string `json:"description"`
			Snippet     string `json:"snippet"`
			Date        string `json:"published_at"`
		} `json:"results"`
	}
	if err := k.send(ctx, httpx.Request{Path: "/v1/search", Body: body}, &out); err != nil {
		return nil, err
	}
	var list []Result
	for _, r := range out.Results {
		list = append(list, Result{URL: r.URL, Title: r.Title, Date: day(r.Date), Text: cmp.Or(r.Snippet, r.Description)})
	}
	return list, nil
}

// Fetch is for [Options.Fetch].
func (k Keenable) Fetch(ctx context.Context, address string) (*Page, error) {
	var out struct {
		URL     string `json:"url"`
		Title   string `json:"title"`
		Content string `json:"content"`
	}
	if err := k.send(ctx, httpx.Request{Method: http.MethodGet, Path: "/v1/fetch", Query: url.Values{"url": {address}}}, &out); err != nil {
		return nil, err
	}
	return &Page{URL: out.URL, Title: out.Title, Text: out.Content}, nil
}

// Tavily searches with tavily.com. The key defaults to TAVILY_API_KEY.
type Tavily Service

// Search is for [Options.Search].
func (t Tavily) Search(ctx context.Context, q Query) ([]Result, error) {
	key, err := httpx.Key(t.Key, "TAVILY_API_KEY")
	if err != nil {
		return nil, err
	}
	body := q.domains("include_domains", "exclude_domains")
	body["query"], body["max_results"] = q.Text, min(q.Max, 20)
	if q.Within != "" {
		body["time_range"] = q.Within
	}
	var out struct {
		Results []struct {
			URL     string `json:"url"`
			Title   string `json:"title"`
			Content string `json:"content"`
			Date    string `json:"published_date"`
		} `json:"results"`
	}
	req := httpx.Request{Path: "/search", Header: http.Header{"Authorization": {"Bearer " + key}}, Body: body}
	if err := Service(t).send(ctx, "tavily", "https://api.tavily.com", req, &out); err != nil {
		return nil, err
	}
	var list []Result
	for _, r := range out.Results {
		list = append(list, Result{URL: r.URL, Title: r.Title, Date: day(r.Date), Text: r.Content})
	}
	return list, nil
}

// Brave searches with the API of Brave Search. The key defaults to
// BRAVE_API_KEY.
type Brave Service

// Search is for [Options.Search].
func (b Brave) Search(ctx context.Context, q Query) ([]Result, error) {
	key, err := httpx.Key(b.Key, "BRAVE_API_KEY")
	if err != nil {
		return nil, err
	}
	query := url.Values{
		"q": {q.operators()}, "count": {fmt.Sprint(min(q.Max, 20))},
		"result_filter": {"web"}, "text_decorations": {"false"}, "extra_snippets": {"true"},
	}
	if q.Within != "" {
		query.Set("freshness", "p"+q.Within[:1])
	}
	var out struct {
		Web struct {
			Results []struct {
				URL         string   `json:"url"`
				Title       string   `json:"title"`
				Description string   `json:"description"`
				Snippets    []string `json:"extra_snippets"`
				Date        string   `json:"page_age"`
			} `json:"results"`
		} `json:"web"`
	}
	req := httpx.Request{Method: http.MethodGet, Path: "/res/v1/web/search", Query: query, Header: http.Header{"X-Subscription-Token": {key}, "Accept": {"application/json"}}}
	if err := Service(b).send(ctx, "brave", "https://api.search.brave.com", req, &out); err != nil {
		return nil, err
	}
	var list []Result
	for _, r := range out.Web.Results {
		list = append(list, Result{URL: r.URL, Title: r.Title, Date: day(r.Date), Text: strings.Join(append([]string{r.Description}, r.Snippets...), " … ")})
	}
	return list, nil
}

// DuckDuckGo searches with duckduckgo.com and needs no key. The site has no
// interface for programs; this reads the page it makes for browsers without
// JavaScript. It is meant for a search now and then: the site refuses clients
// that ask often, and the page can change at any time.
type DuckDuckGo Service

// Search is for [Options.Search].
func (d DuckDuckGo) Search(ctx context.Context, q Query) ([]Result, error) {
	form := url.Values{"q": {q.operators()}}
	if q.Within != "" {
		form.Set("df", q.Within[:1])
	}
	req := httpx.Request{Path: "/html/", Body: []byte(form.Encode()), Type: "application/x-www-form-urlencoded"}
	page, err := Service(d).get(ctx, "duckduckgo", "https://html.duckduckgo.com", req)
	if err != nil {
		return nil, err
	}
	var list []Result
	var field *string // that the text belongs to
	s := scanner{rest: string(page)}
	for t, ok := s.next(); ok; t, ok = s.next() {
		classes := strings.Fields(t.attr("class"))
		switch {
		case t.name == "" && t.raw == "" && field != nil:
			*field += html.UnescapeString(t.text)
		case t.name == "a" && t.end:
			field = nil
		case t.name == "a" && slices.Contains(classes, "result__a"):
			list = append(list, Result{URL: target(t.attr("href"))})
			field = &list[len(list)-1].Title
		case slices.Contains(classes, "result__snippet") && len(list) > 0:
			field = &list[len(list)-1].Text
		case slices.Contains(classes, "anomaly-modal__modal"), t.attr("id") == "challenge-form":
			return nil, &llm.APIError{Provider: "duckduckgo", Kind: llm.ErrRateLimited, Message: "the site wants to know whether a person is asking"}
		}
	}
	return list, nil
}

// target returns the page that a link of DuckDuckGo leads to.
func target(href string) string {
	u, err := url.Parse(href)
	if err != nil {
		return ""
	}
	if to := u.Query().Get("uddg"); to != "" && strings.HasPrefix(u.Path, "/l/") {
		return to
	}
	if host(u.Hostname()) == "duckduckgo.com" {
		return "" // an advertisement
	}
	return href
}

// day shortens a time to its date.
func day(s string) string {
	if t, err := time.Parse(time.DateOnly, s[:min(len(s), len(time.DateOnly))]); err == nil {
		return t.Format(time.DateOnly)
	}
	return s
}
