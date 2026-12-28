// Package systemone connects to decision models that are served over the System
// One API, which TypeSafe has introduced for Jev and others have taken over.
//
// Importing it makes them available to llm.Open, with the key in the usual
// environment variable:
//
//	import _ "github.com/ventrion/dachs/provider/systemone"
//
//	model, err := llm.Open("typesafe:jev-latest")
//
// Package decision tells how agents work with them. To ask questions without
// an agent, or to set the key or the address in code, use Client:
//
//	model, err := systemone.Client{Service: "typesafe"}.Model("jev-latest")
//	result, err := model.Decide(ctx, &decision.Request{
//		State:     "I was charged twice!",
//		Questions: []decision.Named{{Name: "urgent", Question: decision.YesNo{Text: "Is it urgent?"}}},
//	})
//
// The services are:
//
//	systemone             any other      SYSTEM_ONE_BASE_URL, and SYSTEM_ONE_API_KEY if it needs one
//	typesafe              Jev            TYPESAFE_API_KEY
//	ollama-decisions      run locally    nothing
//	cloudflare-decisions  Workers AI     CLOUDFLARE_API_TOKEN and CLOUDFLARE_ACCOUNT_ID
//	openrouter-decisions                 OPENROUTER_API_KEY
//
// Jev and the models of Cloudflare also take images.
package systemone

import (
	"cmp"
	"context"
	"encoding/json/jsontext"
	"fmt"
	"math"
	"net/http"
	"net/url"
	"os"
	"regexp"
	"slices"
	"strings"

	"github.com/ventrion/dachs/decision"
	"github.com/ventrion/dachs/internal/httpx"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
)

// service is what differs between the services.
type service struct {
	url     string
	urlEnv  string
	keys    []string // environment variables
	keyless bool     // works without a key
	limits  decision.Limits
	images  []string // the media types it takes
	context func(model string) int
	// sampling is set if it takes a temperature.
	sampling bool
	workers  bool // wraps everything as Workers AI does
}

var services = map[string]service{
	"systemone": {urlEnv: "SYSTEM_ONE_BASE_URL", keys: []string{"SYSTEM_ONE_API_KEY"}, keyless: true, sampling: true},
	"typesafe": {
		url: "https://api.typesafe.ai", urlEnv: "TYPESAFE_BASE_URL", keys: []string{"TYPESAFE_API_KEY"},
		limits: decision.Limits{Options: 255, Levels: 10}, images: []string{"image/png", "image/jpeg"},
		context: func(string) int { return 32_000 },
	},
	"ollama-decisions": {
		url: "http://localhost:11434", urlEnv: "OLLAMA_BASE_URL", keys: []string{"OLLAMA_API_KEY"}, keyless: true, sampling: true,
		limits: decision.Limits{Questions: 64, Options: 26, Levels: 26},
	},
	"cloudflare-decisions": {
		url: "https://api.cloudflare.com/client/v4/accounts/{CLOUDFLARE_ACCOUNT_ID}", keys: []string{"CLOUDFLARE_API_TOKEN"},
		limits: decision.Limits{Images: 4, Questions: 64, Options: 255, Levels: 10}, images: []string{"image/png", "image/jpeg", "image/webp"},
		context: func(model string) int {
			return map[string]int{"@cf/cloudflare/clef": 65_536, "@cf/cloudflare/clef-flash": 24_576}[model]
		},
		workers: true,
	},
	"openrouter-decisions": {url: "https://openrouter.ai/api/v1", keys: []string{"OPENROUTER_API_KEY"}},
}

func init() {
	for name, s := range services {
		llm.Register(name, func(model string) (llm.Model, error) {
			if _, err := httpx.Key("", s.keys...); err != nil && !s.keyless {
				return nil, err
			}
			m, err := Client{Service: name}.Model(model)
			if err != nil {
				return nil, err
			}
			return m, nil
		})
	}
}

// Client holds the settings of a connection.
type Client struct {
	// Service is one of the services listed above. The default is systemone.
	Service string
	// Key defaults to the environment variable of the service.
	Key string
	// BaseURL defaults to the environment variable of the service, or its
	// address, such as http://localhost:11434. The environment variables are
	// SYSTEM_ONE_BASE_URL, TYPESAFE_BASE_URL and OLLAMA_BASE_URL.
	BaseURL string
	HTTP    *http.Client
	Header  http.Header // added to every request
}

// Model returns the decision model with the given name. It fails if the
// service is not known or its address is incomplete. A missing key is reported
// by the first request.
//
// Set the limits of the result if a model of the service systemone has some,
// so that nothing is asked that it would refuse.
func (c Client) Model(name string) (*decision.Model, error) {
	provider := cmp.Or(c.Service, "systemone")
	s, ok := services[provider]
	if !ok {
		return nil, fmt.Errorf("%w: package systemone has no service %q", llm.ErrNotFound, c.Service)
	}
	address, err := s.address(c.BaseURL)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", provider, err)
	}
	d := &decider{service: s, name: name, client: &httpx.Client{
		Provider: provider, BaseURL: address, HTTP: c.HTTP, Header: c.Header,
		Authorize: httpx.Bearer(c.Key, s.keys...), Classify: classify,
	}}
	if _, err := httpx.Key(c.Key, s.keys...); err != nil && s.keyless {
		d.client.Authorize = nil
	}
	return &decision.Model{Decider: d, Limits: s.limits}, nil
}

const accountVariable = "CLOUDFLARE_ACCOUNT_ID"

func (s service) address(base string) (string, error) {
	if base == "" && s.urlEnv != "" {
		base = os.Getenv(s.urlEnv)
	}
	base = strings.TrimSuffix(cmp.Or(base, s.url), "/")
	if base == "" {
		return "", fmt.Errorf("no address; set BaseURL or %s", s.urlEnv)
	}
	if strings.Contains(base, "{"+accountVariable+"}") {
		account := os.Getenv(accountVariable)
		if account == "" {
			return "", fmt.Errorf("no address; set BaseURL or %s", accountVariable)
		}
		base = strings.ReplaceAll(base, "{"+accountVariable+"}", url.PathEscape(account))
	}
	return base, nil
}

// classify reads the errors of TypeSafe, which look like
// {"detail":{"error_type":"api_usage_error","message":"Unknown model: jev"}}.
func classify(e *llm.APIError) {
	var body struct {
		Detail struct {
			Type    string `json:"error_type"`
			Message string `json:"message"`
		} `json:"detail"`
	}
	if jsonx.Unmarshal(e.Body, &body) == nil && body.Detail.Message != "" {
		e.Code, e.Message = body.Detail.Type, body.Detail.Message
	}
	switch text := e.Code + " " + e.Message; {
	case strings.Contains(text, "max_tokens_exceeded"):
		e.Kind = llm.ErrContextTooLong
	case strings.Contains(text, "Unknown model"):
		e.Kind = llm.ErrNotFound
	}
}

type decider struct {
	service
	client *httpx.Client
	name   string
}

func (d *decider) Info() llm.Info {
	p := llm.Profile{InputTypes: d.images, NoSampling: !d.sampling}
	if d.context != nil {
		p.ContextWindow = d.context(d.name)
	}
	return llm.Info{Provider: d.client.Provider, Name: d.name, Profile: p}
}

// object is a JSON object whose members have an order, which is that in which
// a model reads them.
type object []member

type member struct {
	name  string
	value any
}

func (o object) MarshalJSONTo(enc *jsontext.Encoder) error {
	if err := enc.WriteToken(jsontext.BeginObject); err != nil {
		return err
	}
	for _, m := range o {
		value, err := jsonx.Marshal(m.value)
		if err != nil {
			return err
		}
		if err := enc.WriteToken(jsontext.String(m.name)); err != nil {
			return err
		}
		if err := enc.WriteValue(value); err != nil {
			return err
		}
	}
	return enc.WriteToken(jsontext.EndObject)
}

type question struct {
	Type         string `json:"type"`
	Instructions any    `json:"instructions,omitzero"`
	Criteria     any    `json:"criteria,omitzero"`
}

// text is null if it is empty.
func text(s string) any {
	if s == "" {
		return nil
	}
	return s
}

// instructions are a text, or an object if there is more to know.
func instructions(text string, context []decision.Note) any {
	switch {
	case len(context) == 0:
		return text
	case len(context) == 1 && text == "":
		return context[0].Text
	}
	var o object
	for _, n := range context {
		o = append(o, member{n.Name, n.Text})
	}
	if text != "" {
		o = append(o, member{"question", text})
	}
	return o
}

func encode(q decision.Question) question {
	switch q := q.(type) {
	case decision.Choice:
		var options object
		for _, o := range q.Options {
			options = append(options, member{o.Name, text(o.Description)})
		}
		return question{"choice", instructions(q.Text, q.Context), options}
	case decision.Score:
		return question{"score", instructions(q.Text, q.Context), q.Levels}
	}
	yesNo := q.(decision.YesNo)
	out := question{Type: "noul", Instructions: instructions(yesNo.Text, yesNo.Context)}
	var meaning object
	for _, m := range []member{{"true", yesNo.Yes}, {"false", yesNo.No}} {
		if m.value != "" {
			meaning = append(meaning, m)
		}
	}
	if meaning != nil {
		out.Criteria = meaning
	}
	return out
}

type response struct {
	Model   string            `json:"model"`
	ID      string            `json:"id"`
	Answers map[string]answer `json:"answers"`
	Usage   struct {
		Input   int     `json:"input_tokens"`
		Output  int     `json:"output_tokens"`
		Cost    float64 `json:"cost"`
		OwnKey  bool    `json:"is_byok"`
		Details struct {
			Cached int `json:"cached_tokens"`
		} `json:"input_tokens_details"`
		CostDetails struct {
			Upstream float64 `json:"upstream_inference_cost"`
		} `json:"cost_details"`
	} `json:"usage"`
}

type answer struct {
	Type          string             `json:"type"`
	Yes           *float64           `json:"noul"`
	Choice        string             `json:"choice"`
	Score         float64            `json:"score"`
	Confidence    float64            `json:"confidence"`
	Probabilities map[string]float64 `json:"probabilities"`
}

func (d *decider) Decide(ctx context.Context, r *decision.Request) (*decision.Result, error) {
	names := make([]string, len(r.Questions)) // in the request
	for i, q := range r.Questions {
		names[i] = q.Name
	}
	if d.workers && slices.ContainsFunc(names, func(name string) bool { return !workersName.MatchString(name) }) {
		for i := range names {
			names[i] = fmt.Sprintf("q%d", i)
		}
	}
	var questions object
	for i, q := range r.Questions {
		questions = append(questions, member{names[i], encode(q.Question)})
	}
	body := map[string]any{"state": r.State, "model": d.name, "questions": questions}
	if t := r.Settings.Temperature; t != nil && d.sampling {
		body["temperature"] = *t
	}
	req := httpx.Request{Path: "/v1/systemone", Body: body, Settings: r.Settings, Model: d.name}
	if strings.HasSuffix(d.client.BaseURL, "/v1") {
		req.Path = "/systemone"
	}
	var res response
	var out any = &res
	switch {
	case d.workers:
		req.Path = "/ai/run/" + (&url.URL{Path: d.name}).EscapedPath()
		body["model"] = d.name[strings.LastIndexByte(d.name, '/')+1:]
		if len(r.Images) > 0 {
			var images []string
			for _, f := range r.Images {
				images = append(images, f.DataURL())
			}
			body["images"] = images
		}
		out = &struct {
			Result *response `json:"result"`
		}{&res}
	case len(r.Images) > 0:
		if err := attach(&req, body, r.Images); err != nil {
			return nil, err
		}
	}
	header, err := d.client.JSON(ctx, req, out)
	if err != nil {
		return nil, err
	}
	result := &decision.Result{
		Answers: map[string]decision.Answer{}, Model: res.Model,
		ID: cmp.Or(res.ID, header.Get("Cf-Ai-Req-Id"), header.Get("X-Request-Id")),
		Usage: llm.Usage{
			Requests: 1, InputTokens: res.Usage.Input, OutputTokens: res.Usage.Output,
			CacheReadTokens: res.Usage.Details.Cached, Cost: res.Usage.Cost,
		},
	}
	if d.workers {
		result.Model = d.name // the response only has the end of it
	}
	if res.Usage.OwnKey { // Cost is only what OpenRouter takes
		result.Usage.Cost += res.Usage.CostDetails.Upstream
	}
	for name, a := range res.Answers {
		original := name
		if i := slices.Index(names, name); i >= 0 {
			original = r.Questions[i].Name
		}
		converted := decision.Answer{
			Yes: math.NaN(), Choice: a.Choice, Score: a.Score, Confidence: a.Confidence, Probabilities: a.Probabilities, Refused: a.Type == "refusal",
		}
		if a.Yes != nil {
			converted.Yes = *a.Yes
		}
		result.Answers[original] = converted
	}
	return result, nil
}

// workersName is what Workers AI allows as the name of a question.
var workersName = regexp.MustCompile(`^[A-Za-z0-9_.-]{1,100}$`)
