package decision

import (
	"context"
	"errors"
	"io"
	"net/http"
	"reflect"
	"strings"
	"testing"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/jsonschema"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
)

func object(props ...jsonschema.Property) *jsonschema.Schema { return jsonschema.Object(props...) }

// support is a prompt with an output and two tools. One of them cannot be
// filled in.
func support() *llm.Prompt {
	return &llm.Prompt{
		Instructions: []llm.Instruction{{Text: "You answer support mail."}},
		Messages:     llm.History{llm.UserText("I was charged twice!")},
		NeedsTool:    true,
		Tools: []llm.ToolSpec{
			{Name: "refund", Description: "Pay money back.", Parameters: object(jsonschema.Prop("full", YesNo{Text: "All of it?"}.Schema()))},
			{Name: "reply", Description: "Write to the customer.", Parameters: object(jsonschema.Prop("text", jsonschema.String("")))},
			{Name: outputName, Description: stockPurpose, Parameters: object(jsonschema.Prop("urgent", YesNo{Text: "Urgent?"}.Schema())), Output: true},
		},
	}
}

func args(t *testing.T, r *llm.Response) (string, string) {
	t.Helper()
	call, ok := r.Parts[0].(*llm.ToolCallPart)
	if !ok || len(r.Parts) != 1 || call.CallID == "" || r.FinishReason != llm.FinishToolCalls {
		t.Fatalf("got %s", jsonx.MustMarshal(r))
	}
	return call.Tool, call.Args
}

func TestRoute(t *testing.T) {
	d := &script{answers: map[string]Answer{"route": chosen("refund", 0.5), "refund.full": yes(0.75)}}
	r, err := (&Model{Decider: d}).Generate(t.Context(), support())
	if err != nil {
		t.Fatal(err)
	}
	if name, args := args(t, r); name != "refund" || args != `{"full":true}` {
		t.Errorf("got %s %s", name, args)
	}
	if r.Provider != "test" || r.Model != "scripted-1" || r.ID != "r1" || r.Usage.Requests != 1 {
		t.Errorf("got %+v", r)
	}
	want := &llm.Certainty{
		Tools:  map[string]float64{"refund": 0.5, "reply": 0.25, outputName: 0.25},
		Fields: map[string]map[string]float64{"full": {"true": 0.75, "false": 0.25}},
	}
	if !reflect.DeepEqual(r.Certainty, want) {
		t.Errorf("got %+v", r.Certainty)
	}

	const background = `{"Name":"background","Text":"You answer support mail."}`
	asked := map[string]string{
		"output.urgent": `YesNo{"Text":"Urgent?","Yes":"","No":"","Context":[` + background + `,{"Name":"premise","Text":"If the user's request calls for output."},{"Name":"field","Text":"urgent"}]}`,
		"refund.full":   `YesNo{"Text":"All of it?","Yes":"","No":"","Context":[` + background + `,{"Name":"premise","Text":"If the user's request calls for refund: Pay money back."},{"Name":"field","Text":"full"}]}`,
		"route": `Choice{"Text":"Which of these does this call for?","Options":[{"Name":"output","Description":"You answer support mail."},` +
			`{"Name":"refund","Description":"Pay money back."},{"Name":"reply","Description":"Write to the customer."}],"Context":[` + background + `]}`,
	}
	if got := questions(d.requests[0]); !reflect.DeepEqual(got, asked) {
		t.Errorf("got  %v\nwant %v", got, asked)
	}
}

func TestHandOff(t *testing.T) {
	for name, test := range map[string]struct {
		answers map[string]Answer
		options Options
		want    HandOff
		text    string
	}{
		"cannot be filled in": {
			map[string]Answer{"route": chosen("reply", 0.75)}, Options{},
			HandOff{Tool: "reply", Probability: 0.75}, "it chose reply, but cannot fill it in: text: a decision model cannot make up",
		},
		"unsure choice": {
			map[string]Answer{"route": chosen("refund", 0.75)}, Options{Route: 0.8},
			HandOff{Tool: "refund", Probability: 0.75, Threshold: 0.8}, "it chose refund with a probability of 0.75, less than 0.80",
		},
		"unsure answer": {
			map[string]Answer{"route": chosen("refund", 0.75), "refund.full": yes(0.25)}, Options{Answer: 0.8},
			HandOff{Tool: "refund", Field: "full", Probability: 0.75, Threshold: 0.8}, "the answer for full of refund has a probability of 0.75, less than 0.80",
		},
	} {
		t.Run(name, func(t *testing.T) {
			p := support()
			p.Settings.Extra = []llm.ProviderOptions{&test.options}
			small := &Model{Decider: &script{answers: test.answers}}
			_, err := small.Generate(t.Context(), p)
			h, ok := errors.AsType[*HandOff](err)
			if !ok || !strings.Contains(err.Error(), "test:scripted left the step to another model: "+test.text) {
				t.Fatalf("got %v", err)
			}
			if h.Tool != test.want.Tool || h.Field != test.want.Field || h.Probability != test.want.Probability || h.Threshold != test.want.Threshold || len(h.Certainty.Tools) != 3 {
				t.Errorf("got %+v", h)
			}
			if llm.IsTransient(err) {
				t.Error("it would be tried again")
			}

			large := agenttest.Script(agenttest.Call(outputName, `{"urgent":true}`))
			r, err := llm.NewFallback(small, large).Generate(t.Context(), p)
			if err != nil {
				t.Fatal(err)
			}
			if name, _ := args(t, r); name != outputName {
				t.Errorf("got a call of %s", name)
			}
		})
	}
}

func TestOptions(t *testing.T) {
	m := &Model{Decider: &script{answers: map[string]Answer{"a": yes(0.7), "b": chosen("x", 0.7)}}, Options: Options{Yes: 0.8}}
	p := output(`{"type":"object","properties":{"a":{"type":"boolean"},"b":{"enum":["x","y"]}},"required":["a","b"]}`)
	generate := func(o Options) (string, error) {
		p.Settings.Extra = []llm.ProviderOptions{&o}
		r, err := m.Generate(t.Context(), p)
		if err != nil {
			return "", err
		}
		_, args := args(t, r)
		return args, nil
	}
	if got, err := generate(Options{}); err != nil || got != `{"a":false,"b":"x"}` {
		t.Errorf("with the options of the model: %s, %v", got, err)
	}
	if got, err := generate(Options{Yes: 0.7}); err != nil || got != `{"a":true,"b":"x"}` {
		t.Errorf("with those of the request: %s, %v", got, err)
	}
	// It is not likely that the answer is no; it is just not likely enough that it is yes.
	if _, err := generate(Options{Answer: 0.5}); err == nil || !strings.Contains(err.Error(), "the answer for a of final_result has a probability of 0.30") {
		t.Errorf("got %v", err)
	}
	if _, err := generate(Options{Yes: 0.6, Answer: 0.75}); err == nil {
		t.Error("an unsure choice was accepted")
	}
	if _, err := generate(Options{Yes: 60}); err == nil || !strings.Contains(err.Error(), "60 is not a probability") {
		t.Errorf("got %v", err)
	}
}

// long makes a question so long that asking it needlessly costs more than a
// second request.
func long() string { return strings.Repeat("Read the message with great care. ", 60) }

func TestTwoRequests(t *testing.T) {
	d := &script{answers: map[string]Answer{"route": chosen("b", 0.9), "full": yes(1), "a.full": yes(1)}}
	p := support()
	p.Tools = []llm.ToolSpec{
		{Name: "a", Description: "A", Parameters: object(jsonschema.Prop("full", YesNo{Text: long()}.Schema()))},
		{Name: "b", Description: "B", Parameters: object(jsonschema.Prop("full", YesNo{Text: long()}.Schema()))},
	}
	r, err := (&Model{Decider: d}).Generate(t.Context(), p)
	if err != nil {
		t.Fatal(err)
	}
	if name, args := args(t, r); name != "b" || args != `{"full":true}` || r.Usage.Requests != 2 || r.Usage.InputTokens != 20 || len(r.Certainty.Tools) != 2 {
		t.Errorf("got %s", jsonx.MustMarshal(r))
	}
	if len(d.requests) != 2 || len(d.requests[0].Questions) != 1 || len(d.requests[1].Questions) != 1 {
		t.Fatalf("got %d requests", len(d.requests))
	}

	// An output is what is needed most of the time.
	p.Tools[0].Output, d.requests = true, nil
	d.answers["route"] = chosen("a", 0.9)
	if r, err = (&Model{Decider: d}).Generate(t.Context(), p); err != nil || r.Usage.Requests != 1 {
		t.Errorf("got %v, %v", r, err)
	}

	// The questions for all of them are too many for one request.
	p, d.requests = support(), nil
	d.answers["route"] = chosen("refund", 0.9)
	if r, err = (&Model{Decider: d, Limits: Limits{Questions: 2}}).Generate(t.Context(), p); err != nil || r.Usage.Requests != 2 {
		t.Errorf("got %v, %v", r, err)
	}
	d.requests = nil
	if r, err = (&Model{Decider: d, Limits: Limits{Questions: 1}}).Generate(t.Context(), p); err != nil || r.Usage.Requests != 2 || len(d.requests[0].Questions) != 1 {
		t.Errorf("got %v, %v", r, err)
	}

	d.err = &llm.APIError{Provider: "test", Status: 500, Kind: llm.ErrOverloaded, Message: "down"}
	if _, err := (&Model{Decider: d}).Generate(t.Context(), p); !errors.Is(err, llm.ErrOverloaded) {
		t.Errorf("got %v", err)
	}
}

// second fails from the second request on.
type second struct {
	*script
	err error
}

func (s second) Decide(ctx context.Context, r *Request) (*Result, error) {
	if len(s.requests) > 0 {
		return nil, s.err
	}
	return s.script.Decide(ctx, r)
}

func TestSecondRequestFails(t *testing.T) {
	d := second{&script{answers: map[string]Answer{"route": chosen("refund", 0.9)}}, &llm.APIError{Provider: "test", Status: 503, Kind: llm.ErrOverloaded}}
	_, err := (&Model{Decider: d, Limits: Limits{Questions: 1}}).Generate(t.Context(), support())
	if !errors.Is(err, llm.ErrOverloaded) || !strings.Contains(err.Error(), "filling in refund") {
		t.Errorf("got %v", err)
	}
}

func TestLabels(t *testing.T) {
	d := &script{answers: map[string]Answer{"route": chosen("Refund (output)", 0.9)}}
	p := &llm.Prompt{Messages: llm.History{llm.UserText("Hi")}, NeedsTool: true, Tools: []llm.ToolSpec{
		{Name: "Refund", Description: "A tool", Parameters: object(jsonschema.Prop("a", YesNo{Text: "?"}.Schema()))},
		{Name: outputName + "_Refund", Description: "An output", Parameters: object(jsonschema.Prop("a", YesNo{Text: "?"}.Schema())), Output: true},
		{Name: outputName, Description: stockPurpose, Output: true,
			Parameters: &jsonschema.Schema{Title: "Ticket", Types: []string{"object"}, Properties: []jsonschema.Property{jsonschema.Prop("result", YesNo{Text: "Is it?"}.Schema())}, Required: []string{"result"}}},
		{Name: "done", Description: "Nothing to do", Output: true},
	}}
	r, err := (&Model{Decider: d}).Generate(t.Context(), p)
	if err != nil {
		t.Fatal(err)
	}
	if name, _ := args(t, r); name != outputName+"_Refund" {
		t.Errorf("got %s", name)
	}
	qs := questions(d.requests[0])
	want := `Choice{"Text":"Which of these does this call for?","Options":[{"Name":"Refund (output)","Description":"An output"},{"Name":"Ticket","Description":"Is it?"},` +
		`{"Name":"done","Description":"Nothing to do"},{"Name":"Refund","Description":"A tool"}],"Context":[]}`
	if qs["route"] != want {
		t.Errorf("got  %s\nwant %s", qs["route"], want)
	}
	// The name of the field around a value means nothing.
	if want := `YesNo{"Text":"Is it?","Yes":"","No":"","Context":[{"Name":"premise","Text":"If the user's request calls for Ticket."}]}`; qs["Ticket.result"] != want {
		t.Errorf("got  %s\nwant %s", qs["Ticket.result"], want)
	}

	// Names of questions must differ even if labels have dots.
	d.answers["route"] = chosen("a", 0.9)
	p.Tools = []llm.ToolSpec{
		{Name: "a", Description: "A", Parameters: object(jsonschema.Prop("b.c", YesNo{Text: "?"}.Schema()))},
		{Name: "a.b", Description: "B", Parameters: object(jsonschema.Prop("c", YesNo{Text: "?"}.Schema()))},
	}
	if _, err := (&Model{Decider: d}).Generate(t.Context(), p); err != nil {
		t.Error(err)
	}
}

func TestToolsAreCalledOnce(t *testing.T) {
	d := &script{answers: map[string]Answer{"route": chosen("output", 0.9), "urgent": yes(0.9)}}
	m := &Model{Decider: d}
	p := support()
	p.Tools = append(p.Tools[:1:1], p.Tools[2]) // without reply
	did := func(outcome llm.Outcome) llm.History {
		return llm.History{
			llm.UserText("I was charged twice!"),
			&llm.Response{Parts: []llm.ResponsePart{&llm.ToolCallPart{Tool: "refund", CallID: "1", Args: `{"full":true}`}}},
			&llm.Request{Parts: []llm.RequestPart{&llm.ToolResultPart{Tool: "refund", CallID: "1", Text: "9 EUR", Outcome: outcome}}},
		}
	}

	// Only the output is left, so there is nothing to choose.
	p.Messages = did(llm.Succeeded)
	r, err := m.Generate(t.Context(), p)
	if err != nil {
		t.Fatal(err)
	}
	if name, _ := args(t, r); name != outputName || r.Certainty.Tools != nil {
		t.Errorf("got %s with %+v", name, r.Certainty)
	}
	if got := string(jsonx.MustMarshal(d.requests[0].State)); got != `{"text":"I was charged twice!","done":[{"tool_call":{"name":"refund","args":{"full":true}}},{"tool_return":{"name":"refund","content":"9 EUR"}}]}` {
		t.Errorf("got %s", got)
	}

	p.Messages = did(llm.Retried)
	if r, err = m.Generate(t.Context(), p); err != nil || len(r.Certainty.Tools) != 2 {
		t.Errorf("a tool that asked for another call is not offered: %+v, %v", r, err)
	}
	p.Messages = append(did(llm.Succeeded), llm.UserText("And again!"))
	if r, err = m.Generate(t.Context(), p); err != nil || len(r.Certainty.Tools) != 2 {
		t.Errorf("a tool is not offered for a new message: %+v, %v", r, err)
	}

	p.Messages, p.Tools = did(llm.Succeeded), p.Tools[:1]
	if _, err = m.Generate(t.Context(), p); err == nil || !strings.Contains(err.Error(), "no tool left") {
		t.Errorf("got %v", err)
	}
	if _, ok := errors.AsType[*llm.APIError](err); !ok {
		t.Error("the step is not left to another model")
	}

	// What is left cannot be filled in, but that is only known now.
	p.Tools = support().Tools[:2]
	_, err = m.Generate(t.Context(), p)
	if h, ok := errors.AsType[*HandOff](err); !ok || h.Tool != "reply" || h.Probability != 1 {
		t.Errorf("got %v", err)
	}

	// A tool without arguments is called without asking anything.
	p.Tools = append(support().Tools[:1], llm.ToolSpec{Name: "escalate"})
	d.requests = nil
	if r, err = m.Generate(t.Context(), p); err != nil || len(d.requests) > 0 || r.Model != "scripted" {
		t.Errorf("got %+v, %v after %d requests", r, err, len(d.requests))
	}
	p.Tools[1].Parameters = object(jsonschema.Prop("a", YesNo{Text: "?"}.Schema()))
	if _, err = m.Generate(t.Context(), p); err != nil {
		t.Fatal(err)
	}
	if got := questions(d.requests[0])["a"]; !strings.Contains(got, `"premise","Text":"If the user's request calls for escalate."`) {
		t.Errorf("got %s", got)
	}
}

func TestPromptsThatAreRefused(t *testing.T) {
	for name, test := range map[string]struct {
		change func(p *llm.Prompt)
		want   string
	}{
		"text":               {func(p *llm.Prompt) { p.NeedsTool = false }, "text as output"},
		"no tools":           {func(p *llm.Prompt) { p.ToolChoice.Mode = llm.ChooseNone }, "text as output"},
		"image":              {func(p *llm.Prompt) { p.WantsImage = true }, "images as output"},
		"native tool":        {func(p *llm.Prompt) { p.NativeTools = make([]llm.NativeTool, 1) }, "native tools"},
		"native output":      {func(p *llm.Prompt) { p.Output = &llm.OutputSpec{Mode: llm.OutputNative} }, "output mode"},
		"nothing to fill in": {func(p *llm.Prompt) { p.Tools = append(p.Tools[1:2:2], p.Tools[1]) }, "nothing that test:scripted could fill in"},
		"one tool":           {func(p *llm.Prompt) { p.Tools = p.Tools[1:2] }, "reply with test:scripted: text: "},
		"empty output":       {func(p *llm.Prompt) { p.Tools = []llm.ToolSpec{{Name: "x", Output: true}} }, "no fields"},
		"free output": {func(p *llm.Prompt) {
			p.Tools = []llm.ToolSpec{{Name: "x", Output: true, Parameters: jsonschema.MustParse(`{"type":"object","additionalProperties":{"type":"string"}}`)}}
		}, "of type object"},
		"too many tools": {func(p *llm.Prompt) { p.Tools = append(p.Tools, llm.ToolSpec{Name: "more"}) }, "a choice between 4 tools and outputs; test:scripted takes at most 3"},
		"outputs without description": {func(p *llm.Prompt) {
			p.Tools[0].Output, p.Tools[0].Description = true, ""
		}, "the output refund without a description"},
		"output without description": {func(p *llm.Prompt) { p.Instructions = nil }, "the output final_result without a description"},
		"no messages":                {func(p *llm.Prompt) { p.Messages = nil }, "without any text"},
		"document": {func(p *llm.Prompt) {
			p.Messages = llm.History{llm.User(llm.Data([]byte("x"), "application/pdf"))}
		}, "application/pdf"},
		"document of a tool": {func(p *llm.Prompt) {
			p.Messages = llm.History{&llm.Request{Parts: []llm.RequestPart{&llm.ToolResultPart{Files: []*llm.File{llm.Data(nil, "text/plain")}}}}}
		}, "text/plain"},
		"document of a model": {func(p *llm.Prompt) {
			p.Messages = llm.History{&llm.Response{Parts: []llm.ResponsePart{&llm.FilePart{File: llm.Data(nil, "audio/wav")}}}}
		}, "audio/wav"},
		"document that was kept": {func(p *llm.Prompt) {
			kept := &llm.UserPart{Content: []llm.Content{llm.Data(nil, "audio/wav")}}
			p.Messages = llm.History{&llm.Response{Parts: []llm.ResponsePart{&llm.CompactionPart{Summary: "x", Kept: []*llm.UserPart{kept}}}}}
		}, "audio/wav"},
	} {
		t.Run(name, func(t *testing.T) {
			p, d := support(), &script{}
			test.change(p)
			m := &Model{Decider: d, Limits: Limits{Options: 3}}
			_, err := m.Generate(t.Context(), p)
			if !errors.Is(err, llm.ErrUnsupported) || !strings.Contains(err.Error(), test.want) {
				t.Errorf("got %v, want %q", err, test.want)
			}
			if len(d.requests) > 0 {
				t.Error("a request was made")
			}
		})
	}
}

func TestToolChoice(t *testing.T) {
	d := &script{answers: map[string]Answer{"full": yes(0.9)}}
	p := support()
	p.NeedsTool, p.ToolChoice = false, llm.ToolChoice{Mode: llm.ChooseRequired, Names: []string{"refund"}}
	r, err := (&Model{Decider: d}).Generate(t.Context(), p)
	if err != nil {
		t.Fatal(err)
	}
	if name, args := args(t, r); name != "refund" || args != `{"full":true}` {
		t.Errorf("got %s %s", name, args)
	}
}

func TestRulesForSeveralAnswers(t *testing.T) {
	d := &script{}
	p := output(`{"type":"object","properties":{"a":{"type":"array","minItems":1,"items":{"enum":["x","y"]}}},"required":["a"]}`)
	_, err := (&Model{Decider: d}).Generate(t.Context(), p)
	if _, ok := errors.AsType[*HandOff](err); !ok {
		t.Errorf("got %v", err)
	}
	if v, ok := errors.AsType[*jsonschema.ValidationError](err); !ok {
		t.Errorf("got %v", v)
	}
}

type roundTrip func(*http.Request) (*http.Response, error)

func (f roundTrip) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func TestImages(t *testing.T) {
	d := &script{}
	m := &Model{Decider: d, Limits: Limits{Images: 1}}
	p := output(`{"type":"object","properties":{"a":{"type":"boolean"}},"required":["a"]}`)
	photo := llm.Data([]byte("photo"), "image/png")
	p.Messages = llm.History{llm.User(llm.Text("What is this?"), llm.CachePoint{}, photo)}
	if _, err := m.Generate(t.Context(), p); err != nil {
		t.Fatal(err)
	}
	if r := d.requests[0]; r.State != "What is this?\n\n<image 1>" || len(r.Images) != 1 || r.Images[0] != photo {
		t.Errorf("got %v with %v", r.State, r.Images)
	}
	m.fetch.Client = &http.Client{Transport: roundTrip(func(r *http.Request) (*http.Response, error) {
		return &http.Response{StatusCode: 200, Header: http.Header{"Content-Type": {"image/png"}}, Body: io.NopCloser(strings.NewReader("remote")), Request: r}, nil
	})}
	p.Messages = llm.History{llm.User(llm.FileURL("https://example.com/x.png"))}
	if _, err := m.Generate(t.Context(), p); err != nil {
		t.Fatal(err)
	}
	if r := d.requests[1]; string(r.Images[0].Data) != "remote" {
		t.Errorf("got %+v", r.Images[0])
	}

	p.Messages = llm.History{llm.User(photo, photo)}
	_, err := m.Generate(t.Context(), p)
	if _, ok := errors.AsType[*HandOff](err); !ok || !strings.Contains(err.Error(), "there are 2 images, but it takes at most 1") {
		t.Errorf("got %v", err)
	}
}

func TestInfo(t *testing.T) {
	d := &script{info: llm.Info{Provider: "test", Name: "x", Profile: llm.Profile{ContextWindow: 100, NoSampling: true}}}
	want := llm.Profile{Tools: true, RequiredToolChoice: true, SystemInHistory: true, DefaultOutput: llm.OutputTool, ContextWindow: 100, NoSampling: true}
	if got := (&Model{Decider: d}).Info(); got.ID() != "test:x" || !reflect.DeepEqual(got.Profile, want) {
		t.Errorf("got %+v", got)
	}
}

func TestAgent(t *testing.T) {
	type ticket struct {
		_      struct{} `description:"Triage a support ticket."`
		Urgent bool     `json:"urgent" description:"Does this need a reply within the hour?"`
		Team   string   `json:"team" enum:"billing,technical" description:"Which team owns it?"`
		Notes  string   `json:"notes,omitzero"`
	}
	refunds := 0
	refund := tool.New("refund", "Pay a customer back.", func(_ context.Context, in struct {
		Full bool `json:"full" description:"The whole amount?"`
	}) (string, error) {
		refunds++
		return "done", nil
	})
	d := &script{answers: map[string]Answer{
		"route": chosen("refund", 0.9), "refund.full": yes(0.9),
		"urgent": yes(0.9), "team": chosen("technical", 0.8),
	}}
	a, err := agent.New[ticket](&Model{Decider: d}, agent.Tools(refund))
	if err != nil {
		t.Fatal(err)
	}
	res, err := a.Run(t.Context(), "I was charged twice!")
	if err != nil {
		t.Fatal(err)
	}
	if res.Output != (ticket{Urgent: true, Team: "technical"}) || refunds != 1 || len(d.requests) != 2 {
		t.Errorf("got %+v after %d refunds and %d requests", res.Output, refunds, len(d.requests))
	}
	if c := res.Response().Certainty; c == nil || c.Fields["team"]["technical"] != 0.8 {
		t.Errorf("got %+v", c)
	}

	// Streaming gives the same.
	d.requests = nil
	if _, err := a.Stream(t.Context(), "I was charged twice!").Result(); err != nil {
		t.Fatal(err)
	}
	if len(d.requests) != 2 {
		t.Errorf("made %d requests", len(d.requests))
	}
	d.err = errors.New("no connection")
	for _, err := range (&Model{Decider: d}).Stream(t.Context(), support()) {
		if !errors.Is(err, d.err) {
			t.Errorf("got %v", err)
		}
	}
}
