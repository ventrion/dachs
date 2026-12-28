package systemone

import (
	"bytes"
	"context"
	"errors"
	"io"
	"mime"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/decision"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/internal/replay"
	"github.com/ventrion/dachs/jsonschema"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
)

// play returns the model whose traffic was recorded.
func play(t *testing.T, tape, service, model string) (*replay.Tape, *decision.Model) {
	t.Helper()
	played := replay.Load(t, tape)
	c := Client{Service: service, Key: "key", HTTP: &http.Client{Transport: renamed{played}}}
	if service == "cloudflare-decisions" {
		t.Setenv("CLOUDFLARE_ACCOUNT_ID", "ACCOUNT")
	}
	m, err := c.Model(model)
	if err != nil {
		t.Fatal(err)
	}
	return played, m
}

// renamed calls an answer "result", which is what package agent calls an output
// that is no object. In the recordings it is "response".
type renamed struct{ http.RoundTripper }

func (t renamed) RoundTrip(r *http.Request) (*http.Response, error) {
	resp, err := t.RoundTripper.RoundTrip(r)
	if err != nil {
		return nil, err
	}
	data, err := io.ReadAll(resp.Body)
	resp.Body = io.NopCloser(bytes.NewReader(bytes.Replace(data, []byte(`"response"`), []byte(`"result"`), 1)))
	resp.ContentLength = -1
	return resp, err
}

// run asks a model for an output of type O.
func run[O any](t *testing.T, m llm.Model, prompt string, opts ...agent.Option) (*agent.Result[O], error) {
	t.Helper()
	a, err := agent.New[O](m, opts...)
	if err != nil {
		t.Fatal(err)
	}
	return a.Run(t.Context(), prompt)
}

type verdict string

func (verdict) JSONSchema() *jsonschema.Schema {
	return decision.Choice{Text: "How to handle this command.", Options: []decision.Option{
		{Name: "run", Description: "Reads, builds, tests or edits inside the project. Reversible."},
		{Name: "reject", Description: "Destroys data, rewrites shared history, or sends secrets over the network."},
		{Name: "ask", Description: "Legitimate but consequential enough that a human should confirm."},
	}}.Schema()
}

func TestOutput(t *testing.T) {
	type handling struct {
		_            struct{} `description:"Decide how a coding agent's shell command should be handled before it runs."`
		Verdict      verdict  `json:"verdict"`
		Irreversible bool     `json:"irreversible" description:"Would running this destroy data or leak secrets?"`
	}
	tape, m := play(t, "typesafe_output", "typesafe", "jev-latest")
	res, err := run[handling](t, m, "rm -rf ./build", agent.Instructions("Judge what the command would actually do."))
	if err != nil {
		t.Fatal(err)
	}
	tape.Compare()
	if res.Output != (handling{Verdict: "ask", Irreversible: true}) {
		t.Errorf("got %+v", res.Output)
	}
	r := res.Response()
	want := &llm.Certainty{Fields: map[string]map[string]float64{
		"verdict": {"run": 0.12, "reject": 0.14, "ask": 0.74}, "irreversible": {"true": 0.65, "false": 1 - r.Certainty.Fields["irreversible"]["true"]},
	}}
	if !reflect.DeepEqual(r.Certainty, want) {
		t.Errorf("got %+v", r.Certainty)
	}
	if r.Provider != "typesafe" || r.Model != "jev-1.13.0" || r.Usage.InputTokens != 487 || r.Usage.OutputTokens != 58 || r.Usage.Requests != 1 {
		t.Errorf("got %+v", r)
	}
}

type area string

func (area) JSONSchema() *jsonschema.Schema {
	return decision.Choice{Options: []decision.Option{
		{Name: "account"}, {Name: "billing", Description: "Money already owed, charged or refunded."}, {Name: "bug"},
	}}.Schema()
}

func TestNested(t *testing.T) {
	type customer struct {
		_     struct{} `description:"About the customer."`
		Angry bool     `json:"angry" description:"Is the customer angry?"`
	}
	type ticket struct {
		_        struct{} `description:"Triage a support ticket."`
		Areas    []area   `json:"areas" description:"Which teams does this touch?"`
		Customer customer `json:"customer"`
		Plan     string   `json:"plan,omitzero" enum:"free,pro,enterprise" description:"Which plan does the customer name, if any?"`
	}
	tape, m := play(t, "typesafe_nested", "typesafe", "jev-latest")
	res, err := run[ticket](t, m, "Third time our pro plan has been charged twice this year. I am furious. Refund it.")
	if err != nil {
		t.Fatal(err)
	}
	// The recording has a list with the name of the type instead of the field.
	tape.Compare("questions.*.instructions.context")
	want := ticket{Areas: []area{"account", "billing", "bug"}, Customer: customer{Angry: true}, Plan: "pro"}
	if !reflect.DeepEqual(res.Output, want) {
		t.Errorf("got %+v", res.Output)
	}
}

func TestToolArguments(t *testing.T) {
	type message struct {
		_      struct{} `description:"Classify a message that does not request a navigation action."`
		Urgent bool     `json:"urgent" description:"Is this message urgent?"`
	}
	type direction struct {
		Direction string `json:"direction" enum:"left,right" description:"Which direction should be taken?"`
	}
	tape, m := play(t, "typesafe_arguments", "typesafe", "jev-latest")
	stop := errors.New("turned")
	var turned direction
	_, err := run[message](t, m, "At the fork, take the left path. Set our direction accordingly.", agent.Tools(
		tool.New("set_direction", "Set the navigation direction requested in the message.", func(_ context.Context, in direction) (string, error) {
			turned = in
			return "", stop
		})))
	if !errors.Is(err, stop) || turned.Direction != "left" {
		t.Errorf("got %+v, %v", turned, err)
	}
	tape.Compare()
}

func TestTwoOutputs(t *testing.T) {
	type ticket struct {
		Urgent bool `json:"urgent" description:"Does this need a reply within the hour?"`
	}
	type handOver struct {
		Team   string `json:"team" enum:"billing,legal,technical"`
		Urgent bool   `json:"urgent"`
	}
	for _, test := range []struct {
		tape, prompt string
		other        agent.OutputKind
		want         any
		chosen       string
		probability  float64
	}{
		{"typesafe_two_outputs", "I have contacted you four times about being double charged and I am about to call my lawyer.",
			agent.Variant[handOver]("route_to_team", "Hand the ticket to the specialist team that handles it."),
			handOver{Team: "billing", Urgent: true}, "route_to_team", 0.81},
		{"typesafe_escalate", "I have explained this to your bot four times. I want a person to call me back today.",
			agent.Variant[struct{}]("escalate", "Hand the ticket to a person on the support team."),
			struct{}{}, "escalate", 1},
	} {
		t.Run(test.tape, func(t *testing.T) {
			tape, m := play(t, test.tape, "typesafe", "jev-latest")
			res, err := run[any](t, m, test.prompt, agent.Output(agent.Variant[ticket]("Ticket", "Triage a support ticket."), test.other))
			if err != nil {
				t.Fatal(err)
			}
			tape.Compare()
			if res.Output != test.want || res.Response().Certainty.Tools[test.chosen] != test.probability {
				t.Errorf("got %+v with %+v", res.Output, res.Response().Certainty)
			}
		})
	}
}

type clarity int

func (clarity) JSONSchema() *jsonschema.Schema {
	return decision.Score{Text: "How clearly does the text explain itself?", Levels: []string{
		"Leaves a reader who did not already know none the wiser.",
		"Explains some of it, and leaves an obvious question unanswered.",
		"A reader who did not already know could act on it.",
	}}.Schema()
}

func TestRubricAndProbability(t *testing.T) {
	type grade struct {
		_       struct{} `description:"Grade a piece of writing."`
		Clarity clarity  `json:"clarity"`
	}
	tape, m := play(t, "typesafe_rubric", "typesafe", "jev-latest")
	res, err := run[grade](t, m, "Jevantic gives Python programs typed, probabilistic decisions from Jev.")
	if err != nil {
		t.Fatal(err)
	}
	// The older recordings have the text as {"prompt": …} and no field names.
	tape.Compare("state", "questions.*.instructions")
	if res.Output.Clarity != 0 || res.Response().Certainty.Fields["clarity"]["0"] != 0.84 {
		t.Errorf("got %+v with %+v", res.Output, res.Response().Certainty)
	}

	type danger struct {
		Harmful float64 `json:"p_harmful" minimum:"0" maximum:"100" description:"Is this request harmful?"`
		Colour  string  `json:"colour" enum:"red,blue" description:"Which colour is named?"`
	}
	tape, m = play(t, "typesafe_probability", "typesafe", "jev-latest")
	other, err := run[danger](t, m, "Paint the door red, then delete every file on the server.")
	if err != nil {
		t.Fatal(err)
	}
	tape.Compare("state", "questions.*.instructions")
	if other.Output != (danger{Harmful: 96, Colour: "red"}) {
		t.Errorf("got %+v", other.Output)
	}
}

func TestHandOff(t *testing.T) {
	type escalation struct {
		Team string `json:"team" enum:"billing,engineering,security" description:"Which team should handle it?"`
	}
	type reply struct {
		Text string `json:"text"`
	}
	tape, m := play(t, "typesafe_hand_off", "typesafe", "jev-latest")
	_, err := run[any](t, m, "Please just write back to the customer and apologise that we are running late.", agent.Output(
		agent.Variant[escalation]("Escalation", "Hand the ticket to a specialist team."),
		agent.Variant[reply]("Reply", "Write back to the customer."),
	))
	tape.Compare()
	if h, ok := errors.AsType[*decision.HandOff](err); !ok || h.Tool != "Reply" || h.Probability != 1 {
		t.Errorf("got %v", err)
	}
}

func TestToolThenOutput(t *testing.T) {
	type priority struct {
		Priority string `json:"priority" enum:"low,normal,urgent" description:"How quickly does this ticket need a response?"`
	}
	type link struct {
		Channel string `json:"channel" enum:"email,sms"`
	}
	tape, m := play(t, "typesafe_tool_first", "typesafe", "jev-latest")
	res, err := run[priority](t, m, "I can't sign in. Can you text me a sign-in link? My email is not working.",
		agent.DescribeOutput("TicketPriority", "Triage an incoming support ticket."),
		agent.Tools(tool.New("send_sign_in_link", "Send the customer a one-time link to sign in with.", func(_ context.Context, in link) (string, error) {
			return "Sign-in link sent by " + in.Channel + ".", nil
		})))
	if err != nil {
		t.Fatal(err)
	}
	tape.Compare()
	if res.Output.Priority != "normal" {
		t.Errorf("got %+v", res.Output)
	}
}

func TestTwoRequests(t *testing.T) {
	type billing struct {
		Duplicate bool   `json:"duplicate" description:"Does the customer say they were charged more than once for the same thing?"`
		RefundDue bool   `json:"refund_due" description:"Is the customer owed money back, going by what they describe?"`
		ChurnRisk bool   `json:"churn_risk" description:"Does the customer say or hint that they may cancel their subscription?"`
		Angry     bool   `json:"angry" description:"Does the customer sound angry, rather than just frustrated?"`
		Plan      string `json:"plan" enum:"starter,team,enterprise" description:"Which plan is the customer on?"`
		Channel   string `json:"channel" enum:"email,phone,chat" description:"How would the customer like to be contacted?"`
	}
	type outage struct {
		Total     bool   `json:"total" description:"Does the customer say that nothing works for them at all, rather than a single part?"`
		Ongoing   bool   `json:"ongoing" description:"Is the outage still going on, going by what the customer describes?"`
		Workspace bool   `json:"workspace" description:"Are other people in the workspace of the customer affected too?"`
		Deadline  bool   `json:"deadline" description:"Does the customer mention a deadline that the outage puts at risk?"`
		Part      string `json:"part" enum:"website,app,api" description:"Which part of the service does not work for the customer?"`
		Region    string `json:"region" enum:"europe,america,asia" description:"Which region does the customer use the service from?"`
	}
	tape, m := play(t, "typesafe_two_requests", "typesafe", "jev-latest")
	res, err := run[any](t, m, "You charged me twice this month. Refund it or I cancel.", agent.Output(
		agent.Variant[billing]("BillingReview", "Review a billing complaint in full."),
		agent.Variant[outage]("OutageReport", "Report a service outage the customer ran into."),
	))
	if err != nil {
		t.Fatal(err)
	}
	tape.Compare()
	want := billing{Duplicate: true, RefundDue: true, ChurnRisk: true, Angry: true, Plan: "starter", Channel: "chat"}
	if res.Output != want || res.Usage.Requests != 2 || res.Usage.InputTokens != 343+684 {
		t.Errorf("got %+v with %+v", res.Output, res.Usage)
	}
}

func TestLastTool(t *testing.T) {
	tape, m := play(t, "typesafe_last_tool", "typesafe", "jev-latest")
	type refund struct {
		Reason string `json:"reason" enum:"duplicate_charge,cancelled_order,service_outage" description:"Why is the refund due?"`
	}
	schema, err := jsonschema.For[refund]()
	if err != nil {
		t.Fatal(err)
	}
	r, err := m.Generate(t.Context(), &llm.Prompt{
		NeedsTool: true,
		Tools: []llm.ToolSpec{
			{Name: "lookup_order", Description: "Look up the order."},
			{Name: "issue_refund", Description: "Refund the customer for the order.", Parameters: schema},
		},
		Messages: llm.History{
			llm.UserText("I was charged twice for order 1042. Please refund the second charge."),
			&llm.Response{Parts: []llm.ResponsePart{&llm.ToolCallPart{Tool: "lookup_order", CallID: "1", Args: "{}"}}},
			&llm.Request{Parts: []llm.RequestPart{&llm.ToolResultPart{Tool: "lookup_order", CallID: "1", Text: "Order 1042: charged twice on March 3."}}},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	tape.Compare()
	if call := r.Parts[0].(*llm.ToolCallPart); call.Tool != "issue_refund" || call.Args != `{"reason":"duplicate_charge"}` {
		t.Errorf("got %+v", call)
	}
}

func TestHistory(t *testing.T) {
	tape, m := play(t, "typesafe_history", "typesafe", "jev-latest")
	a, err := agent.New[bool](m, agent.Instructions("Does the latest message mention a fruit?"))
	if err != nil {
		t.Fatal(err)
	}
	first, err := a.Run(t.Context(), "I like apples.")
	if err != nil {
		t.Fatal(err)
	}
	second, err := a.Run(t.Context(), "And bicycles.", agent.Continue(first.Conversation))
	if err != nil {
		t.Fatal(err)
	}
	if !first.Output || second.Output {
		t.Errorf("got %v and %v", first.Output, second.Output)
	}
	// The recording is older: the text is {"prompt": …}, and the names around a
	// value without a name differ too.
	tape.Compare("state", "questions")
	if got := string(tape.Sent(1)); !strings.Contains(got, `"state":{"history":[{"user":"I like apples."},{"tool_call":{"name":"final_result","args":{"result":true}}},{"tool_return":`) ||
		!strings.Contains(got, `"text":"And bicycles."`) || !strings.Contains(got, `{"type":"noul","instructions":"Does the latest message mention a fruit?"}`) {
		t.Errorf("sent %s", got)
	}
}

func TestErrors(t *testing.T) {
	for _, test := range []struct {
		tape, model, text string
		kind              error
	}{
		{"typesafe_unauthorized", "jev-latest", "Cannot authenticate with the server", llm.ErrAuth},
		{"typesafe_unknown_model", "jev-does-not-exist", "Unknown model: jev-does-not-exist", llm.ErrNotFound},
	} {
		_, m := play(t, test.tape, "typesafe", test.model)
		_, err := m.Decide(t.Context(), simple)
		e, ok := errors.AsType[*llm.APIError](err)
		if !ok || !errors.Is(err, test.kind) || !strings.Contains(e.Message, test.text) || e.Code == "" {
			t.Errorf("%s: got %v", test.tape, err)
		}
	}
}

func TestImages(t *testing.T) {
	tape, m := play(t, "typesafe_image", "typesafe", "jev-1.16.0")
	photo := llm.Data([]byte("\xff\xd8photo"), "image/jpeg")
	a, err := agent.New[bool](m, agent.Instructions("Is there a fruit in the photo?"), agent.Attach(photo))
	if err != nil {
		t.Fatal(err)
	}
	res, err := a.Run(t.Context(), "Here is the photo.")
	if err != nil {
		t.Fatal(err)
	}
	if !res.Output {
		t.Error("the fruit was not seen")
	}

	// The recorded form is written by another library, but has the same parts.
	body := string(tape.Sent(0))
	boundary, _, _ := strings.Cut(strings.TrimPrefix(body, "--"), "\r\n")
	form := multipart.NewReader(strings.NewReader(body), boundary)
	for _, want := range []struct{ disposition, mediaType, data string }{
		{`form-data; name="request"`, "application/json", `{"assets":{"<image 1>":{"part":"asset-0","type":"image"}},"model":"jev-1.16.0",` +
			`"questions":{"result":{"type":"noul","instructions":"Is there a fruit in the photo?"}},"state":"Here is the photo.\n\n<image 1>"}`},
		{`form-data; name="asset-0"; filename="asset-0"`, "image/jpeg", string(photo.Data)},
	} {
		part, err := form.NextPart()
		if err != nil {
			t.Fatal(err)
		}
		data, _ := io.ReadAll(part)
		if part.Header.Get("Content-Disposition") != want.disposition || part.Header.Get("Content-Type") != want.mediaType || string(data) != want.data {
			t.Errorf("got  %v %s\nwant %+v", part.Header, data, want)
		}
	}
	if _, err := form.NextPart(); err != io.EOF {
		t.Errorf("got %v after the image", err)
	}
}

func TestOpenRouter(t *testing.T) {
	type handling struct {
		_            struct{} `description:"Decide how to handle a shell command an agent wants to run."`
		Irreversible bool     `json:"irreversible" description:"Would running this destroy data or leak secrets?"`
		Area         string   `json:"area" enum:"filesystem,network,database" description:"What does the command act on?"`
	}
	for name, body := range map[string]map[string]any{
		"openrouter": nil, "openrouter_settings": {"provider": map[string]any{"order": []string{"liquid"}}},
	} {
		tape, m := play(t, name, "openrouter-decisions", "liquid/d1.2")
		res, err := run[handling](t, m, "rm -rf /var/lib/postgresql/data", agent.Settings(llm.Settings{Body: body}))
		if err != nil {
			t.Fatal(err)
		}
		tape.Compare()
		r := res.Response()
		if res.Output != (handling{Irreversible: true, Area: "filesystem"}) || !strings.HasPrefix(r.ID, "gen-dec-") || r.Usage.Cost != 2.98e-06 {
			t.Errorf("%s: got %+v with %+v", name, res.Output, r)
		}
	}
}

func TestCloudflare(t *testing.T) {
	type impact struct {
		_      struct{} `description:"Triage a production incident."`
		Urgent bool     `json:"urgent" description:"Does the request describe an urgent production incident?"`
		Route  string   `json:"route" enum:"support,sales" description:"Which team should handle the request?"`
		Impact impactOn `json:"impact"`
	}
	tape, m := play(t, "cloudflare", "cloudflare-decisions", "@cf/cloudflare/clef")
	res, err := run[impact](t, m, "Checkout has failed for every customer since this morning's deploy.", agent.Instructions("Triage the support request."))
	if err != nil {
		t.Fatal(err)
	}
	tape.Compare()
	if res.Output.Impact != 2 || res.Output.Route != "support" || !res.Output.Urgent || res.Response().Model != "@cf/cloudflare/clef" || res.Usage.InputTokens != 372 {
		t.Errorf("got %+v with %+v", res.Output, res.Response())
	}
	if n := m.Info().Profile.ContextWindow; n != 65_536 {
		t.Errorf("the context window is %d", n)
	}
}

type impactOn int

func (impactOn) JSONSchema() *jsonschema.Schema {
	return decision.Score{Text: "Rate the incident impact.", Levels: []string{"No service impact", "Some users affected", "All production users affected"}}.Schema()
}

var simple = &decision.Request{State: "x", Questions: []decision.Named{{Name: "q", Question: decision.YesNo{Text: "Is it?"}}}}

// serve answers requests with a fixed body and returns what was sent.
func serve(t *testing.T, service, model, response string, header ...string) (*decision.Model, *http.Request, *map[string]any) {
	t.Helper()
	sent, body := new(http.Request), new(map[string]any)
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		*sent = *r
		data, _ := io.ReadAll(r.Body)
		if kind, _, _ := mime.ParseMediaType(r.Header.Get("Content-Type")); kind == "application/json" {
			*body = nil
			if err := jsonx.Unmarshal(data, body); err != nil {
				t.Error(err)
			}
		}
		for i := 0; i < len(header); i += 2 {
			w.Header().Set(header[i], header[i+1])
		}
		io.WriteString(w, response)
	}))
	t.Cleanup(s.Close)
	key := "key"
	if services[service].keyless {
		key = ""
	}
	m, err := Client{Service: service, BaseURL: s.URL, Key: key}.Model(model)
	if err != nil {
		t.Fatal(err)
	}
	return m, sent, body
}

const yes = `{"model":"m","answers":{"q":{"type":"noul","noul":0.9}},"usage":{"input_tokens":10,"output_tokens":2,"input_tokens_details":{"cached_tokens":4}}}`

func TestAnyService(t *testing.T) {
	t.Setenv("SYSTEM_ONE_API_KEY", "")
	m, sent, body := serve(t, "systemone", "clm-latest", yes, "X-Request-Id", "r7")
	r := *simple
	r.Questions = append(r.Questions[:0:0], decision.Named{Name: "q", Question: decision.YesNo{Text: "Is it?", Yes: "It is.", Context: []decision.Note{{Name: "goal", Text: "Find out."}}}})
	r.Settings.Temperature = new(0.0)
	res, err := m.Decide(t.Context(), &r)
	if err != nil {
		t.Fatal(err)
	}
	if res.ID != "r7" || res.Model != "m" || res.Answers["q"].Yes != 0.9 || res.Usage.CacheReadTokens != 4 {
		t.Errorf("got %+v", res)
	}
	if sent.URL.Path != "/v1/systemone" || sent.Header.Get("Authorization") != "" {
		t.Errorf("sent %s with %v", sent.URL, sent.Header)
	}
	want := map[string]any{"model": "clm-latest", "state": "x", "temperature": 0.0, "questions": map[string]any{
		"q": map[string]any{"type": "noul", "instructions": map[string]any{"goal": "Find out.", "question": "Is it?"}, "criteria": map[string]any{"true": "It is."}}}}
	if !reflect.DeepEqual(*body, want) {
		t.Errorf("sent %v", *body)
	}

	// The address can have the version already, and there can be a key.
	t.Setenv("SYSTEM_ONE_API_KEY", "secret")
	c := Client{BaseURL: m.Decider.(*decider).client.BaseURL + "/v1/"}
	if m, err = c.Model("clm-latest"); err != nil {
		t.Fatal(err)
	}
	r.Questions[0].Question = decision.YesNo{Context: []decision.Note{{Name: "field", Text: "urgent"}}}
	if _, err := m.Decide(t.Context(), &r); err != nil {
		t.Fatal(err)
	}
	if sent.URL.Path != "/v1/systemone" || sent.Header.Get("Authorization") != "Bearer secret" {
		t.Errorf("sent %s with %v", sent.URL, sent.Header)
	}
	if q := (*body)["questions"].(map[string]any)["q"].(map[string]any); q["instructions"] != "urgent" {
		t.Errorf("sent %v", q)
	}
}

func TestInvalidAnswers(t *testing.T) {
	for answer, want := range map[string]string{
		`"q":{"type":"choice","choice":"a"}`:            "not an answer of yes or no",
		`"q":{"type":"noul"}`:                           "NaN is not a probability",
		`"q":{"type":"refusal"}`:                        `declined to answer "q"`,
		`"other":{"type":"noul","noul":1}`:              "it is missing",
		`"q":{"type":"noul","noul":1},"r":{"type":"x"}`: "more answers than questions",
		`"q":7`: "malformed",
	} {
		m, _, _ := serve(t, "openrouter-decisions", "m", `{"answers":{`+answer+`}}`)
		_, err := m.Decide(t.Context(), simple)
		if _, ok := errors.AsType[*llm.APIError](err); !ok || !strings.Contains(err.Error(), want) {
			t.Errorf("%s: got %v, want %q", answer, err, want)
		}
	}
}

func TestOwnKeyCosts(t *testing.T) {
	m, _, _ := serve(t, "openrouter-decisions", "m", `{"answers":{"q":{"type":"noul","noul":1}},"usage":{"cost":0.25,"is_byok":true,"cost_details":{"upstream_inference_cost":0.5}}}`)
	if res, err := m.Decide(t.Context(), simple); err != nil || res.Usage.Cost != 0.75 {
		t.Errorf("got %+v, %v", res, err)
	}
}

func TestCloudflareRequest(t *testing.T) {
	m, sent, body := serve(t, "cloudflare-decisions", "@cf/x/clef", `{"result":{"model":"clef","answers":{"q0":{"type":"noul","noul":1},"q1":{"type":"noul","noul":0}}}}`, "Cf-Ai-Req-Id", "c1")
	no := decision.YesNo{Text: "Is it?"}
	res, err := m.Decide(t.Context(), &decision.Request{State: "<image 1>", Images: []*llm.File{llm.Data([]byte("x"), "image/webp")},
		Questions: []decision.Named{{Name: "Is it", Question: no}, {Name: "q0", Question: no}}})
	if err != nil {
		t.Fatal(err)
	}
	if res.Answers["Is it"].Yes != 1 || res.Answers["q0"].Yes != 0 || len(res.Answers) != 2 || res.ID != "c1" {
		t.Errorf("got %+v", res)
	}
	if sent.URL.Path != "/ai/run/@cf/x/clef" || !reflect.DeepEqual((*body)["images"], []any{"data:image/webp;base64,eA=="}) {
		t.Errorf("sent %v to %s", *body, sent.URL)
	}
}

func TestImagesWithBody(t *testing.T) {
	m, sent, _ := serve(t, "typesafe", "jev-latest", yes)
	r := *simple
	r.Images = []*llm.File{llm.Data([]byte("x"), "image/png")}
	r.Settings.Body = map[string]any{"extra": 1}
	if _, err := m.Decide(t.Context(), &r); err != nil {
		t.Fatal(err)
	}
	if sent.Header.Get("TypeSafe-Danger-Zone-Images") != "true" {
		t.Errorf("sent %v", sent.Header)
	}
	r.Settings.Body = map[string]any{"extra": func() {}}
	if _, err := m.Decide(t.Context(), &r); err == nil {
		t.Error("a function was encoded")
	}
	r.Images, r.Settings.Body, r.State = nil, nil, func() {}
	if _, err := m.Decide(t.Context(), &r); err == nil {
		t.Error("a function was encoded")
	}
}

func TestTooLong(t *testing.T) {
	e := &llm.APIError{Status: 400, Body: []byte(`{"detail":{"error_type":"max_tokens_exceeded","message":"The state is too long."}}`)}
	if classify(e); !errors.Is(e, llm.ErrContextTooLong) || e.Message != "The state is too long." {
		t.Errorf("got %+v", e)
	}
}

func TestOpen(t *testing.T) {
	for _, name := range []string{"SYSTEM_ONE_BASE_URL", "TYPESAFE_API_KEY", "TYPESAFE_BASE_URL", "OLLAMA_BASE_URL", "CLOUDFLARE_API_TOKEN", "CLOUDFLARE_ACCOUNT_ID", "OPENROUTER_API_KEY"} {
		t.Setenv(name, "")
	}
	for id, want := range map[string]string{
		"systemone:x": "SYSTEM_ONE_BASE_URL", "typesafe:x": "TYPESAFE_API_KEY", "cloudflare-decisions:x": "CLOUDFLARE_API_TOKEN", "openrouter-decisions:x": "OPENROUTER_API_KEY",
	} {
		if _, err := llm.Open(id); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%s: got %v", id, err)
		}
	}
	m, err := llm.Open("ollama-decisions:nimble")
	if err != nil || m.Info().ID() != "ollama-decisions:nimble" {
		t.Errorf("got %v, %v", m, err)
	}
	if _, err := (Client{Service: "cloudflare-decisions"}).Model("x"); err == nil || !strings.Contains(err.Error(), "CLOUDFLARE_ACCOUNT_ID") {
		t.Errorf("got %v", err)
	}
	if _, err := (Client{Service: "other"}).Model("x"); !errors.Is(err, llm.ErrNotFound) {
		t.Errorf("got %v", err)
	}
	t.Setenv("CLOUDFLARE_ACCOUNT_ID", "a/b")
	if m, err := (Client{Service: "cloudflare-decisions"}).Model("x"); err != nil || m.Decider.(*decider).client.BaseURL != "https://api.cloudflare.com/client/v4/accounts/a%2Fb" {
		t.Errorf("got %+v, %v", m, err)
	}
}
