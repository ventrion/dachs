package openai

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/internal/replay"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/native"
)

// whole returns a complete response with the given output items.
func whole(items string) string {
	return `{"id":"resp_1","model":"gpt-5","status":"completed","output":[` + items + `],"usage":{"input_tokens":1,"output_tokens":1}}`
}

// received returns the response to a body, once complete and once as a stream
// that has it only in the last event.
func received(t *testing.T, model, body string) (*llm.Response, error) {
	t.Helper()
	c := serve(t, func(w http.ResponseWriter, r *http.Request) {
		if data, _ := io.ReadAll(r.Body); strings.Contains(string(data), `"stream":true`) {
			w.Header().Set("Content-Type", "text/event-stream")
			fmt.Fprintf(w, "data: {\"type\":\"response.completed\",\"response\":%s}\n\n", body)
			return
		}
		fmt.Fprint(w, body)
	})
	p := &llm.Prompt{Messages: llm.History{llm.UserText("Hello")}}
	r, err := c.Responses(model).Generate(t.Context(), p)
	s, streamErr := llm.Collect(c.Responses(model).Stream(t.Context(), p))
	if fmt.Sprint(err) != fmt.Sprint(streamErr) {
		t.Errorf("%v, but the stream: %v", err, streamErr)
	}
	if err == nil && string(jsonx.MustMarshal(r.Parts)) != string(jsonx.MustMarshal(s.Parts)) {
		t.Errorf("%s, but the stream: %s", jsonx.MustMarshal(r.Parts), jsonx.MustMarshal(s.Parts))
	}
	return r, err
}

// TestResponsesStreams evaluates streams event by event, and again from the last
// event, which has the whole response.
func TestResponsesStreams(t *testing.T) {
	for _, name := range []string{"stream", "phase_stream", "websearch_stream", "background_after"} {
		for _, x := range recorded(t, "responses_"+name) {
			var events string
			if jsonx.Unmarshal(x.Response, &events) == nil {
				t.Run(name, func(t *testing.T) { compareStream(t, events) })
			}
		}
	}
	t.Run("invented", func(t *testing.T) {
		items := []string{
			`{"type":"reasoning","id":"rs_1","encrypted_content":"x","summary":[{"type":"summary_text","text":"First."},{"type":"summary_text","text":"Second."}],"content":[{"type":"reasoning_text","text":"Hm."}]}`,
			`{"type":"code_interpreter_call","id":"ci_1","status":"completed","code":"print(\"a\")\n","outputs":[{"type":"logs","logs":"a"}]}`,
			`{"type":"mcp_call","id":"mcp_1","server_label":"wiki","name":"ask","arguments":"{\"q\":1}","output":"42"}`,
			`{"type":"image_generation_call","id":"ig_1","status":"completed","result":"iVBORw0KGgoAAAAN"}`,
			`{"type":"function_call","id":"fc_1","call_id":"call_1","name":"now","arguments":"{\"zone\":\"CET\"}"}`,
			`{"type":"message","id":"msg_1","phase":"final_answer","content":[{"type":"refusal","refusal":"I cannot."}]}`,
		}
		compareStream(t, "data: "+strings.Join([]string{
			`{"type":"response.created","response":{"id":"resp_1","status":"in_progress"}}`,
			`{"type":"response.output_item.added","item":{"type":"reasoning","id":"rs_1","summary":[]}}`,
			`{"type":"response.reasoning_summary_text.delta","item_id":"rs_1","summary_index":0,"delta":"Fir"}`,
			`{"type":"response.reasoning_summary_text.delta","item_id":"rs_1","summary_index":0,"delta":"st."}`,
			`{"type":"response.reasoning_summary_text.delta","item_id":"rs_1","summary_index":1,"delta":"Second."}`,
			`{"type":"response.reasoning_text.delta","item_id":"rs_1","content_index":0,"delta":"Hm."}`,
			`{"type":"response.output_item.done","item":` + items[0] + `}`,
			`{"type":"response.output_item.added","item":{"type":"code_interpreter_call","id":"ci_1","status":"in_progress","code":"","outputs":[]}}`,
			`{"type":"response.code_interpreter_call_code.delta","item_id":"ci_1","delta":"print("}`,
			`{"type":"response.code_interpreter_call_code.delta","item_id":"ci_1","delta":"\"a\")\n"}`,
			`{"type":"response.output_item.done","item":` + items[1] + `}`,
			`{"type":"response.output_item.added","item":{"type":"mcp_call","id":"mcp_1","server_label":"wiki","name":"ask","arguments":""}}`,
			`{"type":"response.mcp_call_arguments.delta","item_id":"mcp_1","delta":"{\"q\":"}`,
			`{"type":"response.mcp_call_arguments.delta","item_id":"mcp_1","delta":"1}"}`,
			`{"type":"response.output_item.done","item":` + items[2] + `}`,
			`{"type":"response.output_item.added","item":{"type":"image_generation_call","id":"ig_1","status":"in_progress","result":null}}`,
			`{"type":"response.output_item.done","item":` + items[3] + `}`,
			`{"type":"response.output_item.added","item":{"type":"function_call","id":"fc_1","call_id":"call_1","name":"now","arguments":""}}`,
			`{"type":"response.function_call_arguments.delta","item_id":"fc_1","delta":"{\"zone\":"}`,
			`{"type":"response.output_item.done","item":` + items[4] + `}`,
			`{"type":"response.output_item.added","item":{"type":"message","id":"msg_1","phase":"final_answer","content":[]}}`,
			`{"type":"response.refusal.delta","item_id":"msg_1","content_index":0,"delta":"I "}`,
			`{"type":"response.refusal.delta","item_id":"msg_1","content_index":0,"delta":"cannot."}`,
			`{"type":"response.output_item.done","item":` + items[5] + `}`,
			`{"type":"response.completed","response":` + whole(strings.Join(items, ",")) + `}`,
		}, "\n\ndata: "))
	})
	t.Run("preview of an image", func(t *testing.T) {
		item := `{"type":"image_generation_call","id":"ig_1","status":"completed","result":"iVBORw0KGgoAAAAN"}`
		c := serve(t, func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			for _, event := range []string{
				`{"type":"response.output_item.added","item":{"type":"image_generation_call","id":"ig_1","status":"in_progress"}}`,
				`{"type":"response.image_generation_call.partial_image","item_id":"ig_1","partial_image_index":0,"partial_image_b64":"iVBORw0KGgo="}`,
				`{"type":"response.output_item.done","item":` + item + `}`,
				`{"type":"response.completed","response":` + whole(item) + `}`,
			} {
				fmt.Fprintf(w, "data: %s\n\n", event)
			}
		})
		var sizes []int
		for ev, err := range c.Responses("gpt-5").Stream(t.Context(), &llm.Prompt{Messages: llm.History{llm.UserText("Draw.")}}) {
			if err != nil {
				t.Fatal(err)
			}
			var part llm.ResponsePart
			switch ev := ev.(type) {
			case *llm.PartStart:
				part = ev.Part
			case *llm.PartEnd:
				part = ev.Part
			}
			if f, ok := part.(*llm.FilePart); ok {
				sizes = append(sizes, len(f.File.Data))
			}
		}
		if !slices.Equal(sizes, []int{8, 12}) {
			t.Error(sizes)
		}
	})
}

// encrypted matches what OpenAI encrypts anew for the last event.
var encrypted = regexp.MustCompile(`"signature":"[^"]*"`)

func compareStream(t *testing.T, events string) {
	m := Client{}.Responses("gpt-5").(*responses)
	deltas := map[int]string{}
	streamed := m.reader(func(ev llm.StreamEvent, err error) bool {
		if d, ok := ev.(*llm.PartDelta); ok {
			deltas[d.Index] += d.Text + d.Args + d.Thinking
		}
		return err == nil
	})
	var last struct {
		Response apiResponse `json:"response"`
	}
	for _, event := range strings.Split(strings.TrimSpace(events), "\n\n") {
		_, data, _ := strings.Cut(event, "data: ")
		streamed.event([]byte(data))
		if err := jsonx.Unmarshal([]byte(data), &last); err != nil {
			t.Fatal(err)
		}
	}
	r, err := m.parse(&last.Response)
	if err != nil || !streamed.finished {
		t.Fatal(err, streamed.finished)
	}
	got, want := string(jsonx.MustMarshal(streamed.a.Response.Parts)), string(jsonx.MustMarshal(r.Parts))
	if encrypted.ReplaceAllString(got, "") != encrypted.ReplaceAllString(want, "") {
		t.Errorf("got  %s\nwant %s", got, want)
	}
	for i, p := range r.Parts {
		var text string
		switch p := p.(type) {
		case *llm.TextPart:
			text = p.Text
		case *llm.ThinkingPart:
			text = p.Text
		case *llm.ToolCallPart:
			text = p.Args
		case *llm.NativeCallPart:
			text = p.Args
		}
		if deltas[i] != text {
			t.Errorf("part %d was streamed as %q, not %q", i, deltas[i], text)
		}
	}
}

// TestResponsesItems reads items of which there are no recordings, and sends
// them back.
func TestResponsesItems(t *testing.T) {
	for name, test := range map[string]struct {
		items string
		want  string // the parts in short
		back  string // empty if the same as items
	}{
		"refusal": {
			`{"content":[{"refusal":"No.","type":"refusal"}],"id":"msg_1","role":"assistant","status":"completed","type":"message"}`,
			`text No.`, ``,
		},
		"shell": {
			`{"action":{"commands":["ls"]},"call_id":"call_1","id":"sh_1","status":"completed","type":"shell_call"},` +
				`{"call_id":"call_1","id":"sho_1","output":[{"outcome":{"exit_code":1,"type":"exit"},"stderr":"","stdout":"a.txt"}],"type":"shell_call_output"}`,
			`call_1 shell({"commands":["ls"]}); call_1 = [{"outcome":{"exit_code":1,"type":"exit"},"stderr":"","stdout":"a.txt"}]`, ``,
		},
		"code with an image": {
			`{"code":"plot(\"x\")","container_id":"cntr_1","id":"ci_1","outputs":[{"logs":"done","type":"logs"},{"type":"image","url":"data:image/png;base64,iVBORw0KGgo="}],"status":"completed","type":"code_interpreter_call"}`,
			`ci_1 code_execution({"code":"plot(\"x\")"}); ci_1 = [{"logs":"done","type":"logs"}]; file image/png`,
			`{"code":"plot(\"x\")","container_id":"cntr_1","id":"ci_1","outputs":[{"logs":"done","type":"logs"}],"status":"completed","type":"code_interpreter_call"}`,
		},
		"failed MCP call": {
			`{"arguments":"","error":{"message":"No such tool","type":"mcp_protocol_error"},"id":"mcp_1","name":"ask","output":null,"server_label":"wiki","type":"mcp_call"}`,
			`mcp_1 mcp({"server":"wiki","tool":"ask","arguments":{}}); mcp_1 failed = {"message":"No such tool","type":"mcp_protocol_error"}`,
			`{"arguments":"","error":{"message":"No such tool","type":"mcp_protocol_error"},"id":"mcp_1","name":"ask","server_label":"wiki","type":"mcp_call"}`,
		},
		"image": {
			`{"action":"generate","id":"ig_1","result":"iVBORw0KGgo=","revised_prompt":"a dog","status":"completed","type":"image_generation_call"}`,
			`ig_1 image_generation({}); ig_1 = {"action":"generate","revised_prompt":"a dog","status":"completed"}; file image/png`,
			`{"id":"ig_1","type":"image_generation_call"}`,
		},
		"items without IDs": {
			`{"content":[{"text":"One","type":"output_text"}],"role":"assistant","type":"message"},{"content":[{"text":"Two","type":"output_text"}],"role":"assistant","type":"message"}`,
			`text One; text Two`, `{"content":"One","role":"assistant"},{"content":"Two","role":"assistant"}`,
		},
		"unknown item": {`{"id":"tp_1","to":"Oslo","type":"teleport_call"}`, `tp_1 teleport({})`, ``},
		"compaction by the server": {
			`{"content":[{"annotations":[],"text":"Before","type":"output_text"}],"id":"msg_1","role":"assistant","status":"completed","type":"message"},` +
				`{"encrypted_content":"abc","id":"cmp_1","type":"compaction"},` +
				`{"arguments":"{}","call_id":"call_1","id":"fc_1","name":"now","type":"function_call"}`,
			`text Before; compaction abc; call_1 now({})`,
			`{"encrypted_content":"abc","id":"cmp_1","type":"compaction"},{"arguments":"{}","call_id":"call_1","id":"fc_1","name":"now","type":"function_call"}`,
		},
	} {
		t.Run(name, func(t *testing.T) {
			r, err := received(t, "gpt-5", whole(test.items))
			if err != nil {
				t.Fatal(err)
			}
			var got []string
			for _, p := range r.Parts {
				switch p := p.(type) {
				case *llm.TextPart:
					got = append(got, "text "+p.Text)
				case *llm.ToolCallPart:
					got = append(got, fmt.Sprintf("%s %s(%s)", p.CallID, p.Tool, p.Args))
				case *llm.NativeCallPart:
					got = append(got, fmt.Sprintf("%s %s(%s)", p.CallID, p.Tool, p.Args))
				case *llm.NativeResultPart:
					failed := ""
					if p.Outcome == llm.Failed {
						failed = " failed"
					}
					got = append(got, fmt.Sprintf("%s%s = %s", p.CallID, failed, jsonx.MustMarshal(p.Result)))
				case *llm.FilePart:
					got = append(got, "file "+p.File.MediaType)
				case *llm.CompactionPart:
					got = append(got, "compaction "+p.Encrypted)
				}
			}
			if got := strings.Join(got, "; "); got != test.want {
				t.Errorf("got  %s\nwant %s", got, test.want)
			}
			back := string(jsonx.MustMarshal(Client{}.Responses("gpt-5").(*responses).output(r)))
			if want := "[" + cmp.Or(test.back, test.items) + "]"; back != want {
				t.Errorf("sent %s\nnot  %s", back, want)
			}
		})
	}
}

func TestResponsesFailures(t *testing.T) {
	message := `{"type":"message","id":"msg_1","content":[{"type":"output_text","text":"Half"}]}`
	for name, test := range map[string]struct {
		body   string
		reason llm.FinishReason
		err    error
	}{
		"cut off":  {`{"id":"r","status":"incomplete","incomplete_details":{"reason":"max_output_tokens"},"output":[` + message + `]}`, llm.FinishLength, nil},
		"filtered": {`{"id":"r","status":"incomplete","incomplete_details":{"reason":"content_filter"},"output":[]}`, llm.FinishContentFilter, nil},
		"refused":  {whole(`{"type":"message","id":"msg_1","content":[{"type":"refusal","refusal":"No."}]}`), llm.FinishContentFilter, nil},
		"server":   {`{"id":"r","status":"failed","error":{"code":"server_error","message":"Oops"},"output":[]}`, "", llm.ErrOverloaded},
		"limit":    {`{"id":"r","status":"failed","error":{"code":"rate_limit_exceeded","message":"Slow down"},"output":[]}`, "", llm.ErrRateLimited},
		"too long": {`{"id":"r","status":"failed","error":{"code":"context_length_exceeded","message":"Too long"},"output":[]}`, "", llm.ErrContextTooLong},
		"image":    {`{"id":"r","status":"failed","error":{"code":"invalid_image","message":"What is this?"},"output":[]}`, "", llm.ErrInvalidRequest},
		"canceled": {`{"id":"r","status":"cancelled","error":null,"output":[]}`, "", llm.ErrInvalidRequest},
	} {
		t.Run(name, func(t *testing.T) {
			r, err := received(t, "gpt-5", test.body)
			if !errors.Is(err, test.err) || test.err == nil && (err != nil || r.FinishReason != test.reason) {
				t.Errorf("%+v %v", r, err)
			}
		})
	}
	t.Run("event", func(t *testing.T) {
		c := serve(t, func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			fmt.Fprint(w, "data: {\"type\":\"error\",\"code\":\"rate_limit_exceeded\",\"message\":\"Slow down\",\"param\":null,\"sequence_number\":3}\n\n")
		})
		_, err := llm.Collect(c.Responses("gpt-5").Stream(t.Context(), &llm.Prompt{Messages: llm.History{llm.UserText("Hello")}}))
		if e, ok := errors.AsType[*llm.APIError](err); !ok || !errors.Is(err, llm.ErrRateLimited) || e.Message != "Slow down" {
			t.Error(err)
		}
	})
	t.Run("lost connection", func(t *testing.T) {
		c := serve(t, func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			fmt.Fprint(w, "data: {\"type\":\"response.created\",\"sequence_number\":0,\"response\":{\"id\":\"resp_1\",\"status\":\"in_progress\"}}\n\n")
		})
		_, err := llm.Collect(c.Responses("gpt-5").Stream(t.Context(), &llm.Prompt{Messages: llm.History{llm.UserText("Hello")}}))
		if !errors.Is(err, llm.ErrBadResponse) {
			t.Error(err)
		}
	})
}

// TestBackground plays a background response of which the stream breaks twice.
func TestBackground(t *testing.T) {
	event := func(n int, kind, rest string) string {
		return fmt.Sprintf("event: %s\ndata: {\"type\":%q,\"sequence_number\":%d%s}\n\n", kind, kind, n, rest)
	}
	done := `{"id":"resp_1","status":"completed","background":true,"output":[{"type":"message","id":"msg_1","content":[{"type":"output_text","text":"One, two."}]}]}`
	events := []string{
		event(0, "response.created", `,"response":{"id":"resp_1","status":"queued","background":true}`),
		event(1, "response.output_item.added", `,"item":{"type":"message","id":"msg_1"}`),
		event(2, "response.output_text.delta", `,"item_id":"msg_1","delta":"One, "`),
		event(3, "response.output_text.delta", `,"item_id":"msg_1","delta":"two."`),
		event(4, "response.completed", `,"response":`+done),
	}
	var log []string
	client := func(t *testing.T, status string) llm.Model {
		log = nil
		polls := 0
		return serve(t, func(w http.ResponseWriter, r *http.Request) {
			log = append(log, r.Method+" "+r.URL.String())
			body, _ := io.ReadAll(r.Body)
			streaming := strings.Contains(string(body), `"stream":true`) || r.URL.Query().Has("stream")
			if streaming {
				w.Header().Set("Content-Type", "text/event-stream")
			}
			polls++
			switch {
			case strings.HasSuffix(r.URL.Path, "/cancel"):
				fmt.Fprint(w, `{}`)
			case !streaming && polls < 3:
				fmt.Fprintf(w, `{"id":"resp_1","status":%q,"background":true}`, status)
			case !streaming && polls == 3:
				w.WriteHeader(503)
			case !streaming:
				fmt.Fprint(w, done)
			case r.Method == "POST":
				fmt.Fprint(w, strings.Join(events[:3], ""))
			case polls == 2:
				fmt.Fprint(w, events[3])
			default:
				fmt.Fprint(w, events[4])
			}
		}).Responses("gpt-4o")
	}
	p := &llm.Prompt{
		Messages: llm.History{llm.UserText("Count.")},
		Settings: llm.Settings{Extra: []llm.ProviderOptions{&Options{Background: true, PollEvery: time.Millisecond}}},
	}

	t.Run("resumed stream", func(t *testing.T) {
		m := client(t, "queued")
		var text string
		var last *llm.Response
		for ev, err := range m.Stream(t.Context(), p) {
			switch ev := ev.(type) {
			case *llm.PartDelta:
				text += ev.Text
			case *llm.Finished:
				last = ev.Response
			}
			if err != nil {
				t.Fatal(err)
			}
		}
		if text != "One, two." || last.Text() != text {
			t.Errorf("%q %+v", text, last)
		}
		want := "POST /responses|GET /responses/resp_1?starting_after=2&stream=true|GET /responses/resp_1?starting_after=3&stream=true"
		if got := strings.Join(log, "|"); got != want {
			t.Error(got)
		}
	})
	t.Run("polling", func(t *testing.T) {
		r, err := client(t, "in_progress").Generate(t.Context(), p)
		if err != nil || r.Text() != "One, two." || r.Details["background"] != true {
			t.Error(r, err)
		}
		if got, want := strings.Join(log, "|"), "POST /responses|GET /responses/resp_1|GET /responses/resp_1|GET /responses/resp_1"; got != want {
			t.Error(got)
		}
	})
	t.Run("suspended response", func(t *testing.T) {
		m := client(t, "in_progress")
		q := *p
		q.Messages = append(q.Messages, &llm.Response{ID: "resp_1", Provider: "openai", State: llm.Suspended})
		r, err := llm.Collect(m.Stream(t.Context(), &q))
		if err != nil || r.Text() != "One, two." || strings.Contains(strings.Join(log, "|"), "POST") {
			t.Error(r, err, log)
		}
	})
	t.Run("abandoned", func(t *testing.T) {
		m := client(t, "in_progress")
		for range m.Stream(t.Context(), p) {
			break
		}
		if got := strings.Join(log, "|"); got != "POST /responses|POST /responses/resp_1/cancel" {
			t.Error(got)
		}
		m = client(t, "in_progress")
		ctx, cancel := context.WithTimeoutCause(t.Context(), 50*time.Millisecond, errors.New("enough"))
		defer cancel()
		slow := *p
		slow.Settings.Extra = []llm.ProviderOptions{&Options{Background: true, PollEvery: time.Hour}}
		if _, err := m.Generate(ctx, &slow); err == nil || err.Error() != "enough" {
			t.Error(err)
		}
		if got := strings.Join(log, "|"); got != "POST /responses|POST /responses/resp_1/cancel" {
			t.Error(got)
		}
	})
}

// recorded returns the exchanges of a recording that is not played.
func recorded(t *testing.T, name string) []replay.Exchange {
	data, err := os.ReadFile(filepath.Join("testdata", name+".json"))
	if err != nil {
		t.Fatal(err)
	}
	var tape replay.Tape
	if err := jsonx.Unmarshal(data, &tape); err != nil {
		t.Fatal(err)
	}
	return tape.Exchanges
}

func requestJSON(t *testing.T, model string, p *llm.Prompt) (map[string]any, error) {
	t.Helper()
	b, err := Client{}.Responses(model).(*responses).body(t.Context(), p, false)
	if err != nil {
		return nil, err
	}
	var out map[string]any
	if err := jsonx.Unmarshal(jsonx.MustMarshal(b), &out); err != nil {
		t.Fatal(err)
	}
	return out, nil
}

// TestResponsesHistory checks what is sent of earlier responses.
func TestResponsesHistory(t *testing.T) {
	origin := func(id string) llm.Origin { return llm.Origin{ID: id, Provider: "openai"} }
	response := func(change func(*llm.Response)) llm.History {
		r := &llm.Response{Provider: "openai", ID: "resp_1", Time: time.Now(), Parts: []llm.ResponsePart{
			&llm.ThinkingPart{Text: "Hm.", Signature: "sig", Origin: origin("rs_1")},
			&llm.ThinkingPart{Text: "Well.", Origin: origin("rs_1")},
			&llm.TextPart{Text: "Let me see.", Origin: llm.Origin{ID: "msg_1", Provider: "openai", Details: map[string]any{"phase": "commentary"}}},
			&llm.ToolCallPart{Tool: "now", CallID: "call_1", Origin: origin("fc_1")},
		}}
		if change != nil {
			change(r)
		}
		return llm.History{r, &llm.Request{Parts: []llm.RequestPart{&llm.ToolResultPart{Tool: "now", CallID: "call_1", Text: "noon"}}}}
	}
	const (
		thought = `{"encrypted_content":"sig","id":"rs_1","summary":[{"text":"Hm.","type":"summary_text"},{"text":"Well.","type":"summary_text"}],"type":"reasoning"},`
		message = `{"content":[{"annotations":[],"text":"Let me see.","type":"output_text"}],"id":"msg_1","phase":"commentary","role":"assistant","status":"completed","type":"message"},`
		result  = `{"call_id":"call_1","output":"noon","type":"function_call_output"}`
		noIDs   = `{"content":"Let me see.","phase":"commentary","role":"assistant"},{"arguments":"{}","call_id":"call_1","name":"now","type":"function_call"},` + result
		plain   = `{"content":"Let me see.","role":"assistant"},{"arguments":"{}","call_id":"call_1","name":"now","type":"function_call"},` + result
		call    = `{"arguments":"{}","call_id":"call_1","id":"fc_1","name":"now","type":"function_call"},`
	)
	byID := func(age time.Duration) func(*llm.Response) {
		return func(r *llm.Response) {
			r.Time, r.Details = time.Now().Add(-age), map[string]any{"background": true}
			r.Parts = r.Parts[1:]
		}
	}
	for _, test := range []struct {
		name, model string
		change      func(*llm.Response)
		want        string
	}{
		{"complete", "gpt-5.6", nil, thought + message + call + result},
		{"interrupted", "gpt-5.6", func(r *llm.Response) { r.State = llm.Interrupted }, noIDs},
		{"model that does not reason", "gpt-4.1", nil, plain},
		{"other provider", "gpt-5.6", func(r *llm.Response) {
			r.Provider = "anthropic"
			r.Parts = []llm.ResponsePart{
				&llm.ThinkingPart{Text: "Hm.", Signature: "sig", Origin: llm.Origin{Provider: "anthropic"}},
				&llm.NativeCallPart{Tool: native.KindWebSearch, CallID: "x", Args: "{}", Origin: llm.Origin{Provider: "anthropic", Details: map[string]any{"item": map[string]any{"type": "x"}}}},
				&llm.TextPart{Text: "Let me see.", Origin: llm.Origin{Provider: "anthropic"}},
				&llm.ToolCallPart{Tool: "now", CallID: "call_1", Origin: llm.Origin{ID: "toolu_1", Provider: "anthropic"}},
			}
		}, plain},
		{"reasoning known to OpenAI", "gpt-5.6", byID(time.Minute), `{"id":"rs_1","summary":[{"text":"Well.","type":"summary_text"}],"type":"reasoning"},` + message + call + result},
		{"reasoning OpenAI has forgotten", "gpt-5.6", byID(time.Hour), noIDs},
	} {
		t.Run(test.name, func(t *testing.T) {
			b, err := requestJSON(t, test.model, &llm.Prompt{Messages: response(test.change)})
			if err != nil {
				t.Fatal(err)
			}
			if got := string(jsonx.MustMarshal(b["input"])); got != "["+test.want+"]" {
				t.Errorf("got  %s\nwant [%s]", got, test.want)
			}
		})
	}
}

// TestResponsesState checks which messages are left to OpenAI's memory.
func TestResponsesState(t *testing.T) {
	answer := func(id string, details map[string]any) *llm.Response {
		return &llm.Response{Provider: "openai", ID: id, Details: details, Parts: []llm.ResponsePart{&llm.TextPart{Text: id}}}
	}
	history := func(responses ...*llm.Response) llm.History {
		h := llm.History{llm.UserText("first")}
		for i, r := range responses {
			h = append(h, r, llm.UserText(fmt.Sprint("question ", i)))
		}
		return h
	}
	in := func(conversation string) map[string]any { return map[string]any{"conversation_id": conversation} }
	unstored := map[string]any{"store": false}
	for _, test := range []struct {
		name     string
		options  Options
		history  llm.History
		previous any
		want     string // the contents of the input
	}{
		{"auto", Options{PreviousResponse: "auto"}, history(answer("a", nil), answer("b", nil)), "b", "question 1"},
		{"auto at the start", Options{PreviousResponse: "auto"}, history(), nil, "first"},
		{"auto without storage", Options{PreviousResponse: "auto"}, history(answer("a", nil), answer("b", unstored)), "a", "question 0, b, question 1"},
		{"auto after a compaction", Options{PreviousResponse: "auto"}, history(answer("a", map[string]any{"compaction": true})), nil, "first, a, question 0"},
		{"given and in the history", Options{PreviousResponse: "a"}, history(answer("a", nil), answer("b", nil)), "a", "question 0, b, question 1"},
		{"given and continued", Options{PreviousResponse: "a"}, history(answer("a", nil), answer("b", map[string]any{"previous_response_id": "a"})), "b", "question 1"},
		{"given and not in the history", Options{PreviousResponse: "z"}, history(), "z", "first"},
		{"conversation", Options{Conversation: "c"}, history(answer("a", in("c")), answer("b", in("d"))), nil, "question 0, b, question 1"},
	} {
		t.Run(test.name, func(t *testing.T) {
			b, err := requestJSON(t, "gpt-4.1", &llm.Prompt{Messages: test.history, Settings: llm.Settings{Extra: []llm.ProviderOptions{&test.options}}})
			if err != nil {
				t.Fatal(err)
			}
			var got []string
			for _, item := range b["input"].([]any) {
				got = append(got, item.(map[string]any)["content"].(string))
			}
			if strings.Join(got, ", ") != test.want || b["previous_response_id"] != test.previous || b["conversation"] != nil && b["conversation"] != test.options.Conversation {
				t.Errorf("%s after %v, not %s after %v", got, b["previous_response_id"], test.want, test.previous)
			}
		})
	}
}

func TestResponsesFiles(t *testing.T) {
	pdf := llm.Data([]byte("%PDF-1.7"), "application/pdf")
	named := *pdf
	named.Name = "report.pdf"
	image := llm.FileURL("https://example.com/a.png")
	image.Extra = map[string]any{"detail": "low"}
	wav := llm.Data([]byte("RIFF"), "audio/wav")
	for _, test := range []struct {
		name, model string
		file        *llm.File
		want        string // empty if it is refused
	}{
		{"PDF", "gpt-5", pdf, `{"file_data":"data:application/pdf;base64,JVBERi0xLjc=","filename":"filename.pdf","type":"input_file"}`},
		{"PDF with a name", "gpt-5", &named, `{"file_data":"data:application/pdf;base64,JVBERi0xLjc=","filename":"report.pdf","type":"input_file"}`},
		{"PDF by URL", "gpt-5", llm.FileURL("https://example.com/a.pdf"), `{"file_url":"https://example.com/a.pdf","type":"input_file"}`},
		{"image by URL", "gpt-5", image, `{"detail":"low","image_url":"https://example.com/a.png","type":"input_image"}`},
		{"uploaded file", "gpt-5", llm.Upload("openai", "file-1"), `{"file_id":"file-1","type":"input_file"}`},
		{"audio", "gpt-6.3-astra", wav, `{"audio_url":"data:audio/wav;base64,UklGRg==","type":"input_audio"}`},
		{"audio for a deaf model", "gpt-5", wav, ""},
		{"video", "gpt-6.3-astra", llm.Data([]byte("x"), "video/mp4"), ""},
		{"file of another provider", "gpt-5", llm.Upload("google", "files/1"), ""},
	} {
		t.Run(test.name, func(t *testing.T) {
			user := &llm.UserPart{Content: []llm.Content{test.file}}
			result := &llm.ToolResultPart{Tool: "read", CallID: "call_1", Files: []*llm.File{test.file}}
			b, err := requestJSON(t, test.model, &llm.Prompt{Messages: llm.History{&llm.Request{Parts: []llm.RequestPart{result, user}}}})
			if test.want == "" {
				if err == nil {
					t.Error(b["input"])
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			want := fmt.Sprintf(`[{"call_id":"call_1","output":[%s],"type":"function_call_output"},{"content":[%[1]s],"role":"user"}]`, test.want)
			if got := string(jsonx.MustMarshal(b["input"])); got != want {
				t.Errorf("got  %s\nwant %s", got, want)
			}
		})
	}
}

func TestResponsesUnsupported(t *testing.T) {
	extra := func(o Options) llm.Settings { return llm.Settings{Extra: []llm.ProviderOptions{&o}} }
	for name, p := range map[string]llm.Prompt{
		"stop sequences":        {Settings: llm.Settings{Stop: []string{"END"}}},
		"two kinds of state":    {Settings: extra(Options{PreviousResponse: "auto", Conversation: "c"})},
		"web fetch":             {NativeTools: []llm.NativeTool{&native.WebFetch{}}},
		"search strategy":       {NativeTools: []llm.NativeTool{&native.ToolSearch{Strategy: "bm25"}}},
		"odd aspect ratio":      {NativeTools: []llm.NativeTool{&native.ImageGeneration{AspectRatio: "16:9"}}},
		"domains of containers": {NativeTools: []llm.NativeTool{&native.Shell{Container: "cntr_1", AllowedDomains: []string{"example.com"}}}},
		"files of containers":   {NativeTools: []llm.NativeTool{&native.CodeExecution{Container: "cntr_1", Files: []*llm.File{llm.Upload("openai", "file-1")}}}},
	} {
		if _, err := requestJSON(t, "gpt-5.6", &p); !errors.Is(err, llm.ErrUnsupported) {
			t.Errorf("%s: %v", name, err)
		}
	}
}

// TestResponsesRequest checks parameters no recording has.
func TestResponsesRequest(t *testing.T) {
	name := func(n string) llm.ToolSpec { return llm.ToolSpec{Name: n} }
	for _, test := range []struct {
		name, model string
		prompt      llm.Prompt
		want        map[string]string // JSON of fields
	}{
		{"options", "gpt-5.6", llm.Prompt{Settings: llm.Settings{
			MaxTokens: 100, ServiceTier: "flex", Temperature: new(0.5), Thinking: llm.EffortHigh,
			Extra: []llm.ProviderOptions{&Options{
				User: "u", SafetyIdentifier: "s", Store: new(false), Metadata: map[string]string{"k": "v"}, Verbosity: "low", Truncation: "auto",
				CompactAt: 5000, ReasoningSummary: "auto", ReasoningContext: "current_turn", PromptCacheKey: "key", Include: []string{"file_search_call.results"},
			}},
		}}, map[string]string{
			"max_output_tokens": `100`, "service_tier": `"flex"`, "temperature": `null`, "user": `"u"`, "safety_identifier": `"s"`, "store": `false`,
			"metadata": `{"k":"v"}`, "text": `{"verbosity":"low"}`, "truncation": `"auto"`, "prompt_cache_key": `"key"`,
			"context_management": `[{"compact_threshold":5000,"type":"compaction"}]`, "reasoning": `{"context":"current_turn","effort":"high","summary":"auto"}`,
			"include": `["reasoning.encrypted_content","file_search_call.results"]`,
		}},
		{"probabilities", "gpt-4.1", llm.Prompt{Settings: llm.Settings{Temperature: new(0.0), Extra: []llm.ProviderOptions{&Options{TopLogprobs: 3}}}}, map[string]string{
			"temperature": `0`, "top_logprobs": `3`, "include": `["message.output_text.logprobs"]`,
		}},
		{"choice of one tool", "gpt-5", llm.Prompt{Tools: []llm.ToolSpec{name("a"), name("b")}, ToolChoice: llm.ToolChoice{Mode: llm.ChooseRequired, Names: []string{"b"}}}, map[string]string{
			"tool_choice": `{"name":"b","type":"function"}`,
		}},
		{"choice of some tools", "gpt-5", llm.Prompt{Tools: []llm.ToolSpec{name("a"), name("b")}, ToolChoice: llm.ToolChoice{Mode: llm.ChooseAuto, Names: []string{"b"}}}, map[string]string{
			"tool_choice": `{"mode":"auto","tools":[{"name":"b","type":"function"}],"type":"allowed_tools"}`,
		}},
		{"native tools", "gpt-5.6", llm.Prompt{NativeTools: []llm.NativeTool{
			&native.WebSearch{ContextSize: "low", AllowedDomains: []string{"example.com"}, Location: &native.Location{Country: "NO"}, CachedOnly: true},
			&native.Shell{AllowedDomains: []string{"example.com"}}, &native.Shell{},
			&native.CodeExecution{Files: []*llm.File{llm.Upload("openai", "file-1")}, Memory: "4g"},
			&native.MCP{Name: "mail", Connector: "connector_gmail", Token: "secret"},
		}}, map[string]string{"tools": `[{"external_web_access":false,"filters":{"allowed_domains":["example.com"]},"search_context_size":"low","type":"web_search","user_location":{"country":"NO","type":"approximate"}},` +
			`{"environment":{"network_policy":{"allowed_domains":["example.com"],"type":"allowlist"},"type":"container_auto"},"type":"shell"},` +
			`{"environment":{"network_policy":{"type":"disabled"},"type":"container_auto"},"type":"shell"},` +
			`{"container":{"file_ids":["file-1"],"memory_limit":"4g","type":"auto"},"type":"code_interpreter"},` +
			`{"authorization":"secret","connector_id":"connector_gmail","require_approval":"never","server_label":"mail","type":"mcp"}]`,
		}},
		{"short cache with dynamic instructions", "gpt-5.6", llm.Prompt{
			Instructions: []llm.Instruction{{Text: "Be kind."}, {Text: "It is noon.", Dynamic: true}}, Messages: llm.History{llm.UserText("Hi")}, Settings: llm.Settings{Cache: llm.CacheShort},
		}, map[string]string{
			"prompt_cache_options": `{"mode":"implicit","ttl":"30m"}`, "instructions": `null`,
			"input": `[{"content":[{"prompt_cache_breakpoint":{"mode":"explicit"},"text":"Be kind.","type":"input_text"}],"role":"system"},{"content":"It is noon.","role":"system"},{"content":"Hi","role":"user"}]`,
		}},
		{"nothing but instructions", "gpt-4.1", llm.Prompt{Instructions: []llm.Instruction{{Text: "Say hi."}}}, map[string]string{"instructions": `"Say hi."`, "input": `[{"content":"","role":"user"}]`}},
	} {
		t.Run(test.name, func(t *testing.T) {
			b, err := requestJSON(t, test.model, &test.prompt)
			if err != nil {
				t.Fatal(err)
			}
			for k, want := range test.want {
				if got := string(jsonx.MustMarshal(b[k])); got != want {
					t.Errorf("%s:\ngot  %s\nwant %s", k, got, want)
				}
			}
		})
	}
}
