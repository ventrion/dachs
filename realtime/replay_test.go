package realtime_test

import (
	"bufio"
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"maps"
	"net/http"
	"net/http/httptest"
	"os"
	"path"
	"reflect"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/coder/websocket"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/jsonschema"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/realtime"
	"github.com/ventrion/dachs/tool"
)

type object = map[string]any

// message is a line of a recording.
type message struct {
	Sent     object `json:"sent"`
	Received object `json:"received"`
	Closed   *struct {
		Code   int    `json:"code"`
		Reason string `json:"reason"`
	} `json:"closed"`
}

// patience is long, because a race detector that also counts statements makes
// the conversion of audio two hundred times slower.
const patience = 20 * time.Second

// tape is a server that plays the part of a provider in a recorded
// conversation. The recordings in testdata were made by the Pydantic AI project
// (MIT license, see testdata/LICENSE) and converted with convert.py.
type tape struct {
	t   *testing.T
	url string

	requests []*http.Request

	mu    sync.Mutex
	lines []message
	next  int
	at    atomic.Int64 // like next
	begun atomic.Int64 // tool calls
	sent  []object     // what was recorded and what was sent, in pairs
	got   []object
}

func load(t *testing.T, name string) *tape {
	t.Helper()
	data, err := os.ReadFile("testdata/" + name + ".jsonl")
	must(t, err)
	p := &tape{t: t}
	lines := bufio.NewScanner(bytes.NewReader(data))
	lines.Buffer(nil, 1<<20)
	for lines.Scan() {
		var m message
		must(t, jsonx.Unmarshal(lines.Bytes(), &m))
		p.lines = append(p.lines, m)
	}
	// The recorded client did not wait for the end of a response to run its tools.
	for i := 0; i+1 < len(p.lines); i++ {
		if item, _ := p.lines[i].Sent["item"].(object); item["type"] != "function_call_output" {
			continue
		}
		if n := p.lines[i+1].Received["type"]; n != nil && n != "conversation.item.added" && n != "conversation.item.created" {
			if end := slices.IndexFunc(p.lines[i:], func(m message) bool {
				return m.Received["type"] == "response.done" || m.Sent != nil && m.Sent["type"] == "response.create"
			}); end > 0 && p.lines[i+end].Received != nil {
				line := p.lines[i]
				copy(p.lines[i:i+end], p.lines[i+1:])
				p.lines[i+end] = line
				i--
			}
		}
	}
	// It also sent texts while the model spoke, which has cut it off or not.
	if name == "gemini_typed_during_tool" {
		text := p.lines[5]
		p.lines = slices.Insert(slices.Delete(p.lines, 5, 6), 68, text)
	}
	return p.serve()
}

// until forgets the lines after the n-th.
func (p *tape) until(n int) { p.lines = p.lines[:n] }

func (p *tape) serve() *tape {
	s := httptest.NewServer(http.HandlerFunc(p.play))
	p.t.Cleanup(func() {
		s.Close()
		if p.mu.Lock(); p.next < len(p.lines) {
			p.t.Errorf("the recording stopped at line %d: %.200s", p.next+1, jsonx.MustMarshal(p.lines[p.next]))
		}
		p.mu.Unlock()
	})
	p.url = s.URL
	return p
}

func (p *tape) play(w http.ResponseWriter, r *http.Request) {
	if r.Method == http.MethodPost {
		p.mu.Lock()
		defer p.mu.Unlock()
		p.requests = append(p.requests, r)
		return
	}
	ws, err := websocket.Accept(w, r, nil)
	if err != nil {
		p.t.Error(err)
		return
	}
	defer ws.CloseNow()
	p.mu.Lock()
	defer p.mu.Unlock()
	p.requests = append(p.requests, r)
	ws.SetReadLimit(-1)
	messages, heard := make(chan object, 1000), make(chan struct{})
	go func() {
		defer close(messages)
		once := sync.OnceFunc(func() { close(heard) })
		for {
			_, data, err := ws.Read(context.Background())
			if err != nil {
				return
			}
			var m object
			if err := jsonx.Unmarshal(data, &m); err != nil {
				p.t.Error(err)
			}
			if isAudio(m) {
				once()
			} else {
				messages <- m
			}
		}
	}()
	for ; p.next < len(p.lines); p.next++ {
		p.at.Store(int64(p.next))
		switch l := p.lines[p.next]; {
		case l.Closed != nil:
			ws.Close(websocket.StatusCode(l.Closed.Code), l.Closed.Reason)
			p.next++
			return
		case l.Received != nil:
			if err := ws.Write(context.Background(), websocket.MessageText, jsonx.MustMarshal(l.Received)); err != nil {
				return
			}
		case isAudio(l.Sent):
			select {
			case <-heard:
			case <-time.After(patience):
				p.t.Errorf("line %d: no audio was sent", p.next+1)
				return
			}
		default:
			select {
			case m, ok := <-messages:
				if !ok {
					return
				}
				p.sent, p.got = append(p.sent, l.Sent), append(p.got, m)
				time.Sleep(2 * time.Millisecond) // nobody is closer
			case <-time.After(patience):
				p.t.Errorf("line %d: not sent: %.300s", p.next+1, jsonx.MustMarshal(l.Sent))
				return
			}
		}
	}
	for m := range messages {
		p.t.Errorf("not in the recording: %.300s", jsonx.MustMarshal(m))
	}
}

func isAudio(m object) bool {
	if m["type"] == "input_audio_buffer.append" {
		return true
	}
	for _, k := range []string{"realtimeInput", "realtime_input"} {
		if i, ok := m[k].(object); ok && i["audio"] != nil {
			return true
		}
	}
	return false
}

// compare reports how the messages sent differ from the recorded ones, except
// at the given paths, in which * stands for anything between two slashes.
func (p *tape) compare(expected ...string) {
	p.t.Helper()
	p.mu.Lock()
	defer p.mu.Unlock()
	for i := range p.sent {
		recorded := cleaned(p.sent[i])
		kind, ok := recorded["type"].(string)
		if !ok {
			kind = "gemini"
		}
		for _, d := range differences(kind, recorded, cleaned(p.got[i])) {
			if !slices.ContainsFunc(expected, func(e string) bool {
				for at := d[0]; at != "."; at = path.Dir(at) {
					if ok, _ := path.Match(e, at); ok {
						return true
					}
				}
				return false
			}) {
				p.t.Errorf("message %d: %s: recorded %.200s, sent %.200s", i+1, d[0], d[1], d[2])
			}
		}
	}
}

// cleaned removes the names that the recorded client has given to things.
func cleaned(m object) object {
	data := jsonx.MustMarshal(m)
	m = nil
	jsonx.Unmarshal(data, &m)
	if m["type"] == nil {
		return camel(m).(object)
	}
	delete(m, "event_id")
	if i, ok := m["item"].(object); ok {
		delete(i, "id")
	}
	if r, ok := m["response"].(object); ok {
		if delete(r, "metadata"); len(r) == 0 {
			delete(m, "response")
		}
	}
	return m
}

// camel returns a message for Gemini with the usual names of the fields, for
// which there are two ways, as there are for data.
func camel(v any) any {
	switch v := v.(type) {
	case object:
		out := object{}
		for k, e := range v {
			if s, ok := e.(string); ok && k == "data" {
				e = strings.NewReplacer("-", "+", "_", "/").Replace(s)
			}
			words := strings.Split(k, "_")
			for i, w := range words[1:] {
				if w != "" {
					words[i+1] = strings.ToUpper(w[:1]) + w[1:]
				}
			}
			out[strings.Join(words, "")] = camel(e)
		}
		return out
	case []any:
		out := []any{}
		for _, e := range v {
			out = append(out, camel(e))
		}
		return out
	}
	return v
}

func differences(at string, a, b any) (out [][3]string) {
	x, xok := a.(object)
	y, yok := b.(object)
	if xok && yok {
		keys := map[string]bool{}
		for k := range x {
			keys[k] = true
		}
		for k := range y {
			keys[k] = true
		}
		for k := range keys {
			out = append(out, differences(at+"/"+k, x[k], y[k])...)
		}
		return out
	}
	l, lok := a.([]any)
	r, rok := b.([]any)
	if lok && rok && len(l) == len(r) {
		for i := range l {
			out = append(out, differences(fmt.Sprintf("%s/%d", at, i), l[i], r[i])...)
		}
		return out
	}
	if !reflect.DeepEqual(a, b) {
		out = append(out, [3]string{at, string(jsonx.MustMarshal(a)), string(jsonx.MustMarshal(b))})
	}
	return out
}

// session returns the first configuration that was sent.
func (p *tape) session() object {
	for _, l := range p.lines {
		if s, ok := l.Sent["session"].(object); ok {
			return s
		}
		if _, ok := l.Sent["setup"]; ok {
			var copied struct {
				Setup object `json:"setup"`
			}
			jsonx.Unmarshal(jsonx.MustMarshal(l.Sent), &copied)
			return copied.Setup
		}
	}
	return nil
}

// texts returns what the person has typed.
func (p *tape) texts() (out []llm.Content) {
	for _, l := range p.lines {
		i, _ := l.Sent["item"].(object)
		messages, key := []any{i}, "content"
		if c, ok := l.Sent["client_content"].(object); ok {
			messages, key = c["turns"].([]any), "parts"
		}
		for _, m := range messages {
			if m := m.(object); m["role"] == "user" {
				for _, c := range m[key].([]any) {
					if t, ok := c.(object)["text"].(string); ok {
						out = append(out, llm.Text(t))
					}
				}
			}
		}
	}
	return out
}

// image returns an image that was sent.
func (p *tape) image() *llm.File {
	for _, l := range p.lines {
		if m, ok := camel(l.Sent).(object); ok {
			if i, ok := m["realtimeInput"].(object); ok && i["video"] != nil {
				return imageOf(p.t, i["video"].(object))
			}
		}
	}
	return nil
}

func imageOf(t *testing.T, o object) *llm.File {
	data, err := base64.StdEncoding.DecodeString(o["data"].(string))
	must(t, err)
	return llm.Data(data, o["mimeType"].(string))
}

// result returns the recorded result of a call when the recorded tool did.
func (p *tape) result(id string) (any, error) {
	p.begun.Add(1)
	calls := map[any]bool{} // so far
	for i, l := range p.lines {
		if l.Received["type"] == "response.function_call_arguments.done" {
			calls[l.Received["call_id"]] = true
		}
		wait := func() {
			for (p.at.Load() < int64(i) || p.begun.Load() < int64(len(calls))) && p.t.Context().Err() == nil {
				time.Sleep(time.Millisecond)
			}
		}
		if i, _ := l.Sent["item"].(object); i["type"] == "function_call_output" && i["call_id"] == id {
			wait()
			return i["output"], nil
		}
		m, _ := camel(l.Sent).(object)
		if r, ok := m["toolResponse"].(object); ok {
			for _, f := range r["functionResponses"].([]any) {
				if f := f.(object); f["id"] == id {
					wait()
					out := tool.Result{Value: f["response"].(object)["output"]}
					if parts, ok := f["parts"].([]any); ok {
						out.Files = append(out.Files, imageOf(p.t, parts[0].(object)["inlineData"].(object)))
					}
					return out, nil
				}
			}
		}
	}
	return nil, errors.New("this call has no recorded result")
}

// agent returns an agent with the instructions and tools of the recording.
func (p *tape) agent(opts ...agent.Option) *agent.Agent[string] {
	s := p.session()
	if i, ok := s["instructions"].(string); ok && i != "" {
		opts = append(opts, agent.Instructions(i))
	}
	if i, ok := s["systemInstruction"].(object); ok {
		opts = append(opts, agent.Instructions(i["parts"].([]any)[0].(object)["text"].(string)))
	}
	list, _ := s["tools"].([]any)
	for _, t := range slices.Clone(list) {
		if f, ok := t.(object)["functionDeclarations"].([]any); ok {
			list = f
			for _, f := range f {
				f.(object)["type"], f.(object)["parameters"] = "function", fromOpenAPI(f.(object)["parameters"].(object))
			}
		}
	}
	for _, f := range list {
		f := f.(object)
		if f["type"] != "function" {
			continue
		}
		schema, err := jsonschema.Parse(jsonx.MustMarshal(f["parameters"]))
		must(p.t, err)
		name, description := f["name"].(string), ""
		if d, ok := f["description"].(string); ok {
			description = d
		}
		opts = append(opts, agent.Tools(tool.Raw(name, description, schema, func(ctx context.Context, _ jsontext.Value) (any, error) {
			return p.result(tool.CallFrom(ctx).ID)
		})))
	}
	return talker(opts...)
}

// fromOpenAPI undoes what is done to a schema for Gemini.
func fromOpenAPI(s object) object {
	out := maps.Clone(s)
	kind := strings.ToLower(s["type"].(string))
	out["type"] = kind
	if s["nullable"] == true {
		out["type"] = []string{kind, "null"}
		delete(out, "nullable")
	}
	if properties, ok := s["properties"].(object); ok {
		all := object{}
		for k, v := range properties {
			all[k] = fromOpenAPI(v.(object))
		}
		out["properties"] = all
	}
	return out
}

// seconds is a piece of silence, which the recorded service took for speech.
func seconds(n float64) []byte { return make([]byte, int(n*24000)*2) }

// watch follows the events of a session.
type watch struct {
	t      *testing.T
	mu     sync.Mutex
	change sync.Cond
	log    []string
	over   bool
}

func follow[O any](t *testing.T, s *realtime.Session[O]) *watch {
	w := &watch{t: t}
	w.change.L = &w.mu
	go func() {
		for ev := range s.Events() {
			line := ""
			switch ev := ev.(type) {
			case *realtime.Heard:
				line = "heard " + ev.Text
				if !ev.Final {
					line = "hearing " + ev.Text
				}
			case *realtime.Said:
				line = "said " + ev.Text
				if ev.Interrupted {
					line = "interrupted " + ev.Text
				}
			case *realtime.Trouble:
				line = "trouble " + ev.Err.Error()
			case *llm.PartDelta:
				line = "delta " + ev.Text
			case *agent.ToolFinished:
				line = "tool " + ev.Result.Tool
			case *realtime.Reconnected:
				line = "reconnected"
			case *llm.PartEnd:
				line = "end"
			default:
				line = ev.EventKind()
			}
			w.mu.Lock()
			w.log = append(w.log, line)
			w.change.Broadcast()
			w.mu.Unlock()
		}
		w.mu.Lock()
		w.over = true
		w.change.Broadcast()
		w.mu.Unlock()
	}()
	return w
}

// until waits for the n-th event whose description starts like this.
func (w *watch) until(n int, prefix string) {
	w.t.Helper()
	w.mu.Lock()
	defer w.mu.Unlock()
	timer := time.AfterFunc(patience, func() { w.mu.Lock(); w.over = true; w.change.Broadcast(); w.mu.Unlock() })
	defer timer.Stop()
	for {
		if len(w.all(prefix)) >= n {
			return
		}
		if w.over {
			w.t.Fatalf("event %q did not come %d times: %q", prefix, n, w.log)
		}
		w.change.Wait()
	}
}

// finish waits for the last event.
func (w *watch) finish() {
	w.mu.Lock()
	defer w.mu.Unlock()
	for !w.over {
		w.change.Wait()
	}
}

func (w *watch) all(prefix string) (out []string) {
	for _, l := range w.log {
		if strings.HasPrefix(l, prefix) {
			out = append(out, l)
		}
	}
	return out
}
