package realtime_test

import (
	"context"
	"encoding/base64"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"testing/synctest"
	"time"

	"github.com/coder/websocket"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/realtime"
	"github.com/ventrion/dachs/realtime/realtimetest"
)

// far is the other end of a line.
type far struct {
	*testing.T
	ws *websocket.Conn
}

func (f far) send(message string, args ...any) {
	f.Helper()
	must(f.T, f.ws.Write(f.Context(), websocket.MessageText, fmt.Appendf(nil, message, args...)))
}

// next returns the next message, which is an object or audio, or nil at the end.
func (f far) next() (object, []byte) {
	f.Helper()
	ctx, cancel := context.WithTimeout(f.Context(), 5*time.Second)
	defer cancel()
	kind, data, err := f.ws.Read(ctx)
	if websocket.CloseStatus(err) == websocket.StatusNormalClosure {
		return nil, nil
	}
	must(f.T, err)
	if kind == websocket.MessageBinary {
		return nil, data
	}
	var m object
	must(f.T, jsonx.Unmarshal(data, &m))
	return m, nil
}

// answered is what a call comes to.
type answered struct {
	joined  error
	result  *agent.Result[string]
	err     error
	line    *realtime.Line
	refused error
}

// call serves a line with a session with m and calls it. It has to be used in a
// bubble of package synctest.
func call(t *testing.T, m realtime.Model, accept func(http.ResponseWriter, *http.Request) (*realtime.Line, error), opts ...agent.Option) (far, func() answered) {
	done := make(chan answered, 1)
	server := httptest.NewTestServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var a answered
		defer func() { done <- a }()
		if a.line, a.refused = accept(w, r); a.refused != nil {
			return
		}
		s, err := realtime.Connect(r.Context(), talker(), m, opts...)
		if err != nil {
			a.err = err
			a.line.Close()
			return
		}
		a.joined = s.Join(r.Context(), a.line)
		a.result, a.err = s.Result()
	}))
	ws, _, err := websocket.Dial(t.Context(), "https://example.com/", &websocket.DialOptions{HTTPClient: server.Client()})
	must(t, err)
	t.Cleanup(func() { ws.CloseNow() })
	return far{t, ws}, func() answered {
		select {
		case a := <-done:
			return a
		case <-time.After(10 * time.Second):
			t.Fatal("the call does not end")
			return answered{}
		}
	}
}

const twilioStart = `{"event":"start","sequenceNumber":"1","start":{"accountSid":"AC1","streamSid":"MZ1","callSid":"CA1","tracks":["inbound"],"mediaFormat":{"encoding":"audio/x-mulaw","sampleRate":8000,"channels":1},"customParameters":{"caller":"+49"}},"streamSid":"MZ1"}`

func TestTwilio(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		speak := make(chan struct{})
		m := realtimetest.Script(
			realtimetest.Hear("Count."),
			realtimetest.Say("One two three four."),
			func(context.Context, *realtimetest.Conn) error { <-speak; return nil },
			realtimetest.Speak(),
			realtimetest.Hear("Stop."),
			realtimetest.Say("All right."), // to both
			realtimetest.Pause(time.Minute),
		)
		phone := realtime.Configure(realtime.Options{Format: realtime.Format{Encoding: realtime.MuLaw}})
		f, end := call(t, m, realtime.AcceptTwilio, phone)
		f.send(`{"event":"connected","protocol":"Call","version":"1.0.0"}`)
		f.send(twilioStart)
		f.send(`{"event":"media","streamSid":"MZ1","media":{"track":"inbound","payload":"%s"}}`, base64.StdEncoding.EncodeToString(make([]byte, 160)))

		// hears gets n bytes of audio, returns the marks of the first ones, and the
		// names of the others.
		hears := func(n, returned int) (waiting []string) {
			for audio := 0; audio < n; {
				media, _ := f.next()
				mark, _ := f.next()
				if media["event"] != "media" || media["streamSid"] != "MZ1" || mark["event"] != "mark" || mark["streamSid"] != "MZ1" {
					t.Fatalf("messages %v and %v", media, mark)
				}
				data, err := base64.StdEncoding.DecodeString(media["media"].(object)["payload"].(string))
				must(t, err)
				audio += len(data)
				if name := mark["mark"].(object)["name"].(string); audio <= returned {
					f.send(`{"event":"mark","streamSid":"MZ1","mark":{"name":"%s"}}`, name)
				} else {
					waiting = append(waiting, name)
				}
			}
			return waiting
		}
		// Four words are two seconds, and the caller hears one of them.
		waiting := hears(16000, 8000)
		f.send(`{"event":"dtmf","streamSid":"MZ1","dtmf":{"track":"inbound_track","digit":"5"}}`)
		time.Sleep(50 * time.Millisecond) // nothing tells that the marks have arrived
		close(speak)
		if clear, _ := f.next(); clear["event"] != "clear" || clear["streamSid"] != "MZ1" {
			t.Errorf("message %v", clear)
		}
		for _, name := range waiting { // Twilio returns the others now, although they were not played
			f.send(`{"event":"mark","streamSid":"MZ1","mark":{"name":"%s"}}`, name)
		}
		hears(8000, 8000)
		time.Sleep(50 * time.Millisecond)
		f.send(`{"event":"stop","streamSid":"MZ1","stop":{"callSid":"CA1"}}`)
		for m, _ := f.next(); m != nil; m, _ = f.next() {
			if m["event"] != "clear" {
				t.Errorf("message %v after the end", m)
			}
		}

		a := end()
		must(t, a.joined)
		must(t, a.err)
		// Changing the rate of the audio delays it by two milliseconds.
		want(t, a.result.Conversation.Messages, "user: Count.", "model: One two /998ms/ (interrupted)",
			"user: The caller pressed 5 on their keypad.", "user: Stop.", "model: All right.")
		if a.line.CallID != "CA1" || a.line.Params["caller"] != "+49" {
			t.Errorf("line %+v", a.line)
		}
		if err := a.line.Send(t.Context(), "x"); !errors.Is(err, llm.ErrUnsupported) {
			t.Errorf("error %v", err)
		}
		if n := len(m.Audio()); n != 960-2*3*16 {
			t.Errorf("the model heard %d bytes", n)
		}
	})
}

func TestTwilioSaysGoodbye(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		m := realtimetest.Script(realtimetest.Hear("Bye."), realtimetest.Say("Goodbye."), realtimetest.HangUp())
		f, end := call(t, m, realtime.AcceptTwilio)
		f.send(twilioStart)
		for {
			m, _ := f.next()
			if m == nil {
				break
			}
			if m["event"] == "mark" {
				time.Sleep(20 * time.Millisecond)
				f.send(`{"event":"mark","streamSid":"MZ1","mark":{"name":"%s"}}`, m["mark"].(object)["name"])
			}
		}
		a := end()
		must(t, a.joined)
		must(t, a.err)
		if a.result.Output != "Goodbye." {
			t.Errorf("output %q", a.result.Output)
		}
	})
}

func TestNotTwilio(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		f, end := call(t, realtimetest.Script(), realtime.AcceptTwilio)
		f.send(`Hello?`)
		f.ws.CloseRead(context.Background())
		if a := end(); a.refused == nil {
			t.Error("no error")
		}
	})
}

func browser(w http.ResponseWriter, r *http.Request) (*realtime.Line, error) {
	return realtime.AcceptBrowser(w, r)
}

func TestBrowser(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		const pixel = "data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7"
		clicked := make(chan string, 1)
		accept := func(w http.ResponseWriter, r *http.Request) (*realtime.Line, error) {
			line, err := realtime.AcceptBrowser(w, r)
			if err == nil {
				line.Message = func(ctx context.Context, m jsontext.Value) error {
					clicked <- string(m)
					return line.Send(ctx, object{"thanks": true})
				}
			}
			return line, err
		}
		m := realtimetest.Script(
			realtimetest.Say("Hi."),
			realtimetest.Hear("And this?"),
			realtimetest.Say("One two three four."),
			realtimetest.Pause(time.Minute),
		)
		f, end := call(t, m, accept, realtime.Configure(realtime.Options{Turns: realtime.Turns{Manual: true}}))
		f.send(`{"image":"%s"}`, pixel)
		f.send(`{"text":"What is this?","image":"%s"}`, pixel)
		for range 5 {
			if _, audio := f.next(); len(audio) != 4800 {
				t.Fatalf("%d bytes of audio", len(audio))
			}
		}
		f.send(`{"click":"yes"}`)
		if m, _ := f.next(); m["thanks"] != true || <-clicked != `{"click":"yes"}` {
			t.Errorf("message %v", m)
		}
		must(t, f.ws.Write(t.Context(), websocket.MessageBinary, make([]byte, 9600)))
		f.send(`{"commit":true}`)
		for range 20 {
			f.next()
		}
		time.Sleep(1200 * time.Millisecond) // first Hi. is played, and then One
		f.send(`{"interrupt":true}`)
		if m, _ := f.next(); m["clear"] != true {
			t.Errorf("message %v", m)
		}
		f.ws.Close(websocket.StatusNormalClosure, "")
		a := end()
		must(t, a.joined)
		must(t, a.err)
		got := show(a.result.Conversation.Messages)
		if !strings.HasPrefix(got, "user: What is this? <image/gif 42>\nmodel: Hi.\nuser: And this?\nmodel: One /") {
			t.Errorf("history:\n%s", got)
		}
	})
}

func TestLineErrors(t *testing.T) {
	forever := realtimetest.Pause(time.Minute)
	for name, c := range map[string]struct {
		script []realtimetest.Step
		do     func(f far)
		joined string
		failed string
	}{
		"nonsense":   {[]realtimetest.Step{forever}, func(f far) { f.send(`{`) }, "realtime: ", ""},
		"unknown":    {[]realtimetest.Step{forever}, func(f far) { f.send(`{"x":1}`) }, `realtime: the browser has sent a message that nobody understands: {"x":1}`, ""},
		"not data":   {[]realtimetest.Step{forever}, func(f far) { f.send(`{"image":"http://localhost/secret.png"}`) }, "realtime: the browser has sent an image that is not a data: URL", ""},
		"cut off":    {[]realtimetest.Step{forever}, func(f far) { f.ws.CloseNow() }, "realtime: the connection was lost: ", ""},
		"lost model": {[]realtimetest.Step{realtimetest.Drop(llm.ErrAuth)}, func(far) {}, "realtime: the connection was lost: ", "realtime: the connection was lost: "},
	} {
		virtually(t, name, func(t *testing.T) {
			f, end := call(t, realtimetest.Script(c.script...), browser)
			c.do(f)
			go func() { // the closing handshake needs somebody who reads
				for {
					if _, _, err := f.ws.Read(context.Background()); err != nil {
						return
					}
				}
			}()
			a := end()
			if a.joined == nil || !strings.Contains(a.joined.Error(), c.joined) {
				t.Errorf("Join: %v", a.joined)
			}
			if c.failed == "" {
				must(t, a.err)
			} else if a.err == nil || !strings.HasPrefix(errors.Unwrap(a.err).Error(), c.failed) {
				t.Errorf("Result: %v", a.err)
			}
		})
	}
}

func TestJoinCancelled(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		f, end := call(t, realtimetest.Script(realtimetest.Pause(time.Minute)), func(w http.ResponseWriter, r *http.Request) (*realtime.Line, error) {
			line, err := realtime.AcceptBrowser(w, r)
			if err != nil {
				return nil, err
			}
			s, err := realtime.Connect(r.Context(), talker(), realtimetest.Script(realtimetest.Pause(time.Minute)))
			must(t, err)
			ctx, cancel := context.WithTimeout(r.Context(), 50*time.Millisecond)
			defer cancel()
			joined := make(chan error)
			go func() { joined <- s.Join(ctx, line) }()
			time.Sleep(20 * time.Millisecond)
			if err := s.Join(ctx, line); err == nil {
				t.Error("two lines have joined")
			}
			if err := <-joined; !errors.Is(err, context.DeadlineExceeded) {
				t.Errorf("Join: %v", err)
			}
			return nil, errors.New("enough")
		})
		f.ws.CloseRead(context.Background())
		end()
	})
}

func TestForeignPage(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if line, err := realtime.AcceptBrowser(w, r, "*.example.com"); err == nil {
			line.Close()
		}
	}))
	defer server.Close()
	for origin, ok := range map[string]bool{"https://evil.test": false, "https://app.example.com": true, server.URL: true} {
		ws, _, err := websocket.Dial(t.Context(), server.URL, &websocket.DialOptions{HTTPHeader: http.Header{"Origin": {origin}}})
		if ok != (err == nil) {
			t.Errorf("%s: %v", origin, err)
		}
		if err == nil {
			ws.CloseNow()
		}
	}
}
