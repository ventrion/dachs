package realtime_test

import (
	"context"
	"encoding/base64"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/coder/websocket"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/provider/google"
	"github.com/ventrion/dachs/realtime"
	"github.com/ventrion/dachs/tool"
)

// peer is the end of a connection at a provider.
type peer struct {
	*testing.T
	ws       *websocket.Conn
	r        *http.Request
	messages chan object
	audio    *sound
}

// sound is how much audio has arrived, in bytes.
type sound struct {
	sync.Mutex
	bytes int
}

func (s *sound) take() int {
	s.Lock()
	defer s.Unlock()
	n := s.bytes
	s.bytes = 0
	return n
}

// provider returns a client for a server that deals with one connection after
// the other as the functions say. It works in the time of package synctest.
func provider(t *testing.T, connections ...func(p peer)) *http.Client {
	return service(t, func(w http.ResponseWriter, r *http.Request) { t.Errorf("%s %s", r.Method, r.URL) }, connections...)
}

// service is a provider that also answers other requests.
func service(t *testing.T, answer http.HandlerFunc, connections ...func(p peer)) *http.Client {
	var mu sync.Mutex
	server := httptest.NewTestServer(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Upgrade") == "" {
			answer(w, r)
			return
		}
		mu.Lock()
		if len(connections) == 0 {
			mu.Unlock()
			http.Error(w, `{"error":{"message":"one connection too many"}}`, http.StatusBadRequest)
			return
		}
		do := connections[0]
		connections = connections[1:]
		mu.Unlock()
		ws, err := websocket.Accept(w, r, nil)
		if err != nil {
			t.Error(err)
			return
		}
		ws.SetReadLimit(-1)
		p := peer{t, ws, r, make(chan object, 100), &sound{}}
		var wg sync.WaitGroup
		wg.Go(func() {
			defer close(p.messages)
			for {
				_, data, err := ws.Read(context.Background())
				if err != nil {
					return
				}
				var m object
				if err := jsonx.Unmarshal(data, &m); err != nil {
					t.Error(err)
				}
				if data, ok := audioOf(m); ok {
					b, err := base64.StdEncoding.DecodeString(data)
					if err != nil {
						t.Error(err)
					}
					p.audio.Lock()
					p.audio.bytes += len(b)
					p.audio.Unlock()
				}
				if data, ok := audioOf(m); !ok || data == "" {
					p.messages <- m
				}
			}
		})
		do(p)
		wg.Wait() // until the client has hung up
		ws.CloseNow()
	}))
	t.Cleanup(func() {
		mu.Lock()
		defer mu.Unlock()
		if n := len(connections); n > 0 {
			t.Errorf("%d connections were not made", n)
		}
	})
	return server.Client()
}

func audioOf(m object) (string, bool) {
	if m["type"] == "input_audio_buffer.append" {
		return m["audio"].(string), true
	}
	if i, ok := m["realtimeInput"].(object); ok {
		if a, ok := i["audio"].(object); ok {
			return a["data"].(string), true
		}
	}
	return "", false
}

func (p peer) send(messages ...string) {
	p.Helper()
	for _, m := range messages {
		if err := p.ws.Write(context.Background(), websocket.MessageText, []byte(m)); err != nil {
			p.Errorf("sending %.100s: %v", m, err)
		}
	}
}

// expect waits for the next message, which has to contain the texts.
func (p peer) expect(parts ...string) object {
	p.Helper()
	m, ok := <-p.messages
	text := string(jsonx.MustMarshal(m))
	for _, part := range parts {
		if !ok || !strings.Contains(text, part) {
			p.Errorf("got %.500s, want %s", text, part)
			return m
		}
	}
	return m
}

// silence checks that nothing comes for a while.
func (p peer) silence(d time.Duration) {
	p.Helper()
	select {
	case m, ok := <-p.messages:
		if ok {
			p.Errorf("unexpected: %.500s", jsonx.MustMarshal(m))
		}
	case <-time.After(d):
	}
}

func (p peer) hangUp(code websocket.StatusCode, reason string) { p.ws.Close(code, reason) }

// virtually runs a test in a time that passes as soon as everybody waits.
func virtually(t *testing.T, name string, test func(t *testing.T)) {
	t.Run(name, func(t *testing.T) { synctest.Test(t, test) })
}

// pcm is audio of the model.
func pcm(d time.Duration) string {
	return base64.StdEncoding.EncodeToString(make([]byte, realtime.Format{}.Bytes(d)))
}

func (p peer) setsUpGemini() object {
	p.Helper()
	m := p.expect(`"setup"`)
	p.send(`{"setupComplete":{}}`)
	s, _ := m["setup"].(object)
	return s
}

// geminiSays are the messages of a response of Gemini.
func geminiSays(text string, d time.Duration) []string {
	return []string{
		fmt.Sprintf(`{"serverContent":{"outputTranscription":{"text":%q}}}`, text),
		fmt.Sprintf(`{"serverContent":{"modelTurn":{"parts":[{"inlineData":{"mimeType":"audio/pcm;rate=24000","data":%q}}]}}}`, pcm(d)),
	}
}

const (
	geminiDone    = `{"serverContent":{"generationComplete":true,"turnComplete":true}}`
	geminiStopped = `{"serverContent":{"interrupted":true}}`
)

func TestGemini(t *testing.T) {
	model := func(name string, c *http.Client) realtime.Gemini {
		return realtime.Gemini{Model: name, Client: google.Client{Key: "secret", BaseURL: "https://gemini.test/v1beta", HTTP: c}}
	}
	ctx := func(t *testing.T) context.Context { return t.Context() }

	virtually(t, "resumes", func(t *testing.T) {
		m := model("", provider(t, func(p peer) {
			if s := p.setsUpGemini(); fmt.Sprint(s["sessionResumption"]) != "map[]" {
				t.Errorf("setup %v", s)
			}
			p.expect(`"clientContent"`, `"Hello."`, `"turnComplete":true`)
			p.send(geminiSays("Hi.", time.Second)...)
			p.send(geminiDone, `{"sessionResumptionUpdate":{"newHandle":"h1","resumable":true}}`, `{"goAway":{"timeLeft":"10s"}}`)
		}, func(p peer) {
			if s := p.setsUpGemini(); fmt.Sprint(s["sessionResumption"]) != "map[handle:h1]" {
				t.Errorf("setup %v", s)
			}
			p.expect(`"What did I say?"`, `"turnComplete":true`)
			p.send(geminiSays("Hello.", time.Second)...)
			p.send(geminiDone)
			p.hangUp(websocket.StatusPolicyViolation, "gone")
		}, func(p peer) {
			// Nothing can be resumed after a response without a new handle.
			if s := p.setsUpGemini(); fmt.Sprint(s["sessionResumption"]) != "map[]" {
				t.Errorf("setup %v", s)
			}
			p.expect(`"turnComplete":false`, `"Hello."`, `"Hi."`, `"What did I say?"`)
		}))
		s, err := realtime.Connect(ctx(t), talker(), m)
		must(t, err)
		w := follow(t, s)
		go play(s)
		must(t, s.Send(ctx(t), llm.Text("Hello.")))
		w.until(1, "said")
		w.until(1, "reconnected")
		must(t, s.Send(ctx(t), llm.Text("What did I say?")))
		w.until(2, "said")
		w.until(2, "reconnected")
		must(t, s.Close())
		res, _ := s.Result()
		want(t, res.Conversation.Messages, "user: Hello.", "model: Hi.", "user: What did I say?", "model: Hello.")
	})

	virtually(t, "forgets", func(t *testing.T) {
		m := model("", provider(t, func(p peer) {
			p.setsUpGemini()
			p.expect(`"Hello."`)
			p.send(geminiSays("Hi.", time.Second)...)
			p.send(geminiDone, `{"sessionResumptionUpdate":{"newHandle":"h1","resumable":true}}`)
			time.Sleep(5 * time.Second)
			p.ws.CloseNow()
		}, func(p peer) {
			p.expect(`"handle":"h1"`)
			p.hangUp(websocket.StatusPolicyViolation, "BidiGenerateContent session not found")
		}, func(p peer) {
			p.setsUpGemini()
			p.expect(`"turnComplete":false`, `"Hello."`, `"Hi."`)
		}))
		s, err := realtime.Connect(ctx(t), talker(), m)
		must(t, err)
		w := follow(t, s)
		must(t, s.Send(ctx(t), llm.Text("Hello.")))
		w.until(1, "reconnected")
		must(t, s.Close())
	})

	virtually(t, "changes", func(t *testing.T) {
		mood := "Be kind."
		a := func() *agent.Agent[string] {
			return talker(agent.InstructionsFunc(func(context.Context) (string, error) { return mood, nil }))
		}
		s, err := realtime.Connect(ctx(t), a(), model("gemini-4-live", provider(t, func(p peer) {
			p.setsUpGemini()
			p.expect(`{"contextUpdate":{`, `"Be rude."`)
		})))
		must(t, err)
		mood = "Be rude."
		must(t, s.Refresh(ctx(t)))
		synctest.Wait()
		must(t, s.Close())

		// Other models need another connection.
		s, err = realtime.Connect(ctx(t), a(), model("gemini-3.1-flash-live-preview", provider(t, func(p peer) {
			p.setsUpGemini()
		}, func(p peer) {
			p.expect(`"setup"`, `"Be fair."`)
			p.send(`{"setupComplete":{}}`)
		})))
		must(t, err)
		mood = "Be fair."
		must(t, s.Refresh(ctx(t)))
		follow(t, s).until(1, "reconnected")
		must(t, s.Close())
	})

	virtually(t, "push to talk", func(t *testing.T) {
		m := model("", provider(t, func(p peer) {
			p.expect(`"disabled":true`)
			p.send(`{"setupComplete":{}}`)
			p.expect(`{"realtimeInput":{"activityStart":{}}}`)
			p.expect(`{"realtimeInput":{"activityEnd":{}}}`)
			if n := p.audio.take(); n != 32000 {
				t.Errorf("%d bytes of audio", n)
			}
			p.send(`{"serverContent":{"inputTranscription":{"text":"One?"}}}`)
			p.send(geminiSays("Two.", time.Second)...)
			// What is said now would interrupt the model.
			p.silence(900 * time.Millisecond)
			if n := p.audio.take(); n != 0 {
				t.Errorf("%d bytes of audio", n)
			}
			p.send(`{"serverContent":{"generationComplete":true}}`)
			p.expect(`{"realtimeInput":{"activityStart":{}}}`)
			p.send(geminiStopped, `{"serverContent":{"turnComplete":true}}`) // it stops playing, but the session does not
			p.expect(`{"realtimeInput":{"activityEnd":{}}}`)
			if n := p.audio.take(); n != 16000 {
				t.Errorf("%d bytes of audio", n)
			}
			p.send(`{"serverContent":{"inputTranscription":{"text":"Three?"}}}`)
			p.send(geminiSays("Four.", time.Second)...)
			p.send(geminiDone)
		}))
		s, err := realtime.Connect(ctx(t), talker(), m, realtime.Configure(realtime.Options{
			Turns: realtime.Turns{Manual: true}, Format: realtime.Format{Rate: 16000}}))
		must(t, err)
		w := follow(t, s)
		if err := s.Commit(ctx(t)); err == nil {
			t.Error("a turn without speech")
		}
		s.Write(make([]byte, 32000))
		must(t, s.Commit(ctx(t)))
		w.until(1, "delta")
		s.Write(make([]byte, 16000))
		must(t, s.Commit(ctx(t)))
		w.until(2, "said")
		must(t, s.Close())
		res, _ := s.Result()
		want(t, res.Conversation.Messages, "user: One?", "model: Two.", "user: Three?", "model: Four.")
	})

	virtually(t, "interrupted by hand", func(t *testing.T) {
		m := model("", provider(t, func(p peer) {
			p.setsUpGemini()
			p.expect(`"Tell me a story."`)
			p.send(geminiSays("Once upon a time", 4*time.Second)...)
			// Gemini goes on, because nothing can stop it.
			p.silence(2 * time.Second)
			p.send(`{"serverContent":{"outputTranscription":{"text":" there was"}}}`, `{"toolCall":{"functionCalls":[{"id":"c1","name":"weather","args":{}}]}}`)
			p.expect(`"toolResponse"`, `"c1"`, `"error"`)
			p.send(`{"serverContent":{"outputTranscription":{"text":" a badger"}}}`)
			p.expect(`"Something else."`) // which stops it
			p.send(geminiStopped, `{"serverContent":{"turnComplete":true}}`)
			p.send(geminiSays("Fine.", time.Second)...)
			p.send(geminiDone)
		}))
		s, err := realtime.Connect(ctx(t), talker(agent.Tools(weather)), m)
		must(t, err)
		w := follow(t, s)
		go play(s)
		must(t, s.Send(ctx(t), llm.Text("Tell me a story.")))
		w.until(1, "delta")
		time.Sleep(1050 * time.Millisecond)
		must(t, s.Interrupt(ctx(t)))
		time.Sleep(3 * time.Second)
		must(t, s.Send(ctx(t), llm.Text("Something else.")))
		w.until(1, "said Fine.")
		must(t, s.Close())
		res, _ := s.Result()
		want(t, res.Conversation.Messages, "user: Tell me a story.", "model: Once /1s/ (interrupted)", "user: Something else.", "model: Fine.")
	})

	virtually(t, "speech is noticed", func(t *testing.T) {
		m := model("", provider(t, func(p peer) {
			p.setsUpGemini()
			p.send(`{"voiceActivity":{"type":"ACTIVITY_START","audioOffset":"1.5s"}}`, `{"voiceActivity":{"type":"ACTIVITY_END","audioOffset":"2s"}}`,
				`{"serverContent":{"inputTranscription":{"text":"Count."}}}`)
			p.send(geminiSays("One two three four", 4*time.Second)...)
			time.Sleep(2050 * time.Millisecond) // the audio is read in tenths of a second
			p.send(`{"voiceActivity":{"type":"ACTIVITY_START"}}`, geminiStopped, geminiDone, `{"voiceActivity":{"type":"ACTIVITY_END"}}`,
				`{"serverContent":{"inputTranscription":{"text":"Stop."}}}`)
			p.send(geminiSays("All right.", time.Second)...)
			p.send(geminiDone)
		}))
		s, err := realtime.Connect(ctx(t), talker(), m)
		must(t, err)
		w := follow(t, s)
		go play(s)
		w.until(1, "said All right.")
		must(t, s.Close())
		res, _ := s.Result()
		want(t, res.Conversation.Messages, "user: Count.", "model: One two /2s/ (interrupted)", "user: Stop.", "model: All right.")
		w.finish()
		if n := len(w.all("speech_started")); n != 2 {
			t.Errorf("events %q", w.log)
		}
	})

	virtually(t, "calls cancelled", func(t *testing.T) {
		stopped := make(chan error, 1)
		slow := tool.New("slow", "Takes long.", func(ctx context.Context, _ struct{}) (string, error) {
			<-ctx.Done()
			stopped <- ctx.Err()
			return "", ctx.Err()
		})
		m := model("gemini-3.1-flash-live-preview", provider(t, func(p peer) {
			p.setsUpGemini()
			p.expect(`"Go."`)
			p.send(`{"toolCall":{"functionCalls":[{"id":"c1","name":"slow"}]}}`)
			time.Sleep(time.Second)
			p.send(`{"toolCallCancellation":{"ids":["c1"]}}`, geminiStopped, `{"serverContent":{"turnComplete":true}}`,
				`{"serverContent":{"inputTranscription":{"text":"Never mind."}}}`)
			p.send(geminiSays("Fine.", time.Second)...)
			p.send(geminiDone)
			p.silence(time.Second)
		}))
		s, err := realtime.Connect(ctx(t), talker(agent.Tools(slow)), m)
		must(t, err)
		w := follow(t, s)
		must(t, s.Send(ctx(t), llm.Text("Go.")))
		<-stopped
		w.until(1, "said Fine.")
		must(t, s.Close())
		res, _ := s.Result()
		want(t, res.Conversation.Messages, "user: Go.", "call slow {}", "result c1: aborted "+llm.AbortedText, "user: Never mind.", "model: Fine.")
	})

	virtually(t, "tools", func(t *testing.T) {
		talked := make(chan struct{})
		photo := tool.New("photo", "Takes a photo.", func(_ context.Context, in struct{ Number int64 }) (tool.Result, error) {
			if in.Number != 12345678901234567 {
				t.Errorf("number %d", in.Number)
			}
			return tool.Result{Value: "Cheese.", Files: []*llm.File{llm.Data([]byte("GIF89a"), "image/gif")}}, nil
		})
		note := tool.New("note", "Takes a note.", func(context.Context, struct{}) (*llm.File, error) {
			return llm.Data([]byte("x"), "audio/ogg"), nil
		})
		late := tool.New("late", "Takes long.", func(context.Context, struct{}) (string, error) { <-talked; return "It is 7.", nil })
		m := model("gemini-3.1-flash-live-preview", provider(t, func(p peer) {
			p.setsUpGemini()
			p.expect(`"Go."`)
			p.send(`{"toolCall":{"functionCalls":[{"id":"c1","name":"photo","args":{"Number":12345678901234567}}]}}`)
			p.expect(`"toolResponse"`, `"c1"`, `"parts":[{"inlineData":{"data":"R0lGODlh","mimeType":"image/gif"}}]`)
			p.send(`{"toolCall":{"functionCalls":[{"id":"c2","name":"note"}]}}`)
			p.expect(`"toolResponse"`, `"c2"`, `(There is a file here that you cannot read: audio/ogg.)`)
			p.send(`{"toolCall":{"functionCalls":[{"id":"c3","name":"late"}]}}`, `{"serverContent":{"generationComplete":true,"turnComplete":true}}`)
			time.Sleep(time.Second)
			p.ws.CloseNow()
		}, func(p peer) {
			p.setsUpGemini()
			close(talked)
			p.expect(`"[I called the tool late with {}]"`)
			// This connection knows nothing about the call.
			p.expect(`"The tool late that you called has returned:\nIt is 7."`, `"turnComplete":true`)
			p.send(geminiSays("Seven.", time.Second)...)
			p.send(geminiDone)
		}))
		s, err := realtime.Connect(ctx(t), talker(agent.Tools(photo, note, late)), m)
		must(t, err)
		w := follow(t, s)
		must(t, s.Send(ctx(t), llm.Text("Go.")))
		w.until(1, "said Seven.")
		must(t, s.Close())
		w.finish()
		if got := w.all("trouble"); len(got) != 1 || !strings.Contains(got[0], "audio/ogg as the result of a tool") {
			t.Errorf("troubles %q", got)
		}
	})

	virtually(t, "strange messages", func(t *testing.T) {
		m := model("gemini-robotics-er", provider(t, func(p peer) {
			p.setsUpGemini()
			p.expect(`"Hello."`)
			p.send(`nonsense`, `{"new":1}`, `{"serverContent":{"modelTurn":{"parts":[{"text":"Hi."}]}}}`,
				`{"serverContent":{"modelTurn":{"parts":[{"inlineData":{"data":"!"}}]},"turnComplete":true}}`)
			p.expect(`"And now?"`)
			p.send(`{"serverContent":{"modelTurn":{"parts":[{"text":"Still here."}]},"turnComplete":true}}`)
			p.hangUp(websocket.StatusInvalidFramePayloadData, "Request contains an invalid argument.")
		}))
		s, err := realtime.Connect(ctx(t), talker(), m)
		must(t, err)
		w := follow(t, s)
		must(t, s.Send(ctx(t), llm.Text("Hello.")))
		w.until(1, "said Hi.")
		must(t, s.Send(ctx(t), llm.Text("And now?")))
		w.until(1, "said Still here.")
		w.finish()
		if got := w.all("trouble"); len(got) != 2 {
			t.Errorf("troubles %q", got)
		}
		if _, err := s.Result(); !errors.Is(err, llm.ErrInvalidRequest) {
			t.Errorf("error %v", err)
		}
		want(t, s.Conversation().Messages, "user: Hello.", "text: Hi.", "user: And now?", "text: Still here.")
	})

	virtually(t, "nobody speaks", func(t *testing.T) {
		m := model("", provider(t, func(p peer) {
			p.setsUpGemini()
			time.Sleep(10 * time.Minute)
			if n := p.audio.take(); n < 7*3200 || n > 10*3200 {
				t.Errorf("%d bytes of silence", n)
			}
		}))
		s, err := realtime.Connect(ctx(t), talker(), m)
		must(t, err)
		time.Sleep(11 * time.Minute)
		must(t, s.Close())
	})
}

func TestGeminiOnGoogleCloud(t *testing.T) {
	t.Setenv("GOOGLE_CLOUD_PROJECT", "")
	t.Setenv("GOOGLE_CLOUD_LOCATION", "")
	token := func(context.Context) (string, error) { return "token", nil }
	for name, c := range map[string]struct {
		client                    google.Client
		host, path, model, header string
	}{
		"token": {google.Client{Token: token, Project: "p", Location: "eu"},
			"aiplatform.eu.rep.googleapis.com", "/ws/google.cloud.aiplatform.v1beta1.LlmBidiService/BidiGenerateContent",
			"projects/p/locations/eu/publishers/google/models/gemini-4-live", "Bearer token"},
		"region": {google.Client{Token: token, Project: "p", Location: "europe-west4"},
			"europe-west4-aiplatform.googleapis.com", "/ws/google.cloud.aiplatform.v1beta1.LlmBidiService/BidiGenerateContent",
			"projects/p/locations/europe-west4/publishers/google/models/gemini-4-live", "Bearer token"},
		"key": {google.Client{Key: "secret", Cloud: true},
			"aiplatform.googleapis.com", "/ws/google.cloud.aiplatform.v1beta1.LlmBidiService/BidiGenerateContent",
			"publishers/google/models/gemini-4-live", "secret"},
		"address": {google.Client{Token: token, Project: "p", BaseURL: "https://proxy.test/google/v1"},
			"proxy.test", "/google/ws/google.cloud.aiplatform.v1.LlmBidiService/BidiGenerateContent",
			"projects/p/locations/global/publishers/google/models/gemini-4-live", "Bearer token"},
	} {
		virtually(t, name, func(t *testing.T) {
			m := realtime.Gemini{Client: c.client}
			m.Client.HTTP = provider(t, func(p peer) {
				if s := p.setsUpGemini(); s["model"] != c.model {
					t.Errorf("model %v", s["model"])
				}
				if h := p.r.Header; p.r.Host != c.host || p.r.URL.Path != c.path || h.Get("Authorization")+h.Get("X-Goog-Api-Key") != c.header {
					t.Errorf("request to %s%s with %v", p.r.Host, p.r.URL, h)
				}
			})
			if info := m.Info(); info.Provider != "google-cloud" || info.Name != "gemini-4-live" {
				t.Errorf("info %+v", info)
			}
			s, err := realtime.Connect(t.Context(), talker(), m)
			must(t, err)
			must(t, s.Close())
		})
	}
}

// answering is a server that refuses everything.
type answering struct {
	status int
	body   string
}

func (a answering) RoundTrip(r *http.Request) (*http.Response, error) {
	w := httptest.NewRecorder()
	w.WriteHeader(a.status)
	w.WriteString(a.body)
	return w.Result(), nil
}

// unplugged passes on connections until somebody pulls the plug.
type unplugged struct {
	http.RoundTripper
	mu    sync.Mutex
	conns []*cable
}

type cable struct {
	io.ReadWriteCloser
	cut chan struct{}
}

func (c *cable) Write(b []byte) (int, error) {
	select {
	case <-c.cut:
		return len(b), nil
	default:
		return c.ReadWriteCloser.Write(b)
	}
}

func (u *unplugged) RoundTrip(r *http.Request) (*http.Response, error) {
	resp, err := u.RoundTripper.RoundTrip(r)
	if err != nil {
		return nil, err
	}
	u.mu.Lock()
	defer u.mu.Unlock()
	c := &cable{resp.Body.(io.ReadWriteCloser), make(chan struct{})}
	u.conns = append(u.conns, c)
	resp.Body = c
	return resp, nil
}

func (u *unplugged) unplug() {
	u.mu.Lock()
	defer u.mu.Unlock()
	for _, c := range u.conns {
		close(c.cut)
	}
	u.conns = nil
}
