package realtime_test

import (
	"context"
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync/atomic"
	"testing"
	"testing/synctest"
	"time"

	"github.com/coder/websocket"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/pricing"
	"github.com/ventrion/dachs/provider/openai"
	"github.com/ventrion/dachs/realtime"
	"github.com/ventrion/dachs/tool"
)

// aloud are the events of a response with audio.
func aloud(id, text string, d time.Duration) []string {
	return slices.Insert(said(id, text), 1, fmt.Sprintf(`{"type":"response.output_audio.delta","item_id":%q,"delta":%q}`, id, pcm(d)))
}

func TestStrangeEvents(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		m := connected(realtime.OpenAI{}, provider(t, func(p peer) {
			p.setsUp()
			p.expect(`"conversation.item.create"`, `"Hello."`)
			p.expect(`"response.create"`)
			p.send(`{"type":"something.new","x":1}`, `[1]`, `{"type":5}`, `nonsense`,
				`{"type":"response.created","response":{"id":"r1"}}`,
				`{"type":"response.output_audio.delta","item_id":"i1","delta":"!"}`,
				`{"type":"response.output_audio_transcript.delta","item_id":"i1","delta":"Hi"}`,
				`{"type":"response.output_item.done","item":{"type":"function_call","name":"","call_id":""}}`,
				`{"type":"response.output_audio_transcript.delta","item_id":"i1","delta":{"text":"?"}}`,
				`{"type":"response.output_audio_transcript.done","item_id":"i1","transcript":"Hi there."}`,
				`{"type":"warning","message":"Slow down."}`,
				`{"type":"error","error":{"type":"server_error","message":"Oops."}}`,
				`{"type":"response.done","response":{"status":7}}`)
			p.expect(`"And now?"`)
			p.expect(`"response.create"`)
			p.send(said("i2", "Still here.")...)
		}))
		s, err := realtime.Connect(t.Context(), talker(), m)
		must(t, err)
		w := follow(t, s)
		must(t, s.Send(t.Context(), llm.Text("Hello.")))
		w.until(1, "said Hi there.")
		must(t, s.Send(t.Context(), llm.Text("And now?")))
		w.until(1, "said Still here.")
		must(t, s.Close())
		w.finish()
		if got := w.all("trouble"); len(got) != 8 || !strings.Contains(strings.Join(got, "\n"), "Slow down.") || !strings.Contains(strings.Join(got, "\n"), "Oops.") {
			t.Errorf("troubles:\n%s", strings.Join(got, "\n"))
		}
		res, _ := s.Result()
		want(t, res.Conversation.Messages, "user: Hello.", "model: Hi there.", "user: And now?", "model: Still here.")
	})
}

func TestRefusedConnections(t *testing.T) {
	for name, c := range map[string]struct {
		do     func(p peer)
		status int
		body   string
		kind   error
		text   string
	}{
		"key":   {status: 401, body: `{"error":{"message":"Bad key.","code":"invalid_api_key"}}`, kind: llm.ErrAuth, text: "Bad key."},
		"limit": {status: 429, body: `slow down`, kind: llm.ErrRateLimited, text: "slow down"},
		"error": {do: func(p peer) {
			p.send(`{"type":"error","error":{"type":"invalid_request_error","message":"No such voice."}}`)
		}, kind: llm.ErrInvalidRequest, text: "No such voice."},
		"policy":  {do: func(p peer) { p.hangUp(websocket.StatusPolicyViolation, "Not you.") }, kind: llm.ErrInvalidRequest, text: "Not you."},
		"crowded": {do: func(p peer) { p.hangUp(websocket.StatusTryAgainLater, "Later.") }, kind: llm.ErrOverloaded, text: "Later."},
		"silent":  {do: func(p peer) { p.expect("session.update"); <-p.messages }, kind: llm.ErrTimeout, text: "no answer while setting up the session"},
	} {
		virtually(t, name, func(t *testing.T) {
			client := provider(t)
			if c.do != nil {
				client = provider(t, func(p peer) {
					if name == "silent" {
						p.send(`{"type":"session.created"}`)
					}
					c.do(p)
				})
			} else {
				client.Transport = answering{c.status, c.body}
			}
			_, err := realtime.Connect(t.Context(), talker(), connected(realtime.OpenAI{}, client))
			if !errors.Is(err, c.kind) || !strings.Contains(err.Error(), c.text) {
				t.Errorf("error %v", err)
			}
		})
	}
	if _, err := realtime.Connect(t.Context(), talker(), nil); err == nil {
		t.Error("no error without a model")
	}
}

func TestLostConnections(t *testing.T) {
	virtually(t, "broken", func(t *testing.T) {
		m := connected(realtime.OpenAI{}, provider(t, func(p peer) {
			p.setsUp()
			p.expect(`"Hello."`)
			p.expect(`"response.create"`)
			p.send(aloud("i1", "Hi there.", time.Second)[:3]...)
			time.Sleep(200 * time.Millisecond)
			p.ws.CloseNow()
		}, func(p peer) {
			p.setsUp()
			p.expect(`"input_text"`, `"Hello."`)
			p.expect(`"output_text"`, `"Hi there."`)
		}))
		s, err := realtime.Connect(t.Context(), talker(), m)
		must(t, err)
		w := follow(t, s)
		must(t, s.Send(t.Context(), llm.Text("Hello.")))
		w.until(1, "reconnected")
		must(t, s.Close())
	})
	virtually(t, "no sign of life", func(t *testing.T) {
		m := connected(realtime.OpenAI{}, provider(t, func(p peer) {
			p.setsUp()
		}, func(p peer) {
			p.setsUp()
		}))
		silent := &unplugged{}
		c := m.(realtime.OpenAI)
		silent.RoundTripper, c.Client.HTTP.Transport = c.Client.HTTP.Transport, silent
		s, err := realtime.Connect(t.Context(), talker(), c)
		must(t, err)
		silent.unplug()
		time.Sleep(3 * time.Minute)
		w := follow(t, s)
		w.until(1, "reconnected")
		must(t, s.Close())
	})
	virtually(t, "refused", func(t *testing.T) {
		m := connected(realtime.OpenAI{}, provider(t, func(p peer) {
			p.setsUp()
			p.hangUp(websocket.StatusPolicyViolation, "Your account is closed.")
		}, func(p peer) {
			p.send(`{"type":"error","error":{"type":"invalid_request_error","code":"invalid_api_key","message":"Bad key."}}`)
		}))
		s, err := realtime.Connect(t.Context(), talker(), m)
		must(t, err)
		if _, err = s.Result(); !errors.Is(err, llm.ErrAuth) {
			t.Errorf("error %v", err)
		}
	})
	virtually(t, "expired", func(t *testing.T) {
		m := connected(realtime.OpenAI{}, provider(t, func(p peer) {
			p.setsUp()
			p.expect(`"Hello."`)
			p.expect(`"response.create"`)
			p.send(`{"type":"error","error":{"type":"invalid_request_error","code":"session_expired","message":"Your session hit the maximum duration of 60 minutes."}}`)
		}, func(p peer) {
			p.setsUp()
			p.expect(`"Hello."`)
			p.expect(`"response.create"`)
			p.send(said("i1", "Hi.")...)
			// A little before the end, the next connection is made.
			start := time.Now()
			if _, ok := <-p.messages; ok || time.Since(start) < 50*time.Minute || time.Since(start) >= time.Hour {
				t.Errorf("replaced after %v", time.Since(start))
			}
		}, func(p peer) {
			p.setsUp()
			p.expect(`"Hello."`)
			p.expect(`"Hi."`)
			p.silence(time.Minute)
		}))
		s, err := realtime.Connect(t.Context(), talker(), m)
		must(t, err)
		w := follow(t, s)
		must(t, s.Send(t.Context(), llm.Text("Hello.")))
		time.Sleep(61 * time.Minute)
		w.until(2, "reconnected")
		must(t, s.Close())
	})
}

func TestKeepsTheConversationOpen(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		m := connected(realtime.ElevenLabs{}, provider(t, func(p peer) {
			p.setsUp()
			for range 3 {
				p.expect(`{"audio":"","type":"input_audio_buffer.append"}`)
			}
		}))
		s, err := realtime.Connect(t.Context(), talker(), m)
		must(t, err)
		time.Sleep(70 * time.Second)
		must(t, s.Close())
	})
}

// The model begins to answer speech at the moment it is asked something else.
func TestCrossingRequests(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		busy := `{"type":"error","error":{"type":"invalid_request_error","code":"conversation_already_has_active_response","message":"Wait."}}`
		m := connected(realtime.OpenAI{}, provider(t, func(p peer) {
			p.setsUp()
			p.send(`{"type":"input_audio_buffer.speech_started"}`, `{"type":"input_audio_buffer.speech_stopped"}`)
			p.expect(`"And 2 plus 2?"`)
			p.expect(`"response.create"`)
			p.send(`{"type":"input_audio_buffer.committed","item_id":"i1"}`,
				`{"type":"response.created","response":{"id":"resp_i2"}}`, `{"type":"conversation.item.added","item":{"id":"i9","type":"message","role":"user","content":[{"type":"input_text"}]}}`, busy)
			p.send(said("i2", "Paris.")[1:]...)
			p.expect(`"response.create"`)
			p.send(said("i3", "Four.")...)
			p.silence(10 * time.Second)
			p.send(`{"type":"error","error":{"type":"invalid_request_error","code":"response_cancel_not_active","message":"Nothing to cancel."}}`)
		}))
		s, err := realtime.Connect(t.Context(), talker(), m, realtime.Configure(realtime.Options{NoTranscript: true}))
		must(t, err)
		w := follow(t, s)
		w.until(1, "speech_stopped")
		must(t, s.Send(t.Context(), llm.Text("And 2 plus 2?")))
		w.until(1, "said Four.")
		time.Sleep(time.Minute)
		must(t, s.Close())
		w.finish()
		if got := w.all("trouble"); len(got) != 0 {
			t.Errorf("troubles %q", got)
		}
	})
}

// A model by xAI does not answer silence by itself.
func TestSilentTurn(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		m := connected(realtime.XAI{}, provider(t, func(p peer) {
			p.setsUp()
			p.expect(`"input_audio_buffer.commit"`)
			p.silence(900 * time.Millisecond)
			p.expect(`"response.create"`)
			p.send(said("i1", "Are you there?")...)
			// Another turn, in which somebody speaks.
			p.expect(`"input_audio_buffer.commit"`)
			p.send(`{"type":"input_audio_buffer.speech_started"}`, `{"type":"input_audio_buffer.committed","item_id":"i2"}`)
			p.silence(5 * time.Second)
			p.send(said("i3", "Good.")...)
		}))
		s, err := realtime.Connect(t.Context(), talker(), m, realtime.Configure(realtime.Options{Turns: realtime.Turns{Manual: true}, NoTranscript: true}))
		must(t, err)
		w := follow(t, s)
		s.Write(make([]byte, 9600))
		must(t, s.Commit(t.Context()))
		w.until(1, "said Are you there?")
		s.Write(make([]byte, 9600))
		must(t, s.Commit(t.Context()))
		w.until(1, "said Good.")
		must(t, s.Close())
	})
}

func TestUnfinishedResponses(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		end := func(status, details string) string {
			return fmt.Sprintf(`{"type":"response.done","response":{"status":%q,"status_details":%s}}`, status, details)
		}
		m := connected(realtime.OpenAI{}, provider(t, func(p peer) {
			p.setsUp()
			for _, last := range []string{
				end("incomplete", `{"reason":"max_output_tokens"}`), end("incomplete", `{"reason":"content_filter"}`),
				end("failed", `{"error":{"type":"server_error","message":"Oops."}}`), end("cancelled", `{"reason":"turn_detected"}`),
				end("failed", `{"error":{"type":"insufficient_quota","code":"insufficient_quota","message":"No money left."}}`), // which ends the session
			} {
				p.expect(`"conversation.item.create"`)
				p.expect(`"response.create"`)
				p.send(append(said("i", "Well")[:2], last)...)
			}
		}))
		s, err := realtime.Connect(t.Context(), talker(), m)
		must(t, err)
		var reasons []string
		said := make(chan struct{}, 10)
		done := make(chan struct{})
		go func() {
			defer close(done)
			for ev := range s.Events() {
				switch ev := ev.(type) {
				case *agent.ResponseReceived:
					reasons = append(reasons, fmt.Sprint(ev.Response.FinishReason, " ", ev.Response.State))
				case *realtime.Said:
					said <- struct{}{}
				}
			}
		}()
		for i := range 5 {
			must(t, s.Send(t.Context(), llm.Text(fmt.Sprint(i))))
			<-said
		}
		<-done
		if _, err := s.Result(); !errors.Is(err, llm.ErrQuota) {
			t.Errorf("error %v", err)
		}
		if got, want := fmt.Sprintf("%q", reasons), `["length " "content_filter " "error " "stop interrupted" "error "]`; got != want {
			t.Errorf("got %s, want %s", got, want)
		}
	})
}

// The session controls a call, and has to connect to it again.
func TestCallGoesOn(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		go1 := make(chan struct{})
		slow := tool.New("slow", "Takes long.", func(context.Context, struct{}) (string, error) { <-go1; return "done", nil })
		m := connected(realtime.OpenAI{Voice: "marin"}, service(t, func(http.ResponseWriter, *http.Request) {}, func(p peer) {
			if s := p.setsUp(); !strings.Contains(fmt.Sprint(s), "marin") {
				t.Errorf("session %v", s)
			}
			p.expect(`"Go."`)
			p.expect(`"response.create"`)
			p.send(`{"type":"response.created"}`, `{"type":"response.function_call_arguments.done","call_id":"c1","name":"slow","arguments":"{}"}`,
				`{"type":"response.done","response":{"status":"completed"}}`)
			time.Sleep(time.Second)
			p.ws.CloseNow()
			close(go1)
		}, func(p peer) {
			if s := p.setsUp(); strings.Contains(fmt.Sprint(s), "marin") { // which cannot be set again
				t.Errorf("session %v", s)
			}
			// The call knows what has been said, but not the result.
			p.expect(`"function_call_output"`, `"c1"`, `"done"`)
			p.expect(`"response.create"`)
			p.send(said("i1", "Done.")...)
			p.send(`{"type":"output_audio_buffer.stopped"}`)
			time.Sleep(time.Second)
			p.hangUp(websocket.StatusNormalClosure, "")
		})).(realtime.OpenAI)
		m.Call = "rtc_1"
		s, err := realtime.Connect(t.Context(), talker(agent.Tools(slow)), m)
		must(t, err)
		must(t, s.Send(t.Context(), llm.Text("Go.")))
		res, err := s.Result()
		must(t, err)
		want(t, res.Conversation.Messages, "user: Go.", "call slow {}", "result c1:  done", "model: Done.")
	})
}

func TestUnsupportedMessages(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		connect := func(m realtime.Model, opts ...agent.Option) (*realtime.Session[string], error) {
			return realtime.Connect(t.Context(), talker(opts...), connected(m, provider(t, func(p peer) { p.setsUpAny() })))
		}
		image, video, sound := llm.Data([]byte("GIF89a"), "image/gif"), llm.Data([]byte("x"), "video/mp4"), llm.Data([]byte("x"), "audio/wav")
		for _, c := range []struct {
			model   realtime.Model
			content *llm.File
		}{
			{realtime.OpenAI{}, video}, {realtime.OpenAI{}, sound}, {realtime.OpenAI{}, llm.Upload("openai", "f1")}, {realtime.XAI{}, image}, {realtime.XAI{}, sound},
			{realtime.ElevenLabs{}, image}, {realtime.Gemini{}, video}, {realtime.Gemini{}, sound}, {realtime.Gemini{Model: "gemini-3.8-live"}, sound},
		} {
			s, err := connect(c.model)
			must(t, err)
			if err := s.Send(t.Context(), c.content); !errors.Is(err, llm.ErrUnsupported) {
				t.Errorf("%T with %s: %v", c.model, c.content.MediaType, err)
			}
			if err := s.Send(t.Context()); err == nil {
				t.Errorf("%T: nothing was sent", c.model)
			}
			must(t, s.Close())
		}
	})
}

func TestChanges(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		var talk, idle atomic.Bool
		m := connected(realtime.OpenAI{Voice: "marin"}, provider(t, func(p peer) {
			if s := p.setsUp(); s["instructions"] != "Be brief." || len(s["tools"].([]any)) != 1 {
				t.Errorf("session %v", s)
			}
			p.expect(`"input_image"`, `"data:image/gif;base64,R0lGODlh"`)
			p.silence(time.Minute)
			if m := p.expect(`"session.update"`, `"Talk a lot."`); strings.Contains(fmt.Sprint(m), "marin") {
				t.Errorf("the voice cannot be changed: %v", m)
			}
			if s := p.expect(`"session.update"`)["session"].(object); len(s["tools"].([]any)) != 0 {
				t.Errorf("session %v", s)
			}
		}))
		s, err := realtime.Connect(t.Context(), talker(agent.Tools(weather), agent.ToolChoice(func(context.Context) llm.ToolChoice {
			if idle.Load() {
				return llm.ToolChoice{Mode: llm.ChooseNone}
			}
			return llm.ToolChoice{}
		}), agent.InstructionsFunc(func(context.Context) (string, error) {
			if talk.Load() {
				return "Talk a lot.", nil
			}
			return "Be brief.", nil
		})), m)
		must(t, err)
		must(t, s.Show(t.Context(), llm.Data([]byte("GIF89a"), "image/gif")))
		time.Sleep(2 * time.Minute)
		talk.Store(true)
		must(t, s.Refresh(t.Context()))
		time.Sleep(time.Second)
		idle.Store(true)
		must(t, s.Refresh(t.Context()))
		time.Sleep(time.Second)
		must(t, s.Close())
	})
}

// ElevenLabs forgets a call once the model has responded to something else, so
// the model has to get the result in words.
func TestLateResult(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		talked := make(chan struct{})
		slow := tool.New("slow", "Takes long.", func(context.Context, struct{}) (string, error) { <-talked; return "It is 7.", nil })
		m := connected(realtime.ElevenLabs{}, provider(t, func(p peer) {
			p.setsUp()
			p.expect(`"What is it?"`)
			p.expect(`"response.create"`)
			p.send(`{"type":"response.created"}`, `{"type":"response.function_call_arguments.done","call_id":"c1","name":"slow","arguments":"{}"}`,
				`{"type":"response.done","response":{"status":"completed"}}`)
			p.send(`{"type":"input_audio_buffer.speech_started"}`, `{"type":"input_audio_buffer.speech_stopped"}`, `{"type":"input_audio_buffer.committed","item_id":"i1"}`)
			p.send(said("i2", "Just a moment.")...)
			time.Sleep(time.Second)
			close(talked)
			p.expect(`"input_text"`, `"The tool slow that you called has returned:\nIt is 7."`)
			p.expect(`"response.create"`)
			p.send(said("i3", "Seven.")...)
		}))
		s, err := realtime.Connect(t.Context(), talker(agent.Tools(slow)), m, realtime.Configure(realtime.Options{NoTranscript: true}))
		must(t, err)
		w := follow(t, s)
		must(t, s.Send(t.Context(), llm.Text("What is it?")))
		w.until(1, "said Seven.")
		must(t, s.Close())
		res, _ := s.Result()
		// In the history it is what it is.
		want(t, res.Conversation.Messages, "user: What is it?", "call slow {}", "result c1:  It is 7.", "user: "+realtime.Spoken, "model: Just a moment.", "model: Seven.")
	})
}

// A model by xAI must not hear anything while it responds.
func TestHeldAudio(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		m := connected(realtime.XAI{}, provider(t, func(p peer) {
			p.setsUp()
			p.expect(`"Hello."`)
			p.expect(`"response.create"`)
			p.send(said("i1", "Hi.")[0])
			p.silence(time.Second)
			p.send(said("i1", "Hi.")[1:]...)
			p.expect(`"input_audio_buffer.commit"`)
			if n := p.audio.take(); n != 2*48000 {
				t.Errorf("%d bytes of audio", n)
			}
			p.send(`{"type":"input_audio_buffer.committed","item_id":"i2"}`)
			p.silence(time.Second)
			if n := p.audio.take(); n != 0 { // it belongs to the next turn, which has to wait for this response
				t.Errorf("%d bytes of audio", n)
			}
			p.send(said("i3", "Yes.")...)
			p.silence(time.Second)
			if n := p.audio.take(); n != 4800 {
				t.Errorf("%d bytes of audio", n)
			}
		}))
		s, err := realtime.Connect(t.Context(), talker(), m, realtime.Configure(realtime.Options{Turns: realtime.Turns{Manual: true}, NoTranscript: true}))
		must(t, err)
		w := follow(t, s)
		must(t, s.Send(t.Context(), llm.Text("Hello.")))
		time.Sleep(500 * time.Millisecond)
		s.Write(make([]byte, 2*48000))
		must(t, s.Commit(t.Context()))
		if err := s.Commit(t.Context()); !errors.Is(err, llm.ErrInvalidRequest) {
			t.Errorf("Commit without audio: %v", err)
		}
		s.Write(make([]byte, 4800))
		w.until(1, "said Yes.")
		time.Sleep(2 * time.Second)
		must(t, s.Close())
	})
}

func TestFilesOfTools(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		photo := tool.New("photo", "Takes a photo.", func(context.Context, struct{}) (*llm.File, error) {
			return llm.Data([]byte("GIF89a"), "image/gif"), nil
		})
		m := connected(realtime.OpenAI{}, provider(t, func(p peer) {
			p.setsUp()
			p.expect(`"Look."`)
			p.expect(`"response.create"`)
			p.send(`{"type":"response.created"}`, `{"type":"response.function_call_arguments.done","call_id":"c1","name":"photo","arguments":"{}"}`,
				`{"type":"response.done","response":{"status":"completed"}}`)
			p.expect(`"function_call_output"`, `"c1"`)
			p.expect(`"input_text"`, `"The files that photo has returned:"`, `"input_image"`)
			p.expect(`"response.create"`)
			p.send(said("i1", "A cat.")...)
		}))
		s, err := realtime.Connect(t.Context(), talker(agent.Tools(photo)), m)
		must(t, err)
		w := follow(t, s)
		must(t, s.Send(t.Context(), llm.Text("Look.")))
		w.until(1, "said A cat.")
		must(t, s.Close())
	})
}

func TestPrices(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		run := func(model string) (cost float64, troubles int) {
			m := connected(realtime.OpenAI{Model: model}, provider(t, func(p peer) {
				p.setsUp()
				for range 2 {
					p.expect(`"Hello."`)
					p.expect(`"response.create"`)
					p.send(said("i1", "Hi.")...)
				}
			}))
			s, err := realtime.Connect(t.Context(), talker(), m, realtime.Configure(realtime.Options{Prices: pricing.Default()}))
			must(t, err)
			w := follow(t, s)
			for i := range 2 {
				must(t, s.Send(t.Context(), llm.Text("Hello.")))
				w.until(i+1, "said Hi.")
			}
			must(t, s.Close())
			w.finish()
			res, err := s.Result()
			must(t, err)
			return res.Usage.Cost, len(w.all("trouble"))
		}
		if cost, n := run("gpt-realtime-2"); cost <= 0 || n != 0 {
			t.Errorf("cost %v with %d troubles", cost, n)
		}
		if cost, n := run("my-own-model"); cost != 0 || n != 1 {
			t.Errorf("cost %v with %d troubles", cost, n)
		}
	})
}

// Some models cannot say where in the audio the speech is.
func TestRecordingWithoutOffsets(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		m := connected(realtime.XAI{}, provider(t, func(p peer) {
			p.setsUp()
			time.Sleep(time.Second)
			p.send(`{"type":"input_audio_buffer.speech_started"}`)
			time.Sleep(time.Second)
			p.send(`{"type":"input_audio_buffer.speech_stopped"}`, `{"type":"input_audio_buffer.committed","item_id":"i1"}`)
			p.send(said("i2", "Yes.")...)
		}))
		s, err := realtime.Connect(t.Context(), talker(), m, realtime.Configure(realtime.Options{KeepAudio: true, NoTranscript: true}))
		must(t, err)
		w := follow(t, s)
		for range 20 {
			s.Write(make([]byte, 4800))
			time.Sleep(100 * time.Millisecond)
		}
		w.until(1, "said Yes.")
		must(t, s.Close())
		res, _ := s.Result()
		u := res.Conversation.Messages[0].(*llm.Request).Parts[0].(*llm.UserPart)
		if f, ok := u.Content[len(u.Content)-1].(*llm.File); !ok || len(f.Data) < 44+48000 || len(f.Data) > 44+48000*8/5 {
			t.Errorf("content %v", u.Content)
		}
	})
}

// The result of a tool has a file that the model cannot read. It gets the rest,
// also when it learns the conversation again.
func TestUnreadableFiles(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		const note = `Here it is.\n(There is a file here that you cannot read: application/pdf.)`
		invoice := tool.New("invoice", "Gets the invoice.", func(context.Context, struct{}) (tool.Result, error) {
			return tool.Result{Value: "Here it is.", Files: []*llm.File{llm.Data([]byte("%PDF-1.4"), "application/pdf")}}, nil
		})
		m := connected(realtime.OpenAI{}, provider(t, func(p peer) {
			p.setsUp()
			p.expect(`"My invoice."`)
			p.expect(`"response.create"`)
			p.send(`{"type":"response.created"}`, `{"type":"response.function_call_arguments.done","call_id":"c1","name":"invoice","arguments":"{}"}`,
				`{"type":"response.done","response":{"status":"completed"}}`)
			p.expect(`"function_call_output"`, `"c1"`, note)
			p.expect(`"response.create"`)
			p.send(said("i1", "There it is.")...)
			time.Sleep(time.Second)
			p.ws.CloseNow()
		}, func(p peer) {
			p.setsUp()
			p.expect(`"My invoice."`)
			p.expect(`"function_call"`)
			p.expect(`"function_call_output"`, note)
			p.expect(`"There it is."`)
			p.silence(time.Second)
		}))
		s, err := realtime.Connect(t.Context(), talker(agent.Tools(invoice)), m)
		must(t, err)
		w := follow(t, s)
		must(t, s.Send(t.Context(), llm.Text("My invoice.")))
		w.until(1, "reconnected")
		time.Sleep(2 * time.Second)
		must(t, s.Close())
		w.finish()
		if got := w.all("trouble"); len(got) != 1 || !strings.Contains(got[0], "application/pdf") {
			t.Errorf("troubles %q", got)
		}
		if _, err := s.Result(); err != nil {
			t.Error(err)
		}
	})
}

// The transcript of what the person said comes in pieces, before and after the
// end of a response.
func TestTranscriptDuringResponse(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		m := connected(realtime.OpenAI{}, provider(t, func(p peer) {
			p.setsUp()
			p.send(`{"type":"input_audio_buffer.speech_started"}`, `{"type":"input_audio_buffer.speech_stopped"}`, `{"type":"input_audio_buffer.committed","item_id":"u1"}`,
				`{"type":"response.created","response":{"id":"r1"}}`,
				`{"type":"conversation.item.input_audio_transcription.delta","item_id":"u1","delta":"My name is"}`,
				`{"type":"response.done","response":{"id":"r1","status":"completed"}}`,
				`{"type":"conversation.item.input_audio_transcription.delta","item_id":"u1","delta":" Alice."}`)
		}))
		s, err := realtime.Connect(t.Context(), talker(), m)
		must(t, err)
		w := follow(t, s)
		w.until(1, "hearing My name is Alice.")
		must(t, s.Close())
	})
}

// The provider refuses something the application has sent. That must not make the
// model respond again to what it has responded to.
func TestRefusedItem(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		const added = `{"type":"conversation.item.added","item":{"id":"i1","type":"message","role":"user","content":[{"type":"input_text"}]}}`
		m := connected(realtime.OpenAI{}, provider(t, func(p peer) {
			p.setsUp()
			p.expect(`"Nonsense."`)
			p.send(`{"type":"error","error":{"type":"invalid_request_error","message":"No.","param":"item.content[0].text"}}`)
			p.expect(`"Hello."`)
			p.expect(`"response.create"`)
			p.expect(`"Hello?"`)
			p.send(added, added)
			p.send(said("i2", "Hi.")...)
			p.silence(time.Minute)
		}))
		s, err := realtime.Connect(t.Context(), talker(), m)
		must(t, err)
		w := follow(t, s)
		must(t, s.Add(t.Context(), llm.Text("Nonsense.")))
		w.until(1, "trouble")
		must(t, s.Send(t.Context(), llm.Text("Hello.")))
		must(t, s.Send(t.Context(), llm.Text("Hello?")))
		w.until(1, "said Hi.")
		time.Sleep(2 * time.Minute)
		must(t, s.Close())
	})
}

// The provider does not read on before somebody has read what it says, which only
// shows with a network that can hold no more than a part of the history.
func TestLongHistory(t *testing.T) {
	const n = 200
	text := strings.Repeat("Hello. ", 10000)
	server := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		ws, err := websocket.Accept(w, r, nil)
		if err != nil {
			t.Error(err)
			return
		}
		defer ws.CloseNow()
		ws.SetReadLimit(1 << 20)
		send := func(m string) { ws.Write(r.Context(), websocket.MessageText, []byte(m)) }
		send(`{"type":"session.created"}`)
		for items := 0; ; {
			_, data, err := ws.Read(r.Context())
			if err != nil {
				return
			}
			var m struct {
				Type string `json:"type"`
			}
			if err := jsonx.Unmarshal(data, &m); err != nil {
				t.Error(err)
			}
			switch m.Type {
			case "session.update":
				send(`{"type":"session.updated"}`)
			case "response.create":
				if items != n {
					t.Errorf("%d items", items)
				}
				for _, m := range said("a", "Well.") {
					send(m)
				}
			case "conversation.item.create":
				items++
				send(`{"type":"conversation.item.added","item":{"id":"i","type":"message","role":"user","content":[{"type":"input_text","text":"` + text + `"}]}}`)
			}
		}
	}))
	server.Config.ConnContext = func(ctx context.Context, c net.Conn) context.Context {
		c.(*net.TCPConn).SetReadBuffer(1 << 16)
		c.(*net.TCPConn).SetWriteBuffer(1 << 16)
		return ctx
	}
	server.Start()
	defer server.Close()
	var h llm.History
	for range n {
		h = append(h, llm.UserText(text))
	}
	ctx, cancel := context.WithTimeout(t.Context(), patience)
	defer cancel()
	s, err := realtime.Connect(ctx, talker(), realtime.OpenAI{Client: openai.Client{Key: "secret", BaseURL: server.URL}}, agent.Continue(agent.Conversation{Messages: h}))
	must(t, err)
	w := follow(t, s)
	w.until(1, "said Well.") // to the last message
	must(t, s.Close())
}

func TestGeminiEdges(t *testing.T) {
	gemini := func(t *testing.T, p ...func(peer)) realtime.Model {
		return connected(realtime.Gemini{}, provider(t, p...))
	}

	virtually(t, "image that cannot be fetched", func(t *testing.T) {
		gone := &llm.File{MediaType: "image/png", URL: "http://127.0.0.1:1/cat.png"}
		photo := tool.New("photo", "Takes a photo.", func(context.Context, struct{}) (tool.Result, error) {
			return tool.Result{Value: "Cheese.", Files: []*llm.File{gone}}, nil
		})
		const note = `Cheese.\n(There is a file here that you cannot read: image/png.)`
		m := gemini(t, func(p peer) {
			p.setsUpGemini()
			p.expect(`"Take one."`)
			p.send(`{"toolCall":{"functionCalls":[{"id":"c1","name":"photo"}]}}`)
			p.expect(`"toolResponse"`, note)
			p.send(geminiSays("Nice.", time.Second)...)
			p.send(geminiDone)
			time.Sleep(time.Second)
			p.ws.CloseNow()
		}, func(p peer) {
			p.setsUpGemini()
			p.expect(`Cheese."}`, `(There is a file here that you cannot read: image/png.)`)
			p.silence(time.Second)
		})
		s, err := realtime.Connect(t.Context(), talker(agent.Tools(photo)), m)
		must(t, err)
		w := follow(t, s)
		if err := s.Send(t.Context(), llm.Text("What is this?"), gone); !errors.Is(err, llm.ErrInvalidRequest) {
			t.Errorf("Send: %v", err)
		}
		if err := s.Show(t.Context(), gone); !errors.Is(err, llm.ErrInvalidRequest) {
			t.Errorf("Show: %v", err)
		}
		must(t, s.Send(t.Context(), llm.Text("Take one.")))
		w.until(1, "reconnected")
		time.Sleep(2 * time.Second)
		must(t, s.Close())
		res, err := s.Result()
		must(t, err)
		want(t, res.Conversation.Messages, "user: Take one.", "call photo {}", "result c1:  Cheese.", "model: Nice.")
	})

	virtually(t, "message during a turn that waits", func(t *testing.T) {
		m := gemini(t, func(p peer) {
			p.setsUpGemini()
			p.expect(`"activityStart"`)
			p.expect(`"activityEnd"`)
			p.send(geminiSays("A long answer.", 3*time.Second)...)
			p.silence(3 * time.Second)
			p.send(geminiDone)
			p.expect(`"activityStart"`)
			p.expect(`"activityEnd"`)
			p.send(geminiSays("Another one.", time.Second)...)
			p.send(geminiDone)
			p.expect(`"The page Settings is open."`, `"turnComplete":false`)
			p.silence(time.Minute)
		})
		s, err := realtime.Connect(t.Context(), talker(), m, realtime.Configure(realtime.Options{Turns: realtime.Turns{Manual: true}}))
		must(t, err)
		w := follow(t, s)
		s.Write(seconds(1))
		must(t, s.Commit(t.Context()))
		time.Sleep(time.Second) // the model speaks
		s.Write(seconds(1))
		must(t, s.Add(t.Context(), llm.Text("The page Settings is open.")))
		must(t, s.Commit(t.Context()))
		w.until(1, "said Another one.")
		time.Sleep(2 * time.Minute)
		must(t, s.Close())
	})

	virtually(t, "interrupted before it began", func(t *testing.T) {
		m := gemini(t, func(p peer) {
			p.setsUpGemini()
			p.expect(`"Hello."`) // which Gemini does not respond to
			p.expect(`"Hello?"`)
			p.send(geminiSays("Here I am.", time.Second)...)
			p.send(geminiDone)
		})
		s, err := realtime.Connect(t.Context(), talker(), m)
		must(t, err)
		w := follow(t, s)
		must(t, s.Send(t.Context(), llm.Text("Hello.")))
		time.Sleep(time.Second)
		must(t, s.Interrupt(t.Context()))
		time.Sleep(time.Minute)
		must(t, s.Send(t.Context(), llm.Text("Hello?")))
		w.until(1, "said Here I am.")
		must(t, s.Close())
	})
}
