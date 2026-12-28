package realtime_test

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/provider/compat"
	"github.com/ventrion/dachs/provider/google"
	"github.com/ventrion/dachs/provider/openai"
	"github.com/ventrion/dachs/provider/xai"
	"github.com/ventrion/dachs/realtime"
)

func body(t *testing.T, r *http.Request) (m object) {
	data, err := io.ReadAll(r.Body)
	must(t, err)
	must(t, jsonx.Unmarshal(data, &m))
	return m
}

func (p peer) setsUp() object {
	p.Helper()
	if p.r.URL.Query().Get("call_id") == "" {
		p.send(`{"type":"session.created"}`)
	}
	m := p.expect(`"session.update"`)
	p.send(`{"type":"session.updated"}`)
	s, _ := m["session"].(object)
	return s
}

// said are the events of a response, except for the audio.
func said(id, text string) []string {
	return []string{
		`{"type":"response.created","response":{"id":"resp_` + id + `"}}`,
		fmt.Sprintf(`{"type":"response.output_audio_transcript.delta","item_id":%q,"delta":%q}`, id, text),
		fmt.Sprintf(`{"type":"response.output_audio_transcript.done","item_id":%q,"transcript":%q}`, id, text),
		`{"type":"response.done","response":{"id":"resp_` + id + `","status":"completed","usage":{"input_tokens":10,"output_tokens":5}}}`,
	}
}

func TestAnswer(t *testing.T) {
	const call = "rtc_u2_E4xw9V7Wm6BbwNyTjXvsL"
	var ended []string
	place := func(t *testing.T) http.HandlerFunc {
		return func(w http.ResponseWriter, r *http.Request) {
			if a := r.Header.Get("Authorization"); a != "Bearer secret" {
				t.Errorf("%s with %q", r.URL, a)
			}
			switch r.URL.Path {
			case "/v1/realtime/calls":
				must(t, r.ParseMultipartForm(1<<20))
				if r.FormValue("sdp") != "v=0 offer" {
					t.Errorf("form %v", r.Form)
				}
				var s object
				must(t, jsonx.Unmarshal([]byte(r.FormValue("session")), &s))
				if s["model"] != "gpt-realtime" || s["type"] != "realtime" || s["instructions"] != "Answer in two words." ||
					s["audio"].(object)["output"].(object)["voice"] != "cedar" {
					t.Errorf("session %v", s)
				}
				w.Header().Set("Location", "/v1/realtime/calls/"+call)
				w.WriteHeader(http.StatusCreated)
				io.WriteString(w, "v=0 answer")
			case "/v1/realtime/calls/" + call + "/hangup":
				ended = append(ended, call)
			default:
				t.Errorf("%s %s", r.Method, r.URL)
			}
		}
	}
	model := func(c *http.Client) realtime.OpenAI {
		return realtime.OpenAI{Model: "gpt-realtime", Voice: "cedar", Client: openai.Client{Key: "secret", BaseURL: "https://openai.test/v1", HTTP: c}}
	}
	brief := talker(agent.Instructions("Answer in two words."))

	virtually(t, "conversation", func(t *testing.T) {
		ended = nil
		m := model(service(t, place(t), func(p peer) {
			if q := p.r.URL.Query(); q.Get("call_id") != call || q.Get("model") != "" {
				t.Errorf("query %v", q)
			}
			p.setsUp()
			p.send(`{"type":"input_audio_buffer.speech_started","audio_start_ms":500}`, `{"type":"input_audio_buffer.speech_stopped","audio_end_ms":1500}`,
				`{"type":"input_audio_buffer.committed","item_id":"i1"}`,
				`{"type":"conversation.item.input_audio_transcription.completed","item_id":"i1","transcript":"Count."}`)
			p.send(said("i2", "One two three four.")...)
			p.send(`{"type":"output_audio_buffer.started"}`)
			time.Sleep(time.Second)
			// The person interrupts, and OpenAI knows how much they have heard.
			p.send(`{"type":"input_audio_buffer.speech_started","audio_start_ms":4000}`)
			p.send(`{"type":"conversation.item.truncated","item_id":"i2","audio_end_ms":900}`, `{"type":"output_audio_buffer.cleared"}`)
			p.send(`{"type":"input_audio_buffer.speech_stopped","audio_end_ms":5000}`, `{"type":"input_audio_buffer.committed","item_id":"i3"}`,
				`{"type":"conversation.item.input_audio_transcription.completed","item_id":"i3","transcript":"Stop."}`)
			p.send(said("i4", "All right.")...)
			time.Sleep(time.Second)
			p.send(`{"type":"output_audio_buffer.stopped"}`)
		}))
		s, answer, err := realtime.Answer(t.Context(), brief, m, "v=0 offer")
		must(t, err)
		if answer != "v=0 answer" {
			t.Errorf("answer %q", answer)
		}
		if _, err := s.Write(make([]byte, 100)); !errors.Is(err, llm.ErrUnsupported) {
			t.Errorf("Write: %v", err)
		}
		w := follow(t, s)
		w.until(1, "said All right.")
		must(t, s.Close())
		res, _ := s.Result()
		want(t, res.Conversation.Messages, "user: Count.", "model: One two three four. /900ms/ (interrupted)", "user: Stop.", "model: All right.")
		if len(ended) != 1 {
			t.Errorf("the call has ended %d times", len(ended))
		}
	})

	virtually(t, "no control", func(t *testing.T) {
		ended = nil
		m := model(service(t, place(t), func(p peer) {
			p.expect("session.update")
			p.send(`{"type":"error","error":{"type":"invalid_request_error","code":"unknown_parameter","message":"What?"}}`)
		}))
		_, _, err := realtime.Answer(t.Context(), brief, m, "v=0 offer")
		if e, ok := errors.AsType[*llm.APIError](err); !ok || e.Code != "unknown_parameter" || !errors.Is(err, llm.ErrInvalidRequest) {
			t.Errorf("error %v", err)
		}
		if len(ended) != 1 {
			t.Errorf("the call has ended %d times", len(ended))
		}
	})

	virtually(t, "refused", func(t *testing.T) {
		m := model(service(t, func(w http.ResponseWriter, r *http.Request) {
			http.Error(w, `{"error":{"message":"No such model.","code":"model_not_found"}}`, http.StatusNotFound)
		}))
		if _, _, err := realtime.Answer(t.Context(), brief, m, "v=0 offer"); !errors.Is(err, llm.ErrNotFound) {
			t.Errorf("error %v", err)
		}
	})

	virtually(t, "strange answer", func(t *testing.T) {
		m := model(service(t, func(w http.ResponseWriter, r *http.Request) { io.WriteString(w, "v=0 answer") }))
		if _, _, err := realtime.Answer(t.Context(), brief, m, "v=0 offer"); !errors.Is(err, llm.ErrBadResponse) {
			t.Errorf("error %v", err)
		}
	})

	virtually(t, "azure", func(t *testing.T) {
		var steps []string
		m := realtime.Azure{Model: "gpt-realtime", Client: compat.Azure{Endpoint: "https://azure.test", Key: "secret", HTTP: service(t, func(w http.ResponseWriter, r *http.Request) {
			steps = append(steps, r.URL.String()+" "+r.Header.Get("Api-Key")+r.Header.Get("Authorization"))
			switch r.URL.Path {
			case "/openai/v1/realtime/client_secrets":
				if s, _ := body(t, r)["session"].(object); s["instructions"] != "Answer in two words." || s["model"] != "gpt-realtime" {
					t.Errorf("session %v", s)
				}
				io.WriteString(w, `{"value":"ek_1","expires_at":1784852564}`)
			case "/openai/v1/realtime/calls":
				if data, _ := io.ReadAll(r.Body); string(data) != "v=0 offer" || r.Header.Get("Content-Type") != "application/sdp" {
					t.Errorf("offer %q", data)
				}
				w.Header().Set("Location", "https://azure.test/openai/v1/realtime/calls/rtc_1")
				w.WriteHeader(http.StatusCreated)
				io.WriteString(w, "v=0 answer")
			}
		}, func(p peer) {
			steps = append(steps, p.r.URL.String()+" "+p.r.Header.Get("Api-Key"))
			p.setsUp()
			p.hangUp(1000, "") // as the person does
		})}}
		s, answer, err := realtime.Answer(t.Context(), brief, m, "v=0 offer")
		must(t, err)
		_, err = s.Result()
		must(t, err)
		if answer != "v=0 answer" {
			t.Errorf("answer %q", answer)
		}
		if got, want := strings.Join(steps, "\n"), strings.Join([]string{
			"/openai/v1/realtime/client_secrets secret", "/openai/v1/realtime/calls?webrtcfilter=on Bearer ek_1",
			"/openai/v1/realtime?call_id=rtc_1 secret", "/openai/v1/realtime/calls/rtc_1/hangup secret"}, "\n"); got != want {
			t.Errorf("requests:\n%s\nwant:\n%s", got, want)
		}
	})

	if _, _, err := realtime.Answer(t.Context(), brief, realtime.XAI{}, "v=0 offer"); !errors.Is(err, llm.ErrUnsupported) {
		t.Errorf("error %v", err)
	}
}

func TestSecret(t *testing.T) {
	brief := talker(agent.Instructions("Be brief."), agent.Tools(weather))
	var got object
	answer := ""
	client := func(t *testing.T) *http.Client {
		return service(t, func(w http.ResponseWriter, r *http.Request) {
			got = body(t, r)
			got["path"], got["key"] = r.URL.Path, r.Header.Get("Authorization")+r.Header.Get("X-Goog-Api-Key")+r.Header.Get("Xi-Api-Key")
			io.WriteString(w, answer)
		})
	}
	virtually(t, "openai", func(t *testing.T) {
		answer = `{"value":"ek_scrubbed","expires_at":1784852564}`
		m := realtime.OpenAI{Model: "gpt-realtime", Voice: "marin", Client: openai.Client{Key: "secret", BaseURL: "https://openai.test/v1", HTTP: client(t)}}
		key, expires, err := realtime.Secret(t.Context(), brief, m, time.Minute)
		must(t, err)
		if key != "ek_scrubbed" || expires.Unix() != 1784852564 {
			t.Errorf("key %s until %v", key, expires)
		}
		s, _ := got["session"].(object)
		if got["path"] != "/v1/realtime/client_secrets" || fmt.Sprint(got["expires_after"]) != "map[anchor:created_at seconds:60]" ||
			s["instructions"] != "Be brief." || len(s["tools"].([]any)) != 1 || got["key"] != "Bearer secret" {
			t.Errorf("request %v", got)
		}

		answer = `{}`
		if _, _, err := realtime.Secret(t.Context(), brief, m, 0); !errors.Is(err, llm.ErrBadResponse) || got["expires_after"] != nil {
			t.Errorf("error %v, request %v", err, got)
		}
		if _, _, err := realtime.Secret(t.Context(), brief, m, 0, alice); !errors.Is(err, llm.ErrUnsupported) {
			t.Errorf("error %v", err)
		}
	})
	virtually(t, "elevenlabs", func(t *testing.T) {
		answer = `{"value":"ek_1","expires_at":1784852564}`
		key, _, err := realtime.Secret(t.Context(), brief, realtime.ElevenLabs{Key: "secret", HTTP: client(t)}, 0)
		must(t, err)
		if s, _ := got["session"].(object); key != "ek_1" || s["model"] != "eleven_realtime_v1_mini" || got["path"] != "/v1/convai/realtime/client_secrets" || got["key"] != "secret" {
			t.Errorf("key %s, request %v", key, got)
		}
	})
	virtually(t, "gemini", func(t *testing.T) {
		answer = `{"name":"auth_tokens/1"}`
		m := realtime.Gemini{Client: google.Client{Key: "secret", HTTP: client(t)}}
		key, expires, err := realtime.Secret(t.Context(), brief, m, time.Hour)
		must(t, err)
		s, _ := got["bidiGenerateContentSetup"].(object)
		if key != "auth_tokens/1" || time.Until(expires) != time.Hour || got["path"] != "/v1beta/auth_tokens" || got["key"] != "secret" ||
			got["newSessionExpireTime"] != "2000-01-01T01:00:00Z" || s["model"] != "models/gemini-4-live" || s["tools"] == nil {
			t.Errorf("key %s until %v, request %v", key, expires, got)
		}
		answer = `{}`
		if _, _, err := realtime.Secret(t.Context(), brief, m, 0); !errors.Is(err, llm.ErrBadResponse) {
			t.Errorf("error %v", err)
		}
	})
	cloud := google.Client{Project: "p", Token: func(context.Context) (string, error) { return "", nil }}
	for _, m := range []realtime.Model{realtime.XAI{Client: xai.Client{Key: "secret"}}, realtime.Gemini{Client: cloud}} {
		if _, _, err := realtime.Secret(t.Context(), brief, m, 0); !errors.Is(err, llm.ErrUnsupported) {
			t.Errorf("%T: %v", m, err)
		}
	}
	if _, _, err := realtime.Secret(t.Context(), brief, realtime.Azure{Client: compat.Azure{Endpoint: ":"}}, 0); err == nil {
		t.Error("no error")
	}
}
