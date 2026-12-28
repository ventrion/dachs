package realtime

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"path"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/internal/httpx"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
)

// Answer starts a conversation with somebody in a browser who sends and gets
// the audio through WebRTC, directly to and from the provider. offer is the SDP
// that the browser has made for its RTCPeerConnection; the answer goes back to
// it. The session controls the call: it runs the tools, keeps the history and
// ends the call when it is closed. Its Write does not work, and its Read has
// nothing to return. If the person interrupts the model, the history has all of
// the text, because the provider only says for how long they have heard it.
//
// The context is that of the session, as with [Connect], and so must not be the
// one of the HTTP request that has brought the offer. The model has to be an
// [OpenAI] or [Azure].
func Answer[O any](ctx context.Context, a *agent.Agent[O], m Model, offer string, opts ...agent.Option) (s *Session[O], answer string, err error) {
	c, ok := m.(interface {
		call(ctx context.Context, c *Config, offer string) (answer string, m Model, err error)
	})
	if !ok {
		return nil, "", llmUnsupported("WebRTC with this model")
	}
	first := &starter{Model: m}
	first.connect = func(ctx context.Context, config *Config) (Conn, error) {
		var call Model
		if answer, call, err = c.call(ctx, config, offer); err != nil {
			return nil, err
		}
		first.Model, first.connect = call, nil
		return call.Connect(ctx, config)
	}
	if s, err = Connect(ctx, a, first, opts...); err != nil {
		if first.connect == nil { // nobody would control the call
			ctx, cancel := context.WithTimeout(context.WithoutCancel(ctx), hangUpTimeout)
			defer cancel()
			first.hangUp(ctx)
		}
		return nil, "", err
	}
	return s, answer, nil
}

// Secret returns a key with which a browser can talk to the model by itself. It
// is bound to the instructions, tools and settings of the agent. What the
// browser does with it is up to the browser: the agent does not run, so nothing
// answers its tool calls unless a session is connected to the call, with the
// field Call of the model. ttl is how long the key can be used to connect; 0
// leaves that to the provider.
//
// The model has to be an [OpenAI], [Azure], [ElevenLabs] or [Gemini], but not on
// Google Cloud. A key of xAI cannot be bound to anything.
func Secret[O any](ctx context.Context, a *agent.Agent[O], m Model, ttl time.Duration, opts ...agent.Option) (key string, expires time.Time, err error) {
	c, ok := m.(interface {
		secret(ctx context.Context, c *Config, ttl time.Duration) (string, time.Time, error)
	})
	if !ok {
		return "", time.Time{}, llmUnsupported("keys for browsers with this model")
	}
	enough := errors.New("the agent has said how it wants to talk")
	_, err = Connect(ctx, a, &starter{Model: m, connect: func(ctx context.Context, config *Config) (Conn, error) {
		if len(config.Prompt.Messages) > 0 {
			return nil, llmUnsupported("a key for a conversation that has already begun")
		}
		if key, expires, err = c.secret(ctx, config, ttl); err != nil {
			return nil, err
		}
		return nil, enough
	}}, opts...)
	if errors.Is(err, enough) {
		err = nil
	}
	return key, expires, err
}

// starter is a model whose first connection is made in another way.
type starter struct {
	Model
	connect func(context.Context, *Config) (Conn, error)
}

func (s *starter) Connect(ctx context.Context, c *Config) (Conn, error) {
	if s.connect != nil {
		return s.connect(ctx, c)
	}
	return s.Model.Connect(ctx, c)
}

func (s *starter) hangUp(ctx context.Context) error {
	if c, ok := s.Model.(interface{ hangUp(context.Context) error }); ok {
		return c.hangUp(ctx)
	}
	return nil
}

// The following methods of the models implement [Answer], [Secret] and the end
// of calls. The value of Call does not matter to them, only that there is one.

func (m OpenAI) call(ctx context.Context, c *Config, offer string) (string, Model, error) {
	m.Call = "new"
	session, err := m.offer(c, openAITranscriber)
	if err != nil {
		return "", nil, err
	}
	form := httpx.NewForm()
	form.Field("sdp", offer)
	form.Field("session", string(jsonx.MustMarshal(session)))
	r, err := form.Request(httpx.Request{Header: http.Header{"Accept": {"application/sdp"}}, Model: m.name()})
	if err != nil {
		return "", nil, err
	}
	answer, id, err := place(ctx, openAIClient(m.Client), r)
	m.Call = id
	return answer, m, err
}

func (m OpenAI) secret(ctx context.Context, c *Config, ttl time.Duration) (string, time.Time, error) {
	m.Call = "new"
	session, err := m.offer(c, openAITranscriber)
	if err != nil {
		return "", time.Time{}, err
	}
	return mint(ctx, openAIClient(m.Client), m.name(), session, ttl)
}

func (m OpenAI) hangUp(ctx context.Context) error {
	return hangUp(ctx, openAIClient(m.Client), m.name(), m.Call)
}

// offer returns the session for a call.
func (m OpenAI) offer(c *Config, transcriber string) (object, error) {
	session, err := m.dialect(&c.Options, transcriber).session(c.Prompt, false)
	if err != nil {
		return nil, err
	}
	session["model"] = m.name()
	return session, nil
}

func (m Azure) call(ctx context.Context, c *Config, offer string) (string, Model, error) {
	client, err := azureClient(m.Client)
	if err != nil {
		return "", nil, err
	}
	key, _, err := m.secret(ctx, c, 0)
	if err != nil {
		return "", nil, err
	}
	// Azure does not accept any other key here.
	client.Authorize = httpx.Bearer(key)
	answer, id, err := place(ctx, client, httpx.Request{Query: url.Values{"webrtcfilter": {"on"}}, Body: []byte(offer), Type: "application/sdp", Model: m.model().name()})
	m.Call = id
	return answer, m, err
}

func (m Azure) secret(ctx context.Context, c *Config, ttl time.Duration) (string, time.Time, error) {
	client, err := azureClient(m.Client)
	if err != nil {
		return "", time.Time{}, err
	}
	m.Call = "new"
	session, err := m.model().offer(c, azureTranscriber)
	if err != nil {
		return "", time.Time{}, err
	}
	return mint(ctx, client, m.model().name(), session, ttl)
}

func (m Azure) hangUp(ctx context.Context) error {
	if m.Call == "" {
		return nil
	}
	client, err := azureClient(m.Client)
	if err != nil {
		return err
	}
	return hangUp(ctx, client, m.model().name(), m.Call)
}

func (m ElevenLabs) secret(ctx context.Context, c *Config, ttl time.Duration) (string, time.Time, error) {
	session, err := m.dialect(&c.Options).session(c.Prompt, false)
	if err != nil {
		return "", time.Time{}, err
	}
	return mint(ctx, m.client(), m.name(), session, ttl)
}

// place starts a call and returns the SDP that answers the browser, and the ID
// of the call.
func place(ctx context.Context, client *httpx.Client, r httpx.Request) (answer, id string, err error) {
	r.Path = "/realtime/calls"
	resp, err := client.Do(ctx, r)
	if err != nil {
		return "", "", err
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return "", "", err
	}
	if at, err := url.Parse(resp.Header.Get("Location")); err == nil && path.Base(path.Dir(at.Path)) == "calls" {
		return string(body), path.Base(at.Path), nil
	}
	return "", "", &llm.APIError{Provider: client.Provider, Model: r.Model, Kind: llm.ErrBadResponse, Message: "the response does not say which call was started"}
}

// mint creates a key for a session.
func mint(ctx context.Context, client *httpx.Client, model string, session object, ttl time.Duration) (string, time.Time, error) {
	body := object{"session": session}
	if ttl > 0 {
		body["expires_after"] = object{"anchor": "created_at", "seconds": int(ttl.Seconds())}
	}
	var out struct {
		Value   string `json:"value"`
		Expires int64  `json:"expires_at"`
	}
	if _, err := client.JSON(ctx, httpx.Request{Path: "/realtime/client_secrets", Body: body, Model: model}, &out); err != nil {
		return "", time.Time{}, err
	}
	if out.Value == "" {
		return "", time.Time{}, &llm.APIError{Provider: client.Provider, Model: model, Kind: llm.ErrBadResponse, Message: "the response has no key"}
	}
	return out.Value, time.Unix(out.Expires, 0), nil
}

func hangUp(ctx context.Context, client *httpx.Client, model, call string) error {
	if call == "" {
		return nil
	}
	resp, err := client.Do(ctx, httpx.Request{Path: "/realtime/calls/" + url.PathEscape(call) + "/hangup", Model: model})
	if e, ok := errors.AsType[*llm.APIError](err); ok && e.Code == "call_id_not_found" {
		return nil // it has ended already
	}
	if err != nil {
		return fmt.Errorf("ending the call: %w", err)
	}
	return resp.Body.Close()
}
