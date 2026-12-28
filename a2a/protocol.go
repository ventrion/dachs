package a2a

import (
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"maps"
	"mime"
	"net/http"
	"slices"
	"strings"
	"time"

	"github.com/ventrion/dachs/internal/jsonrpc"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
)

// Version is the version of the protocol that this package speaks.
const Version = "1.0"

// CardPath is where the [Card] of an agent is found, below its address.
const CardPath = "/.well-known/agent-card.json"

const (
	versionHeader    = "A2A-Version"
	extensionsHeader = "A2A-Extensions"
	binding          = "JSONRPC"
)

// Card describes an agent to others.
type Card struct {
	Name        string `json:"name"`
	Description string `json:"description"`
	// Version is that of the agent, in any format.
	Version string `json:"version"`
	// Interfaces are the ways to reach the agent, the preferred one first.
	Interfaces       []Interface  `json:"supportedInterfaces"`
	Provider         *Provider    `json:"provider,omitzero"`
	DocumentationURL string       `json:"documentationUrl,omitzero"`
	IconURL          string       `json:"iconUrl,omitzero"`
	Capabilities     Capabilities `json:"capabilities"`
	// SecuritySchemes says how clients identify themselves, in the format of the
	// specification. This is a bearer token:
	//
	//	map[string]any{"token": map[string]any{
	//		"httpAuthSecurityScheme": map[string]any{"scheme": "Bearer"},
	//	}}
	SecuritySchemes map[string]any `json:"securitySchemes,omitempty"`
	// SecurityRequirements are alternatives. Each names the schemes that have to
	// be used together.
	SecurityRequirements []SecurityRequirement `json:"securityRequirements,omitempty"`
	// InputModes and OutputModes are media types.
	InputModes  []string `json:"defaultInputModes"`
	OutputModes []string `json:"defaultOutputModes"`
	Skills      []Skill  `json:"skills"`
	// Signatures are neither made nor verified by this package.
	Signatures []jsontext.Value `json:"signatures,omitempty"`
}

// Interface is a way to reach an agent.
type Interface struct {
	URL      string `json:"url"`
	Binding  string `json:"protocolBinding"` // "JSONRPC", "GRPC" or "HTTP+JSON"
	Version  string `json:"protocolVersion"`
	TenantID string `json:"tenant,omitzero"`
}

// Provider is who offers an agent.
type Provider struct {
	Organization string `json:"organization"`
	URL          string `json:"url"`
}

// Capabilities are optional parts of the protocol.
type Capabilities struct {
	Streaming         bool        `json:"streaming,omitzero"`
	PushNotifications bool        `json:"pushNotifications,omitzero"`
	ExtendedCard      bool        `json:"extendedAgentCard,omitzero"`
	Extensions        []Extension `json:"extensions,omitempty"`
}

// Extension is an addition to the protocol. Clients say which ones they use in
// the header A2A-Extensions.
type Extension struct {
	URI         string         `json:"uri"`
	Description string         `json:"description,omitzero"`
	Required    bool           `json:"required,omitzero"`
	Params      map[string]any `json:"params,omitempty"`
}

// SecurityRequirement lists security schemes by name, with the scopes needed.
type SecurityRequirement struct {
	Schemes map[string]Scopes `json:"schemes"`
}

// Scopes are what a client has to be allowed to do.
type Scopes struct {
	List []string `json:"list,omitempty"`
}

// Skill is something an agent can do.
type Skill struct {
	ID          string   `json:"id"`
	Name        string   `json:"name"`
	Description string   `json:"description"`
	Tags        []string `json:"tags"`
	Examples    []string `json:"examples,omitempty"`
	// InputModes and OutputModes replace those of the card.
	InputModes           []string              `json:"inputModes,omitempty"`
	OutputModes          []string              `json:"outputModes,omitempty"`
	SecurityRequirements []SecurityRequirement `json:"securityRequirements,omitempty"`
}

// String describes the agent in a way that suits the description of a tool.
func (c *Card) String() string {
	var b strings.Builder
	b.WriteString(c.Description)
	for _, s := range c.Skills {
		fmt.Fprintf(&b, "\n- %s: %s", s.Name, s.Description)
	}
	return strings.TrimSpace(b.String())
}

// Roles of a [Message].
const (
	RoleUser  = "ROLE_USER"  // the client
	RoleAgent = "ROLE_AGENT" // the server
)

// Message is something said by one side to the other.
type Message struct {
	// ID is chosen by the sender.
	ID string `json:"messageId"`
	// ContextID is the conversation the message belongs to, and TaskID the task.
	// Without the first, a new conversation begins, and without the second a new
	// task.
	ContextID string         `json:"contextId,omitzero"`
	TaskID    string         `json:"taskId,omitzero"`
	Role      string         `json:"role"`
	Parts     []Part         `json:"parts"`
	Metadata  map[string]any `json:"metadata,omitempty"`
	// Extensions are the URIs of extensions that say more about the message.
	Extensions []string `json:"extensions,omitempty"`
	// References are the IDs of tasks that the message is about.
	References []string `json:"referenceTaskIds,omitempty"`
}

// Text returns the text of a message.
func (m *Message) Text() string {
	if m == nil {
		return ""
	}
	return textOf(m.Parts)
}

// Part is a piece of a message or an artifact. It has one of Text, Raw, URL and
// Data.
type Part struct {
	Text string `json:"text,omitzero"`
	// Raw is the content of a file, and URL where one is.
	Raw []byte `json:"raw,omitempty"`
	URL string `json:"url,omitzero"`
	// Data is any JSON value.
	Data      jsontext.Value `json:"data,omitzero"`
	Filename  string         `json:"filename,omitzero"`
	MediaType string         `json:"mediaType,omitzero"`
	Metadata  map[string]any `json:"metadata,omitempty"`
}

// MarshalJSON encodes a part without content as one with an empty text.
func (p Part) MarshalJSON() ([]byte, error) {
	type plain Part
	if p.Raw == nil && p.URL == "" && p.Data == nil {
		return jsonx.Marshal(struct {
			Text string `json:"text"`
			plain
		}{p.Text, plain{Filename: p.Filename, MediaType: p.MediaType, Metadata: p.Metadata}})
	}
	return jsonx.Marshal(plain(p))
}

// FilePart returns a part with a file.
func FilePart(f *llm.File) Part {
	return Part{Raw: f.Data, URL: f.URL, Filename: f.Name, MediaType: f.MediaType}
}

// File returns the file of a part, or nil if it has none.
func (p Part) File() *llm.File {
	if p.Raw == nil && p.URL == "" {
		return nil
	}
	f := &llm.File{Data: p.Raw, URL: p.URL, Name: p.Filename, MediaType: p.MediaType}
	if f.MediaType == "" && f.Data != nil {
		f.MediaType = http.DetectContentType(f.Data)
	}
	return f
}

// The sizes of values are roughly how much memory they take.

func (p *Part) size() int {
	return weigh(p.Metadata, p.Text, p.URL, p.Filename, p.MediaType) + len(p.Raw) + len(p.Data)
}

func (m *Message) size() int {
	n := weigh(m.Metadata, m.ID, m.ContextID, m.TaskID) + weigh(nil, m.Extensions...) + weigh(nil, m.References...)
	for i := range m.Parts {
		n += m.Parts[i].size()
	}
	return n
}

func (a *Artifact) size() int {
	n := weigh(a.Metadata, a.ID, a.Name, a.Description) + weigh(nil, a.Extensions...)
	for i := range a.Parts {
		n += a.Parts[i].size()
	}
	return n
}

func (t *Task) size() int {
	n := weigh(t.Metadata, t.ID, t.ContextID)
	for i := range t.Artifacts {
		n += t.Artifacts[i].size()
	}
	for i := range t.History {
		n += t.History[i].size()
	}
	if t.Status.Message != nil {
		n += t.Status.Message.size()
	}
	return n
}

func weigh(metadata map[string]any, texts ...string) int {
	n := 100
	for _, s := range texts {
		n += 16 + len(s)
	}
	if metadata != nil {
		data, _ := jsonx.Marshal(metadata)
		n += 10 * len(data) // small values take much more than their text
	}
	return n
}

func textOf(parts []Part) string {
	var texts []string
	for _, p := range parts {
		if p.Text != "" {
			texts = append(texts, p.Text)
		}
	}
	return strings.Join(texts, "\n")
}

// Artifact is a result of a task.
type Artifact struct {
	ID          string         `json:"artifactId"`
	Name        string         `json:"name,omitzero"`
	Description string         `json:"description,omitzero"`
	Parts       []Part         `json:"parts"`
	Metadata    map[string]any `json:"metadata,omitempty"`
	Extensions  []string       `json:"extensions,omitempty"`
}

// Text returns the text of an artifact.
func (a *Artifact) Text() string { return textOf(a.Parts) }

// State says how far a task is.
type State string

// States of a [Task].
const (
	Submitted     State = "TASK_STATE_SUBMITTED"
	Working       State = "TASK_STATE_WORKING"
	InputRequired State = "TASK_STATE_INPUT_REQUIRED" // waits for a message of the client
	AuthRequired  State = "TASK_STATE_AUTH_REQUIRED"  // waits for credentials
	Completed     State = "TASK_STATE_COMPLETED"
	Failed        State = "TASK_STATE_FAILED"
	Canceled      State = "TASK_STATE_CANCELED"
	Rejected      State = "TASK_STATE_REJECTED" // the agent does not want to do it
)

var states = []State{Submitted, Working, InputRequired, AuthRequired, Completed, Failed, Canceled, Rejected}

// Final reports whether nothing will happen to a task any more.
func (s State) Final() bool {
	return s == Completed || s == Failed || s == Canceled || s == Rejected
}

// Waiting reports whether a task needs something from the client.
func (s State) Waiting() bool { return s == InputRequired || s == AuthRequired }

// Status is the state of a task at some time.
type Status struct {
	State State `json:"state"`
	// Message says more about the state, such as what the agent needs to know.
	Message *Message  `json:"message,omitzero"`
	Time    time.Time `json:"timestamp,omitzero"`
}

// MarshalJSON writes the time the way the protocol wants it.
func (s Status) MarshalJSON() ([]byte, error) {
	v := struct {
		State   State    `json:"state"`
		Message *Message `json:"message,omitzero"`
		Time    string   `json:"timestamp,omitzero"`
	}{State: s.State, Message: s.Message}
	if !s.Time.IsZero() {
		v.Time = s.Time.UTC().Format("2006-01-02T15:04:05.000Z")
	}
	return jsonx.Marshal(v)
}

// Task is a piece of work an agent does for a client.
type Task struct {
	ID        string `json:"id"`
	ContextID string `json:"contextId,omitzero"` // the conversation
	Status    Status `json:"status"`
	// Artifacts are the results.
	Artifacts []Artifact `json:"artifacts,omitempty"`
	// History has messages of both sides, but not necessarily all of them.
	History  []Message      `json:"history,omitempty"`
	Metadata map[string]any `json:"metadata,omitempty"`
}

// Text returns the text of all artifacts.
func (t *Task) Text() string {
	var texts []string
	for _, a := range t.Artifacts {
		if text := a.Text(); text != "" {
			texts = append(texts, text)
		}
	}
	return strings.Join(texts, "\n\n")
}

// Update is something that happens while an agent works. One of its fields is
// set.
type Update struct {
	// Task is the whole task. It is the first update of a stream.
	Task *Task `json:"task,omitzero"`
	// Message is the answer of an agent that does not make a task out of a
	// message. Nothing follows it.
	Message  *Message        `json:"message,omitzero"`
	Status   *StatusUpdate   `json:"statusUpdate,omitzero"`
	Artifact *ArtifactUpdate `json:"artifactUpdate,omitzero"`
}

// EventKind implements [agent.Event].
func (*Update) EventKind() string { return "a2a_update" }

// StatusUpdate tells that the status of a task has changed.
type StatusUpdate struct {
	TaskID    string         `json:"taskId"`
	ContextID string         `json:"contextId"`
	Status    Status         `json:"status"`
	Metadata  map[string]any `json:"metadata,omitempty"`
}

// ArtifactUpdate has an artifact, or a part of it.
type ArtifactUpdate struct {
	TaskID    string   `json:"taskId"`
	ContextID string   `json:"contextId"`
	Artifact  Artifact `json:"artifact"`
	// Append means that the parts are added to those of the artifact with the
	// same ID. Otherwise the artifact is new, or replaces the old one.
	Append   bool           `json:"append,omitzero"`
	Last     bool           `json:"lastChunk,omitzero"`
	Metadata map[string]any `json:"metadata,omitempty"`
}

// Request asks an agent to do something.
type Request struct {
	// Message is what to do. If it has no ID or role, [Client] adds them.
	Message  Message        `json:"message"`
	Config   Config         `json:"configuration,omitzero"`
	Metadata map[string]any `json:"metadata,omitempty"`
}

// Config are settings of a [Request].
type Config struct {
	// OutputModes are the media types that the client can use. The agent can
	// ignore them.
	OutputModes []string `json:"acceptedOutputModes,omitempty"`
	// Push asks for notifications about the task.
	Push *Push `json:"taskPushNotificationConfig,omitzero"`
	// History is how many messages of the task to return at most. Nil leaves it to
	// the agent.
	History *int `json:"historyLength,omitzero"`
	// Async returns the task at once instead of waiting until the agent has
	// finished or needs something.
	Async bool `json:"returnImmediately,omitzero"`
}

// Push asks an agent to send every [Update] of a task, except for artifacts that
// are not complete, to a web address. Whoever receives them has to check where
// they come from, with Token or Auth.
type Push struct {
	ID     string `json:"id,omitzero"`
	TaskID string `json:"taskId,omitzero"`
	URL    string `json:"url"`
	// Token is sent in the header X-A2A-Notification-Token.
	Token string `json:"token,omitzero"`
	// Auth becomes the header Authorization.
	Auth *Auth `json:"authentication,omitzero"`
}

// Auth is what a sender of notifications identifies itself with.
type Auth struct {
	Scheme      string `json:"scheme"` // such as Bearer
	Credentials string `json:"credentials,omitzero"`
}

// Query selects tasks for [Client.List].
type Query struct {
	ContextID string    `json:"contextId,omitzero"`
	State     State     `json:"status,omitzero"`
	After     time.Time `json:"statusTimestampAfter,omitzero"` // only tasks that have changed since
	Artifacts bool      `json:"includeArtifacts,omitzero"`
	History   *int      `json:"historyLength,omitzero"`
	// PageSize is between 1 and 100. The default is 50.
	PageSize  int    `json:"pageSize,omitzero"`
	PageToken string `json:"pageToken,omitzero"`
}

// Page is a part of a list of tasks, those that have changed last first.
type Page struct {
	Tasks []Task `json:"tasks"`
	// Next is the token of the next page. It is empty on the last one.
	Next  string `json:"nextPageToken"`
	Size  int    `json:"pageSize"`
	Total int    `json:"totalSize"`
}

// Codes of an [Error], in addition to those of JSON-RPC.
const (
	CodeRefused                = -32000 // not allowed, or too busy; not part of the protocol
	CodeTaskNotFound           = -32001
	CodeTaskNotCancelable      = -32002
	CodePushNotSupported       = -32003
	CodeUnsupported            = -32004
	CodeContentTypeUnsupported = -32005
	CodeInvalidResponse        = -32006
	CodeNoExtendedCard         = -32007
	CodeExtensionRequired      = -32008
	CodeVersionNotSupported    = -32009
)

// Error is what an agent answers if it does not do what it was asked for.
type Error struct {
	Code int
	// HTTPStatus is that of the response.
	HTTPStatus int
	Message    string
}

// Error implements error.
func (e *Error) Error() string {
	if e.Code == 0 {
		return fmt.Sprintf("a2a: the agent answers with status %d: %s", e.HTTPStatus, e.Message)
	}
	return fmt.Sprintf("a2a: the agent answers: %s (code %d)", e.Message, e.Code)
}

var reasons = map[int]string{
	CodeTaskNotFound:           "TASK_NOT_FOUND",
	CodeTaskNotCancelable:      "TASK_NOT_CANCELABLE",
	CodePushNotSupported:       "PUSH_NOTIFICATION_NOT_SUPPORTED",
	CodeUnsupported:            "UNSUPPORTED_OPERATION",
	CodeContentTypeUnsupported: "CONTENT_TYPE_NOT_SUPPORTED",
	CodeExtensionRequired:      "EXTENSION_SUPPORT_REQUIRED",
	CodeVersionNotSupported:    "VERSION_NOT_SUPPORTED",
}

// failure returns an error of the protocol.
func failure(code int, metadata map[string]string, format string, args ...any) error {
	return jsonrpc.Errorf(code, format, args...).With([]any{struct {
		Type     string            `json:"@type"`
		Reason   string            `json:"reason"`
		Domain   string            `json:"domain"`
		Metadata map[string]string `json:"metadata,omitempty"`
	}{"type.googleapis.com/google.rpc.ErrorInfo", reasons[code], "a2a-protocol.org", metadata}})
}

// invalid returns the error for a field that has a wrong value.
func invalid(field, format string, args ...any) error {
	type violation struct {
		Field       string `json:"field"`
		Description string `json:"description"`
	}
	text := fmt.Sprintf(format, args...)
	return jsonrpc.Errorf(jsonrpc.CodeInvalidParams, "Invalid parameters: %s: %s", field, text).With([]any{struct {
		Type       string      `json:"@type"`
		Violations []violation `json:"fieldViolations"`
	}{"type.googleapis.com/google.rpc.BadRequest", []violation{{field, text}}}})
}

func notFound(id string) error {
	return failure(CodeTaskNotFound, map[string]string{"taskId": id}, "Task not found")
}

func isNotFound(err error) bool {
	e, ok := errors.AsType[*jsonrpc.Error](err)
	return ok && e.Code == CodeTaskNotFound
}

// matches reports whether a media type is one of modes, which can contain
// wildcards.
func matches(modes []string, mediaType string) bool {
	t, _, err := mime.ParseMediaType(mediaType)
	if err != nil {
		return false
	}
	main, _, _ := strings.Cut(t, "/")
	return slices.ContainsFunc(modes, func(m string) bool {
		m, _, _ = strings.Cut(strings.ToLower(m), ";")
		m = strings.TrimSpace(m)
		return m == t || m == "*/*" || m == main+"/*"
	})
}

// tracker keeps a task up to date with the updates of a stream.
type tracker struct {
	task Task
	// text has the last part of artifacts that grow.
	text map[string]*strings.Builder
}

func (t *tracker) apply(u *Update) {
	switch {
	case u.Task != nil:
		t.task, t.text = *u.Task, nil
		t.task = t.snapshot()
	case u.Status != nil:
		if m := t.task.Status.Message; m != nil {
			t.task.History = append(t.task.History, *m)
		}
		t.task.Status = u.Status.Status
	case u.Artifact != nil:
		t.artifact(u.Artifact)
	}
}

func (t *tracker) artifact(u *ArtifactUpdate) {
	a := u.Artifact
	i := slices.IndexFunc(t.task.Artifacts, func(x Artifact) bool { return x.ID == a.ID })
	if i < 0 || !u.Append {
		delete(t.text, a.ID)
		a.Parts = slices.Clone(a.Parts)
		if i < 0 {
			t.task.Artifacts = append(t.task.Artifacts, a)
		} else {
			t.task.Artifacts[i] = a
		}
		return
	}
	old := &t.task.Artifacts[i]
	for _, p := range a.Parts {
		if n := len(old.Parts) - 1; n >= 0 && p.isText() && old.Parts[n].isText() && p.MediaType == old.Parts[n].MediaType {
			b := t.text[a.ID]
			if b == nil {
				b = &strings.Builder{}
				b.WriteString(old.Parts[n].Text)
				if t.text == nil {
					t.text = map[string]*strings.Builder{}
				}
				t.text[a.ID] = b
			}
			b.WriteString(p.Text)
			old.Parts[n].Text = b.String()
			continue
		}
		delete(t.text, a.ID)
		old.Parts = append(old.Parts, p)
	}
}

// remove forgets an artifact.
func (t *tracker) remove(id string) {
	delete(t.text, id)
	t.task.Artifacts = slices.DeleteFunc(t.task.Artifacts, func(a Artifact) bool { return a.ID == id })
}

// snapshot returns a copy of the task that later updates do not change.
func (t *tracker) snapshot() Task {
	s := t.task
	s.History = slices.Clone(s.History)
	s.Artifacts = slices.Clone(s.Artifacts)
	for i := range s.Artifacts {
		s.Artifacts[i].Parts = slices.Clone(s.Artifacts[i].Parts)
	}
	s.Metadata = maps.Clone(s.Metadata)
	return s
}

func (p Part) isText() bool {
	return p.Raw == nil && p.URL == "" && p.Data == nil && p.Filename == "" && p.Metadata == nil
}
