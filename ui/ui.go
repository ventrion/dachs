package ui

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/url"
	"slices"
	"strings"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/chat"
	"github.com/ventrion/dachs/llm"
)

// Options are the settings of all protocols. The zero value trusts the client
// with nothing but the conversation itself.
type Options struct {
	// Chats keeps the conversations on the server. What a client says about
	// earlier messages is then ignored. Nil leaves the conversation with the
	// client; the package documentation says what that means.
	Chats *chat.Store
	// Owner returns the user who sent the request, as the owner in Chats. Return
	// an error made with [Refuse] if there is none. Without this function
	// everybody shares the same chats, and can read those whose ID they know.
	Owner func(r *http.Request) (string, error)

	// Secret signs the tool calls a client is asked to approve while it holds the
	// conversation. Handlers make one up if it is empty. Set it if several
	// processes serve the same clients, or if approvals should survive a restart.
	Secret []byte
	// AllowSystem lets the client write system messages.
	AllowSystem bool
	// AllowFile decides about files a client refers to by URL or ID. The default
	// is [PublicFile]. Files sent along with a message are always accepted.
	AllowFile func(f *llm.File) bool

	// Visibility says what the client gets to see of a tool, by the name of the
	// tool. While an agent is running, tools that run in the browser and the
	// output of the agent are shown in any case.
	Visibility func(tool string) Visibility
	// ErrorText returns what the client is told about an error. By default that
	// is only the kind of problem, because errors can contain things that are not
	// meant for users. This is also the place to log errors.
	ErrorText func(err error) string

	// MaxBytes limits the size of a request. The default is 32 MiB.
	MaxBytes int64
	// KeepAlive is how long the stream may be silent before a comment is sent, so
	// that proxies do not close it. The default is 15 seconds; a negative value
	// turns it off.
	KeepAlive time.Duration
	// Detach lets a run finish when the client has gone. It makes sense together
	// with Chats, where the client finds the answer when it comes back.
	Detach bool
}

// Visibility says how much of a tool's work a client gets to see. If the client
// holds the conversation, the model will not see more of it in later requests.
type Visibility int

const (
	// Public shows calls and results.
	Public Visibility = iota
	// Redacted shows calls, and [RedactedText] in place of their results.
	Redacted
	// Private shows nothing. Calls that need approval are treated as Redacted,
	// since nobody can approve what they do not see.
	Private
)

// RedactedText stands for the result of a [Redacted] tool.
const RedactedText = "[REDACTED]"

// PublicFile reports whether a file is at an ordinary web address. It refuses
// IDs, other schemes, and addresses that some providers open with the
// credentials of the application, such as those of Google Cloud Storage.
func PublicFile(f *llm.File) bool {
	if f.ID != "" {
		return false
	}
	u, err := url.Parse(f.URL)
	if err != nil || u.Scheme != "http" && u.Scheme != "https" || u.Hostname() == "" {
		return false
	}
	host := "." + strings.TrimSuffix(strings.ToLower(u.Hostname()), ".")
	return !slices.ContainsFunc([]string{
		".storage.googleapis.com", ".storage.cloud.google.com", ".generativelanguage.googleapis.com", ".youtube.com", ".youtu.be",
	}, func(domain string) bool { return strings.HasSuffix(host, domain) })
}

// Error is a request that was refused. The client is sent its message, which is
// not done with other errors.
type Error struct {
	Status  int // for HTTP
	Message string
}

func (e *Error) Error() string { return e.Message }

// Refuse returns an [*Error].
func Refuse(status int, format string, args ...any) error {
	return &Error{status, fmt.Sprintf(format, args...)}
}

var errorTexts = []struct {
	is   error
	text string
}{
	{chat.ErrConflict, "The chat was changed elsewhere in the meantime. Reload it."},
	{llm.ErrContentFiltered, "The model declined to answer this."},
	{llm.ErrContextTooLong, "The conversation has become too long for the model."},
	{llm.ErrRateLimited, "The model is busy. Try again in a moment."},
	{llm.ErrOverloaded, "The model is busy. Try again in a moment."},
	{llm.ErrTimeout, "This took too long and was stopped."},
	{context.DeadlineExceeded, "This took too long and was stopped."},
	{context.Canceled, "This was cancelled."},
}

// Text returns what a client is told about an error.
func (o *Options) Text(err error) string {
	if o.ErrorText != nil {
		return o.ErrorText(err)
	}
	if e, ok := errors.AsType[*Error](err); ok {
		return e.Message
	}
	for _, t := range errorTexts {
		if errors.Is(err, t.is) {
			return t.text
		}
	}
	if _, ok := errors.AsType[*agent.LimitError](err); ok {
		return "This took more work than is allowed and was stopped."
	}
	return "Something went wrong."
}

// Fail answers a request with an error. It must be called before anything has
// been sent.
func (o *Options) Fail(w http.ResponseWriter, err error) {
	status := http.StatusInternalServerError
	if e, ok := errors.AsType[*Error](err); ok {
		status = cmp.Or(e.Status, http.StatusBadRequest)
	}
	WriteJSON(w, status, map[string]string{"error": o.Text(err)})
}

// Context returns the context for the run a request starts. It ends when the
// client disconnects, unless Detach is set.
func (o *Options) Context(r *http.Request) context.Context {
	if o.Detach {
		return context.WithoutCancel(r.Context())
	}
	return r.Context()
}

// Sees returns what the client gets to see of a tool.
func (o *Options) Sees(tool string) Visibility {
	if o.Visibility == nil {
		return Public
	}
	return o.Visibility(tool)
}
