package llm

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"strings"
	"time"
)

// Categories of provider failures. Test for them with errors.Is; the details
// are in [*APIError].
var (
	ErrAuth            = errors.New("authentication failed")
	ErrNotFound        = errors.New("model not found")
	ErrRateLimited     = errors.New("rate limited")
	ErrOverloaded      = errors.New("provider overloaded")
	ErrInvalidRequest  = errors.New("request rejected")
	ErrContextTooLong  = errors.New("context window exceeded")
	ErrContentFiltered = errors.New("blocked by content filter")
	ErrTimeout         = errors.New("provider timed out")
	ErrQuota           = errors.New("quota exhausted")
	// ErrUnsupported means a model or provider lacks a requested feature. No
	// request was sent.
	ErrUnsupported = errors.New("not supported by the model")
	// ErrBadResponse means a provider answered with something that could not be
	// understood.
	ErrBadResponse = errors.New("malformed provider response")
)

// APIError is a failure reported by a provider.
type APIError struct {
	Provider string
	Model    string
	Status   int    // HTTP status code; zero when the error arrived inside a stream
	Code     string // the provider's own error code or type
	Message  string
	Body     []byte
	// RetryAfter is how long the provider asked to wait.
	RetryAfter time.Duration
	// Kind is one of the Err variables of this package, or nil.
	Kind error
}

func (e *APIError) Error() string {
	var b strings.Builder
	if source := strings.TrimSpace(e.Provider + " " + e.Model); source != "" {
		b.WriteString(source + ": ")
	}
	if e.Kind != nil {
		b.WriteString(e.Kind.Error())
	} else {
		b.WriteString("request failed")
	}
	if e.Status != 0 {
		fmt.Fprintf(&b, " (HTTP %d)", e.Status)
	}
	if e.Message != "" {
		b.WriteString(": " + e.Message)
	}
	return b.String()
}

// Unwrap returns Kind, so that errors.Is(err, ErrRateLimited) works.
func (e *APIError) Unwrap() error { return e.Kind }

// KindOfStatus returns the category an HTTP status code stands for. Providers
// refine it from the body.
func KindOfStatus(status int) error {
	switch status {
	case http.StatusUnauthorized, http.StatusForbidden:
		return ErrAuth
	case http.StatusNotFound:
		return ErrNotFound
	case http.StatusPaymentRequired:
		return ErrQuota
	case http.StatusTooManyRequests:
		return ErrRateLimited
	case http.StatusRequestTimeout, http.StatusGatewayTimeout:
		return ErrTimeout
	case http.StatusRequestEntityTooLarge:
		return ErrContextTooLong
	}
	switch {
	case status >= 500:
		return ErrOverloaded
	case status >= 400:
		return ErrInvalidRequest
	}
	return nil
}

// IsTransient reports whether the same request may succeed if it is sent again:
// rate limits, overload, timeouts and broken connections, but not a request the
// provider refused or a context that was cancelled.
func IsTransient(err error) bool {
	if err == nil || errors.Is(err, context.Canceled) {
		return false
	}
	for _, kind := range []error{ErrRateLimited, ErrOverloaded, ErrTimeout, ErrBadResponse} {
		if errors.Is(err, kind) {
			return true
		}
	}
	if _, refused := errors.AsType[*APIError](err); refused {
		return false
	}
	_, network := errors.AsType[net.Error](err)
	return network || errors.Is(err, io.ErrUnexpectedEOF)
}

// RetryError asks the model to try again. Tools and output validators return
// it (see [Retryf]); the message is sent to the model.
type RetryError struct{ Message string }

func (e *RetryError) Error() string { return e.Message }

// Retryf returns an error that sends its message to the model so that it can
// correct itself, such as "no customer named %q; search first". Attempts are
// limited by the agent's retry budget.
func Retryf(format string, args ...any) error {
	return &RetryError{fmt.Sprintf(format, args...)}
}

// FailureError reports to the model that something did not work, without asking
// for another attempt and without using up the retry budget.
type FailureError struct {
	Message string
	// Denied is set if a person or policy did not allow the call.
	Denied bool
}

func (e *FailureError) Error() string { return e.Message }

// Outcome returns the outcome of a call that ended with this error.
func (e *FailureError) Outcome() Outcome {
	if e.Denied {
		return Denied
	}
	return Failed
}

// Failf returns an error that a tool uses to tell the model about a failure it
// should take into account, such as "the warehouse system is offline".
func Failf(format string, args ...any) error {
	return &FailureError{Message: fmt.Sprintf(format, args...)}
}

// Denyf is like [Failf] for a call that is refused. Hooks use it to tell the
// model why it may not do something.
func Denyf(format string, args ...any) error {
	return &FailureError{Message: fmt.Sprintf(format, args...), Denied: true}
}

// Unsupportedf returns an error that matches [ErrUnsupported].
func Unsupportedf(format string, args ...any) error {
	return fmt.Errorf("%w: %s", ErrUnsupported, fmt.Sprintf(format, args...))
}
