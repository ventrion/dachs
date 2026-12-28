package durable

import (
	"context"
	"encoding/json/jsontext"
	"errors"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
)

// Error is the error of a step that failed the last time the workflow was run.
type Error struct{ Message string }

func (e *Error) Error() string { return e.Message }

// storedError is an error as JSON. The fields after Message keep what decisions
// are based on, for example whether to try again.
type storedError struct {
	Message string           `json:"message"`
	Timeout bool             `json:"timeout,omitzero"`
	Retry   string           `json:"retry,omitzero"`
	Failure string           `json:"failure,omitzero"`
	Denied  bool             `json:"denied,omitzero"`
	Pause   *tool.PauseError `json:"pause,omitempty"`
	Limit   *storedLimit     `json:"limit,omitempty"`
	API     *storedAPIError  `json:"api,omitempty"`
}

type storedLimit struct {
	What  string  `json:"what"`
	Limit float64 `json:"limit"`
	Used  float64 `json:"used"`
}

type storedAPIError struct {
	Provider   string `json:"provider,omitzero"`
	Model      string `json:"model,omitzero"`
	Status     int    `json:"status,omitzero"`
	Code       string `json:"code,omitzero"`
	Message    string `json:"message,omitzero"`
	Body       []byte `json:"body,omitempty"`
	RetryAfter int64  `json:"retry_after_ms,omitzero"`
	Kind       string `json:"kind,omitzero"`
}

var kinds = []error{
	llm.ErrAuth, llm.ErrNotFound, llm.ErrRateLimited, llm.ErrOverloaded, llm.ErrInvalidRequest, llm.ErrContextTooLong,
	llm.ErrContentFiltered, llm.ErrTimeout, llm.ErrQuota, llm.ErrUnsupported, llm.ErrBadResponse,
}

// EncodeError turns the error of a step into JSON. Of errors made by models,
// tools and agents it keeps the type: [*llm.APIError], [*llm.RetryError],
// [*llm.FailureError], [*tool.PauseError] and [*agent.LimitError]. Of others it
// keeps the message, and whether they were caused by a deadline.
func EncodeError(err error) jsontext.Value {
	s := storedError{Message: err.Error(), Timeout: errors.Is(err, context.DeadlineExceeded)}
	if e, ok := errors.AsType[*llm.APIError](err); ok {
		s.API = &storedAPIError{e.Provider, e.Model, e.Status, e.Code, e.Message, e.Body, e.RetryAfter.Milliseconds(), ""}
		for _, k := range kinds {
			if errors.Is(e.Kind, k) {
				s.API.Kind = k.Error()
			}
		}
	}
	if e, ok := errors.AsType[*llm.RetryError](err); ok {
		s.Retry = e.Message
	}
	if e, ok := errors.AsType[*llm.FailureError](err); ok {
		s.Failure, s.Denied = e.Message, e.Denied
	}
	if e, ok := errors.AsType[*agent.LimitError](err); ok {
		s.Limit = &storedLimit{e.What, e.Limit, e.Used}
	}
	s.Pause, _ = errors.AsType[*tool.PauseError](err)
	data, jerr := jsonx.Marshal(s)
	if jerr != nil { // Meta of a PauseError can be anything
		if data, jerr = jsonx.Marshal(storedError{Message: err.Error()}); jerr != nil {
			return jsontext.Value(`{"message":"unknown error"}`)
		}
	}
	return data
}

// DecodeError is the reverse of [EncodeError].
func DecodeError(data jsontext.Value) error {
	var s storedError
	if err := jsonx.Unmarshal(data, &s); err != nil {
		return &Error{"unreadable stored error: " + err.Error()}
	}
	switch {
	case s.API != nil:
		e := &llm.APIError{Provider: s.API.Provider, Model: s.API.Model, Status: s.API.Status, Code: s.API.Code, Message: s.API.Message, Body: s.API.Body, RetryAfter: time.Duration(s.API.RetryAfter) * time.Millisecond}
		for _, k := range kinds {
			if k.Error() == s.API.Kind {
				e.Kind = k
			}
		}
		return e
	case s.Retry != "":
		return &llm.RetryError{Message: s.Retry}
	case s.Failure != "":
		return &llm.FailureError{Message: s.Failure, Denied: s.Denied}
	case s.Limit != nil:
		return &agent.LimitError{What: s.Limit.What, Limit: s.Limit.Limit, Used: s.Limit.Used}
	case s.Pause != nil:
		return s.Pause
	case s.Timeout:
		return errors.Join(&Error{s.Message}, context.DeadlineExceeded)
	}
	return &Error{s.Message}
}
