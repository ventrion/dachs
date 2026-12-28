package a2a

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"slices"
	"strings"
	"sync"
	"time"
	"uuid"

	"github.com/ventrion/dachs/internal/httpx"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/internal/safehttp"
	"github.com/ventrion/dachs/store"
)

const (
	tokenHeader = "X-A2A-Notification-Token"
	maxPushes   = 10
	pushTime    = 15 * time.Second // for one attempt
)

// publicClient does not reach private networks.
var publicClient = safehttp.Client()

func (s *Server) checkPush(p *Push) error {
	if !s.o.Push {
		return failure(CodePushNotSupported, nil, "Push notifications are not supported")
	}
	u, err := url.Parse(p.URL)
	switch {
	case err != nil || u.Hostname() == "" || u.User != nil || len(p.URL) > 2048 || u.Scheme != "https" && (u.Scheme != "http" || s.o.PushClient == nil):
		return invalid("url", "Not an address that notifications can be sent to")
	case len(p.ID) > 256:
		return invalid("id", "It is too long")
	case !headerValue(p.Token):
		return invalid("token", "It cannot be sent in a header")
	case p.Auth != nil && (p.Auth.Scheme == "" || strings.Contains(p.Auth.Scheme, " ") || !headerValue(p.Auth.Scheme) || !headerValue(p.Auth.Credentials)):
		return invalid("authentication", "It cannot be sent in a header")
	}
	return nil
}

func headerValue(s string) bool {
	return len(s) <= 8192 && !strings.ContainsFunc(s, func(r rune) bool { return r < ' ' || r > '~' })
}

func (s *Server) addPush(ctx context.Context, owner, id string, p *Push) (*Push, error) {
	add := *p
	add.TaskID = id
	if add.ID == "" {
		add.ID = uuid.NewV7().String()
	}
	_, err := store.Update(ctx, s.tasks, store.Key(pushPrefix, owner, id), func(all *[]Push, _ bool) error {
		if i := slices.IndexFunc(*all, func(x Push) bool { return x.ID == add.ID }); i >= 0 {
			(*all)[i] = add
			return nil
		}
		if len(*all) >= maxPushes {
			return invalid("taskId", "There can only be %d addresses for a task", maxPushes)
		}
		*all = append(*all, add)
		return nil
	})
	return &add, err
}

type pushParams struct {
	TaskID string `json:"taskId"`
	ID     string `json:"id,omitzero"`
}

func (s *Server) createPush(c *call) (any, error) {
	in := &Push{}
	if err := c.decode(in); err != nil {
		return nil, err
	}
	if err := s.checkPush(in); err != nil {
		return nil, err
	}
	if _, _, err := s.load(c.Context(), c.owner, in.TaskID); err != nil {
		return nil, err
	}
	return s.addPush(c.Context(), c.owner, in.TaskID, in)
}

// pushes returns the addresses for the task that a call is about.
func (s *Server) pushes(c *call) (in pushParams, all []Push, err error) {
	if !s.o.Push {
		return in, nil, failure(CodePushNotSupported, nil, "Push notifications are not supported")
	}
	if err := c.decode(&in); err != nil {
		return in, nil, err
	}
	if _, _, err := s.load(c.Context(), c.owner, in.TaskID); err != nil {
		return in, nil, err
	}
	all, _, err = store.Load[[]Push](c.Context(), s.tasks, store.Key(pushPrefix, c.owner, in.TaskID))
	if errors.Is(err, store.ErrNotFound) {
		err = nil
	}
	return in, all, err
}

func (s *Server) getPush(c *call) (any, error) {
	in, all, err := s.pushes(c)
	if err != nil {
		return nil, err
	}
	i := slices.IndexFunc(all, func(p Push) bool { return p.ID == in.ID })
	if i < 0 {
		return nil, failure(CodeTaskNotFound, map[string]string{"taskId": in.TaskID, "id": in.ID}, "Push notification configuration not found")
	}
	return &all[i], nil
}

type pushList struct {
	Configs []Push `json:"configs"`
	Next    string `json:"nextPageToken"`
}

func (s *Server) listPush(c *call) (any, error) {
	_, all, err := s.pushes(c)
	return &pushList{Configs: append([]Push{}, all...)}, err
}

func (s *Server) deletePush(c *call) (any, error) {
	in, all, err := s.pushes(c)
	if err != nil || len(all) == 0 {
		return struct{}{}, err
	}
	_, err = store.Update(c.Context(), s.tasks, store.Key(pushPrefix, c.owner, in.TaskID), func(all *[]Push, _ bool) error {
		*all = slices.DeleteFunc(*all, func(p Push) bool { return p.ID == in.ID })
		return nil
	})
	return struct{}{}, err
}

// push sends notifications about the task as long as the work goes on. They must
// not hold it up.
func (w *work) push() {
	failed := map[string]bool{}
	for e := range w.entries(w.server.ctx, 0) {
		if e.push != nil {
			w.server.notify(w.owner, w.id, e.push, failed)
		}
	}
}

// notify sends an update to all addresses for a task, except for those that have
// failed.
func (s *Server) notify(owner, id string, u *Update, failed map[string]bool) {
	all, _, err := store.Load[[]Push](s.ctx, s.tasks, store.Key(pushPrefix, owner, id))
	if err != nil {
		if !errors.Is(err, store.ErrNotFound) {
			s.ui.Text(err) // for the log
		}
		return
	}
	all = slices.DeleteFunc(all, func(p Push) bool { return failed[p.ID] })
	data := jsonx.MustMarshal(u)
	var mu sync.Mutex
	var wg sync.WaitGroup
	for _, p := range all {
		wg.Go(func() {
			if err := s.deliver(&p, data); err != nil && s.ctx.Err() == nil {
				s.ui.Text(err) // for the log
				mu.Lock()
				failed[p.ID] = true
				mu.Unlock()
			}
		})
	}
	wg.Wait()
}

func (s *Server) deliver(p *Push, data []byte) error {
	wait := time.Second
	for attempt := 1; ; attempt++ {
		again, err := s.attempt(p, data)
		if err == nil || !again || attempt == 3 {
			return err
		}
		select {
		case <-time.After(wait):
		case <-s.ctx.Done():
			return s.ctx.Err()
		}
		wait *= 4
	}
}

// attempt sends a notification. again says whether another attempt makes sense
// if there is an error.
func (s *Server) attempt(p *Push, data []byte) (again bool, err error) {
	ctx, cancel := context.WithTimeout(s.ctx, pushTime)
	defer cancel()
	r, err := http.NewRequestWithContext(ctx, http.MethodPost, p.URL, bytes.NewReader(data))
	if err != nil {
		return false, err
	}
	r.Header.Set("Content-Type", "application/a2a+json")
	r.Header.Set("User-Agent", httpx.UserAgent)
	r.Header.Set(versionHeader, Version)
	if p.Token != "" {
		r.Header.Set(tokenHeader, p.Token)
	}
	if p.Auth != nil {
		r.Header.Set("Authorization", strings.TrimSpace(p.Auth.Scheme+" "+p.Auth.Credentials))
	}
	client := s.o.PushClient
	if client == nil {
		client = publicClient
	}
	resp, err := client.Do(r)
	if err != nil {
		return !errors.Is(err, safehttp.ErrBlocked), fmt.Errorf("a2a: sending a notification: %w", err)
	}
	defer resp.Body.Close()
	io.Copy(io.Discard, io.LimitReader(resp.Body, 64<<10)) // so that the connection can be used again
	if resp.StatusCode/100 != 2 {
		return resp.StatusCode >= 500 || resp.StatusCode == http.StatusTooManyRequests, fmt.Errorf("a2a: sending a notification to %s: %s", r.URL.Host, resp.Status)
	}
	return false, nil
}
