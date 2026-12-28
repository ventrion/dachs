package mcp

import (
	"context"
	"errors"
	"iter"
	"time"

	sdk "github.com/modelcontextprotocol/go-sdk/mcp"

	"github.com/ventrion/dachs/llm"
)

// Watch returns the contents of a resource now, and again whenever they may have
// changed: when the server says so, and after the connection was lost for a
// while. The sequence ends with an error, for example when ctx ends.
func (s *Server) Watch(ctx context.Context, uri string) iter.Seq2[[]llm.Content, error] {
	return func(yield func([]llm.Content, error) bool) {
		changed := make(chan struct{}, 1)
		for s.watch(ctx, uri, changed, yield) {
		}
	}
}

// watch follows a resource until the subscription ends. It returns true if a new
// one is needed.
func (s *Server) watch(ctx context.Context, uri string, changed chan struct{}, yield func([]llm.Content, error) bool) bool {
	var l *link
	var sub *subscription
	err := s.do(ctx, s.Timeout, "subscribing to "+uri, true, func(ctx context.Context, on *link) (err error) {
		l = on
		sub, err = l.subscribe(ctx, uri, changed)
		return err
	})
	if err != nil {
		yield(nil, err)
		return false
	}
	defer l.unsubscribe(uri, changed)
	for {
		contents, err := s.Read(ctx, uri)
		if !yield(contents, err) || err != nil {
			return false
		}
		select {
		case <-changed:
			continue
		case <-sub.ended:
		case <-l.ctx.Done():
		case <-ctx.Done():
		}
		if ctx.Err() == nil && l.ctx.Err() == nil {
			// The server is there, but does not want to go on. Do not press it.
			select {
			case <-time.After(time.Second):
			case <-ctx.Done():
			}
		}
		if ctx.Err() != nil {
			yield(nil, context.Cause(ctx))
			return false
		}
		return true
	}
}

// subscription is what a server has been asked to tell about a resource.
type subscription struct {
	watchers map[chan struct{}]bool // get a message when the resource has changed
	begun    chan struct{}          // closed when the server has confirmed it
	ended    chan struct{}          // closed when the server will not tell any more
	err      error                  // the reason, set before
}

// subscribe returns once the server has confirmed the subscription, so that no
// change can be missed.
func (l *link) subscribe(ctx context.Context, uri string, watcher chan struct{}) (*subscription, error) {
	select {
	case l.subscribing <- struct{}{}:
		defer func() { <-l.subscribing }()
	case <-ctx.Done():
		return nil, ctx.Err()
	}
	l.mu.Lock()
	sub := l.subscriptions[uri]
	known := sub != nil
	if !known {
		sub = &subscription{watchers: map[chan struct{}]bool{}, begun: make(chan struct{}), ended: make(chan struct{})}
		l.subscriptions[uri] = sub
	}
	sub.watchers[watcher] = true
	l.mu.Unlock()

	var err error
	if !known {
		if err = l.session.Subscribe(ctx, &sdk.SubscribeParams{URI: uri}); err == nil && !l.modern() {
			close(sub.begun)
		}
	}
	if err == nil {
		select {
		case <-sub.begun:
			return sub, nil
		case <-sub.ended:
			err = sub.err
		case <-ctx.Done():
			err = ctx.Err()
		}
	}
	l.leave(uri, watcher)
	return nil, err
}

// unsubscribe tells the server if nobody watches a resource any more.
func (l *link) unsubscribe(uri string, watcher chan struct{}) {
	l.subscribing <- struct{}{}
	defer func() { <-l.subscribing }()
	l.leave(uri, watcher)
}

func (l *link) leave(uri string, watcher chan struct{}) {
	l.mu.Lock()
	sub := l.subscriptions[uri]
	last := false
	if sub != nil {
		delete(sub.watchers, watcher)
		if last = len(sub.watchers) == 0; last {
			delete(l.subscriptions, uri)
		}
	}
	l.mu.Unlock()
	if last && l.ctx.Err() == nil {
		// If this fails, the server learns about it with the end of the connection.
		ctx, cancel := context.WithTimeout(l.ctx, 5*time.Second)
		defer cancel()
		_ = l.session.Unsubscribe(ctx, &sdk.UnsubscribeParams{URI: uri})
	}
}

func (l *link) resourceChanged(uri string) {
	l.mu.Lock()
	defer l.mu.Unlock()
	if sub := l.subscriptions[uri]; sub != nil {
		for w := range sub.watchers {
			select {
			case w <- struct{}{}:
			default: // it has yet to deal with the last change
			}
		}
	}
}

// listen is middleware that follows the streams over which newer servers
// announce changes. The SDK opens them in the background, and does not tell when
// they begin and end.
func (l *link) listen(next sdk.MethodHandler) sdk.MethodHandler {
	return func(ctx context.Context, method string, req sdk.Request) (sdk.Result, error) {
		res, err := next(ctx, method, req)
		switch p := req.GetParams().(type) {
		case *sdk.SubscriptionsAcknowledgedParams: // received at the beginning
			if p.Notifications.ToolsListChanged {
				l.forgetTools() // the list may be older than the stream
			}
			l.mu.Lock()
			for _, uri := range p.Notifications.ResourceSubscriptions {
				if sub := l.subscriptions[uri]; sub != nil && !isClosed(sub.begun) {
					close(sub.begun)
				}
			}
			l.mu.Unlock()
		case *sdk.SubscriptionsListenParams: // the request, which lasts until the end
			if err == nil {
				err = errors.New("the server has ended the subscription")
			}
			l.mu.Lock()
			if p.Notifications.ToolsListChanged {
				l.deaf, l.listing = true, nil
			}
			for _, uri := range p.Notifications.ResourceSubscriptions {
				if sub := l.subscriptions[uri]; sub != nil && !isClosed(sub.ended) {
					sub.err = err
					close(sub.ended)
					delete(l.subscriptions, uri)
				}
			}
			l.mu.Unlock()
		}
		return res, err
	}
}

func isClosed(c chan struct{}) bool {
	select {
	case <-c:
		return true
	default:
		return false
	}
}
