package browser

import (
	"context"
	_ "embed"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"slices"
	"sync"
	"time"

	"github.com/ventrion/dachs/internal/jsonx"
)

// commandTime limits anything that should not take long.
var commandTime = 15 * time.Second

const (
	loadTime  = 15 * time.Second // to wait for a page that is loading
	quietTime = 250 * time.Millisecond
	maxQuiet  = 2 * time.Second
)

//go:embed page.js
var script string

// session is a running browser with its tabs.
type session struct {
	conn    *conn
	process *process // nil if somebody else has started it
	proxy   *proxy
	context string // of the tabs, in a browser somebody else has started
	// downloads says what happens to files.
	downloads string

	mu      sync.Mutex // guards what events change
	changed chan struct{}
	open    []*tab
	current *tab
	lastTab int
	said    []string // what happened, for the model; partly in the words of pages
	confirm bool     // answer dialogs with OK

	next int // the number of the next element
}

// tab is a page that is open.
type tab struct {
	id      int
	target  string
	session string // empty until it is attached
	loading bool

	// What the model has seen last.
	url   string
	lines []string
}

// open starts a browser or connects to one.
func open(ctx context.Context, o Options) (*session, error) {
	s := &session{changed: make(chan struct{}), next: 1, downloads: "which is not allowed"}
	if o.Downloads != "" {
		s.downloads = "which was accepted"
	}
	if err := s.connect(ctx, o); err != nil {
		s.close()
		return nil, err
	}
	return s, nil
}

func (s *session) connect(ctx context.Context, o Options) (err error) {
	proxy := ""
	if o.restricted() || o.Address == "" {
		if s.proxy, err = startProxy(o.Domains, func(host string, err error) {
			s.say(5, fmt.Sprintf("A connection to %s was refused: %v.", clip(host, 200), err))
		}); err != nil {
			return err
		}
		proxy = s.proxy.url()
	}
	ctx, cancel := context.WithTimeoutCause(ctx, 30*time.Second, errors.New("the browser has not started within 30 seconds"))
	defer cancel()
	var t transport
	if o.Address != "" {
		t, err = attach(ctx, o)
	} else {
		s.process, t, err = start(o, proxy)
	}
	if err != nil {
		return err
	}
	s.conn = newConn(t, s.event)
	downloads := map[string]any{"behavior": "deny", "eventsEnabled": true}
	if o.Downloads != "" {
		downloads["behavior"], downloads["downloadPath"] = "allow", o.Downloads
	}
	if o.Address != "" {
		// Its other tabs, and the accounts it is logged in to, are not for the agent.
		params := map[string]any{"disposeOnDetach": true}
		if proxy != "" {
			params["proxyServer"], params["proxyBypassList"] = proxy, "<-loopback>"
		}
		var made struct {
			ID string `json:"browserContextId"`
		}
		if err := s.conn.call(ctx, "", "Target.createBrowserContext", params, &made); err != nil {
			return s.explain(err)
		}
		s.mu.Lock()
		s.context = made.ID
		s.mu.Unlock()
		downloads["browserContextId"] = made.ID
	}
	if err := s.conn.call(ctx, "", "Browser.setDownloadBehavior", downloads, nil); err != nil {
		return s.explain(err)
	}
	if err := s.conn.call(ctx, "", "Target.setDiscoverTargets", map[string]any{"discover": true}, nil); err != nil {
		return s.explain(err)
	}
	if o.Address != "" {
		_, err := s.newTab(ctx)
		return s.explain(err)
	}
	err = s.wait(ctx, func() bool { return s.current != nil })
	if err == nil {
		err = s.ready(ctx, s.tab())
	}
	return s.explain(err)
}

// explain adds what the browser has said before it ended.
func (s *session) explain(err error) error {
	if err == nil || s.process == nil || s.conn.alive() {
		return err
	}
	select {
	case <-s.process.exited:
	case <-time.After(time.Second):
	}
	return fmt.Errorf("the browser has ended: %w\n%s", err, s.process.stderr.String())
}

func (s *session) close() {
	if s.conn != nil {
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		defer cancel()
		switch {
		case s.process != nil:
			s.conn.call(ctx, "", "Browser.close", nil, nil)
		case s.context != "":
			s.conn.call(ctx, "", "Target.disposeBrowserContext", map[string]any{"browserContextId": s.context}, nil)
		}
		s.conn.close()
	}
	if s.process != nil {
		s.process.close()
	}
	if s.proxy != nil {
		s.proxy.close()
	}
}

// newTab opens an empty tab and makes it the current one.
func (s *session) newTab(ctx context.Context) (*tab, error) {
	params := map[string]any{"url": "about:blank"}
	if s.context != "" {
		params["browserContextId"] = s.context
	}
	var made struct {
		ID string `json:"targetId"`
	}
	if err := s.conn.call(ctx, "", "Target.createTarget", params, &made); err != nil {
		return nil, err
	}
	ctx, cancel := context.WithTimeoutCause(ctx, commandTime, errors.New("the browser does not open a tab"))
	defer cancel()
	var t *tab
	err := s.wait(ctx, func() bool {
		if i := slices.IndexFunc(s.open, func(t *tab) bool { return t.target == made.ID && t.session != "" }); i >= 0 {
			t = s.open[i]
			s.current = t
		}
		return t != nil
	})
	if err != nil {
		return nil, err
	}
	return t, s.ready(ctx, t)
}

// ready waits for an answer of a new tab. If a page is opened before, the tab
// can get stuck.
func (s *session) ready(ctx context.Context, t *tab) error {
	return s.conn.call(ctx, t.session, "Page.enable", nil, nil)
}

// tab returns the current tab, or nil if none is open.
func (s *session) tab() *tab {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.current
}

func (s *session) has(t *tab) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return slices.Contains(s.open, t)
}

func (s *session) find(id int) *tab {
	s.mu.Lock()
	defer s.mu.Unlock()
	if i := slices.IndexFunc(s.open, func(t *tab) bool { return t.id == id && t.session != "" }); i >= 0 {
		return s.open[i]
	}
	return nil
}

// wait returns when a condition is met that events bring about. The condition
// is called with s.mu held.
func (s *session) wait(ctx context.Context, met func() bool) error {
	for {
		s.mu.Lock()
		ok, changed := met(), s.changed
		s.mu.Unlock()
		if ok {
			return nil
		}
		select {
		case <-changed:
		case <-s.conn.done:
			return s.conn.err
		case <-ctx.Done():
			return context.Cause(ctx)
		}
	}
}

// say keeps something for the model to know, unless it has to be told more than
// max things already.
func (s *session) say(max int, text string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if len(s.said) < max && !slices.Contains(s.said, text) {
		s.said = append(s.said, text)
	}
}

// heard returns what was said since the last time.
func (s *session) heard() []string {
	s.mu.Lock()
	defer s.mu.Unlock()
	said := s.said
	s.said = nil
	return said
}

// event keeps track of the tabs and answers what a page would wait for.
func (s *session) event(c *conn, session, method string, params jsontext.Value) {
	var p struct {
		TargetInfo struct {
			ID      string `json:"targetId"`
			Type    string `json:"type"`
			Context string `json:"browserContextId"`
		} `json:"targetInfo"`
		TargetID  string `json:"targetId"`
		SessionID string `json:"sessionId"`
		FrameID   string `json:"frameId"`
		Type      string `json:"type"`
		Message   string `json:"message"`
		File      string `json:"suggestedFilename"`
	}
	if jsonx.Unmarshal(params, &p) != nil {
		return // an event of another shape, which is none of these
	}
	post := func(session, method string, params any) { c.post(session, method, params, nil) }
	find := func(match func(t *tab) bool) *tab {
		if i := slices.IndexFunc(s.open, match); i >= 0 {
			return s.open[i]
		}
		return nil
	}
	switch method {
	case "Page.javascriptDialogOpening":
		s.mu.Lock()
		accept := s.confirm || p.Type == "alert" || p.Type == "beforeunload"
		s.mu.Unlock()
		post(session, "Page.handleJavaScriptDialog", map[string]any{"accept": accept})
		if p.Type != "beforeunload" { // nobody but the page itself minds that it is left
			s.say(10, fmt.Sprintf("The page has shown a dialog (%s), which was answered with %s: %s", p.Type, map[bool]string{true: "OK", false: "Cancel"}[accept], clip(p.Message, 500)))
		}
	case "Page.fileChooserOpened":
		s.say(10, "The page has asked for a file. Files cannot be uploaded.")
	case "Browser.downloadWillBegin":
		s.say(10, fmt.Sprintf("The page has offered a file named %q for download, %s.", clip(p.File, 200), s.downloads))
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	ours := p.TargetInfo.Type == "page" && (s.context == "" || p.TargetInfo.Context == s.context)
	switch method {
	case "Target.targetCreated":
		if !ours || find(func(t *tab) bool { return t.target == p.TargetInfo.ID }) != nil {
			return
		}
		s.lastTab++
		s.open = append(s.open, &tab{id: s.lastTab, target: p.TargetInfo.ID})
		post("", "Target.attachToTarget", map[string]any{"targetId": p.TargetInfo.ID, "flatten": true})
	case "Target.attachedToTarget":
		t := find(func(t *tab) bool { return t.target == p.TargetInfo.ID })
		if t == nil {
			return
		}
		t.session = p.SessionID
		for method, params := range map[string]any{
			"Page.enable": nil, "Emulation.setFocusEmulationEnabled": map[string]any{"enabled": true},
			"Page.setInterceptFileChooserDialog": map[string]any{"enabled": true},
			"Emulation.setDeviceMetricsOverride": map[string]any{"width": 1280, "height": 800, "deviceScaleFactor": 1, "mobile": false},
		} {
			post(t.session, method, params)
		}
		s.current = t // a page that opens another one wants it to be seen
	case "Target.targetDestroyed", "Target.targetCrashed", "Target.detachedFromTarget":
		t := find(func(t *tab) bool { return t.target == p.TargetID || t.session != "" && t.session == p.SessionID })
		if t == nil {
			return
		}
		s.open = slices.DeleteFunc(s.open, func(o *tab) bool { return o == t })
		if s.current == t {
			s.current = nil
			if n := len(s.open); n > 0 {
				s.current = s.open[n-1]
			}
		}
		if t.session != "" {
			c.drop(t.session)
		}
	case "Page.frameStartedLoading", "Page.frameStoppedLoading":
		if t := find(func(t *tab) bool { return t.session == session && t.target == p.FrameID }); t != nil {
			t.loading = method == "Page.frameStartedLoading"
		}
	default:
		return
	}
	close(s.changed)
	s.changed = make(chan struct{})
}

// run calls the script in a tab and decodes what it returns.
func (s *session) run(ctx context.Context, t *tab, op string, args map[string]any, out any) error {
	ctx, cancel := context.WithTimeoutCause(ctx, commandTime, errBusy)
	defer cancel()
	for try := 0; ; try++ {
		// The world is made anew for every document. Within one it stays the same.
		var world struct {
			ID int `json:"executionContextId"`
		}
		var answer struct {
			Result struct {
				Value jsontext.Value `json:"value"`
			} `json:"result"`
			Exception *struct {
				Text  string `json:"text"`
				Inner struct {
					Description string `json:"description"`
				} `json:"exception"`
			} `json:"exceptionDetails"`
		}
		err := s.conn.call(ctx, t.session, "Page.createIsolatedWorld", map[string]any{"frameId": t.target, "worldName": "dachs"}, &world)
		if err == nil {
			err = s.conn.call(ctx, t.session, "Runtime.callFunctionOn", map[string]any{
				"functionDeclaration": script, "executionContextId": world.ID, "returnByValue": true, "awaitPromise": true,
				"arguments": []any{map[string]any{"value": op}, map[string]any{"value": args}},
			}, &answer)
		}
		if _, ok := errors.AsType[*cdpError](err); ok && try < 5 {
			// The page has just been replaced by another one.
			select {
			case <-time.After(50 * time.Millisecond):
				continue
			case <-ctx.Done():
				err = context.Cause(ctx)
			}
		}
		if errors.Is(err, errBusy) {
			// A script that does not end keeps the page from doing anything else.
			s.conn.post(t.session, "Runtime.terminateExecution", nil, nil)
		}
		if err != nil {
			return err
		}
		if answer.Exception != nil {
			return fmt.Errorf("reading the page: %s %s", answer.Exception.Text, answer.Exception.Inner.Description)
		}
		if out == nil {
			return nil
		}
		return jsonx.Unmarshal(answer.Result.Value, out)
	}
}

var errBusy = errors.New("the page does not respond; one of its scripts was stopped")

// settle waits until a page has loaded and stopped changing, but not forever:
// some never do.
func (s *session) settle(ctx context.Context, t *tab) error {
	limit, cancel := context.WithTimeout(ctx, loadTime)
	defer cancel()
	for {
		err := s.run(limit, t, "quiet", map[string]any{"quiet": quietTime.Milliseconds(), "limit": maxQuiet.Milliseconds()}, nil)
		if errors.Is(err, errBusy) || !s.conn.alive() || ctx.Err() != nil {
			return err
		}
		busy := false
		s.wait(limit, func() bool { // the last time, only to see whether there was something to wait for
			busy = busy || t.loading
			return !t.loading || !slices.Contains(s.open, t)
		})
		if limit.Err() != nil {
			s.mu.Lock()
			t.loading = false // so that the next call does not wait for the same thing
			s.mu.Unlock()
		}
		if !busy || limit.Err() != nil {
			return ctx.Err()
		}
	}
}
