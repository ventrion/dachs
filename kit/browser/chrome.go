package browser

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"net"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
)

// process is a browser that this program has started.
type process struct {
	cmd    *exec.Cmd
	exited chan struct{}
	stderr tail
	dir    string // for its temporary files, and by default its profile
}

var names = []string{
	"chromium", "chromium-browser", "google-chrome", "google-chrome-stable",
	"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "/Applications/Chromium.app/Contents/MacOS/Chromium",
}

// flags are for every browser that is started. Most of them turn off what a
// browser does by itself.
var flags = []string{
	"--remote-debugging-pipe", "--no-first-run", "--no-default-browser-check", "--disable-extensions",
	"--disable-component-extensions-with-background-pages", "--disable-background-networking", "--disable-component-update",
	"--disable-sync", "--disable-default-apps", "--disable-breakpad", "--disable-domain-reliability", "--metrics-recording-only",
	"--disable-features=Translate,MediaRouter,OptimizationHints,AutofillServerCommunication,CertificateTransparencyComponentUpdater",
	"--password-store=basic", "--use-mock-keychain", "--mute-audio", "--hide-scrollbars", "--window-size=1280,800",
	// All connections go through the proxy, and names are not looked up by the
	// browser. The proxy itself has to be exempt from that.
	"--proxy-bypass-list=<-loopback>", "--host-resolver-rules=MAP * ~NOTFOUND , EXCLUDE 127.0.0.1", "--dns-prefetch-disable",
	"--disable-quic", "--deny-permission-prompts",
	// The name of this one has changed.
	"--webrtc-ip-handling-policy=disable_non_proxied_udp", "--force-webrtc-ip-handling-policy=disable_non_proxied_udp",
}

// reserved are flags that would take away the control over the browser, or over
// what it connects to.
var reserved = []string{
	"--proxy", "--no-proxy", "--winhttp-proxy", "--host-", "--remote-", "--user-data-dir", "--headless", "--load-extension",
	"--enable-quic", "--origin-to-force-quic", "--dns-over-https", "--force-webrtc", "--webrtc",
}

func start(o Options, proxy string) (*process, transport, error) {
	path := o.Path
	for _, name := range names {
		if path == "" {
			path, _ = exec.LookPath(name)
		}
	}
	if path == "" {
		return nil, nil, errors.New("neither Chromium nor Chrome was found; install one or set Path")
	}
	p := &process{exited: make(chan struct{})}
	dir, err := os.MkdirTemp("", "dachs-browser-")
	if err != nil {
		return nil, nil, err
	}
	p.dir = dir
	profile := cmp.Or(o.Profile, dir)
	if err := prepare(profile); err != nil {
		os.RemoveAll(dir)
		return nil, nil, err
	}
	// The last of several equal flags counts, so those of the options cannot
	// undo what protects the network.
	args := append([]string{"--user-data-dir=" + profile}, o.Flags...)
	if !o.Window {
		args = append(args, "--headless=new")
	}
	args = append(append(args, flags...), "--proxy-server="+proxy, "about:blank")
	p.cmd = exec.Command(path, args...)
	p.cmd.Env = append(os.Environ(), "TMPDIR="+dir)
	p.cmd.Stderr = &p.stderr
	p.cmd.WaitDelay = time.Second
	t, err := startWithPipe(p.cmd)
	if err != nil {
		close(p.exited)
		p.close()
		return nil, nil, fmt.Errorf("starting %s: %w", path, err)
	}
	go func() { // close waits for it
		p.cmd.Wait()
		kill(p.cmd) // what it has started
		close(p.exited)
	}()
	return p, t, nil
}

// prepare limits a profile to addresses of the web. So neither a page nor a
// program started by one gets to the files of this machine.
func prepare(profile string) error {
	file := filepath.Join(profile, "Default", "Preferences")
	prefs := map[string]any{}
	data, err := os.ReadFile(file)
	if err == nil {
		err = jsonx.Unmarshal(data, &prefs)
	}
	if err != nil && !errors.Is(err, fs.ErrNotExist) {
		return fmt.Errorf("the settings in the profile: %w", err)
	}
	policy, _ := prefs["policy"].(map[string]any)
	if policy == nil {
		policy = map[string]any{}
	}
	policy["url_blocklist"], policy["url_allowlist"] = []string{"*"}, []string{"http://*", "https://*", "about:*", "blob:*", "data:*"}
	prefs["policy"] = policy
	if data, err = jsonx.Marshal(prefs); err != nil {
		return err
	}
	if err := os.MkdirAll(filepath.Dir(file), 0o700); err != nil {
		return err
	}
	return os.WriteFile(file, data, 0o600)
}

// close makes sure that nothing is left of the browser. It gives it some time
// to end by itself.
func (p *process) close() {
	select {
	case <-p.exited:
	case <-time.After(3 * time.Second):
		kill(p.cmd)
		<-p.exited
	}
	for range 40 { // some of its processes can still be writing
		if os.RemoveAll(p.dir) == nil {
			return
		}
		time.Sleep(50 * time.Millisecond)
	}
}

// tail keeps the last of what a program writes.
type tail struct {
	mu   sync.Mutex
	data []byte
}

func (t *tail) Write(b []byte) (int, error) {
	t.mu.Lock()
	defer t.mu.Unlock()
	t.data = append(t.data, b...)
	t.data = t.data[max(0, len(t.data)-1000):]
	return len(b), nil
}

func (t *tail) String() string {
	t.mu.Lock()
	defer t.mu.Unlock()
	return strings.TrimSpace(string(t.data))
}

// attach connects to a browser that is running already. If its rules are to be
// enforced, it has to run on this machine, because it has to use the proxy.
func attach(ctx context.Context, o Options) (transport, error) {
	u, err := url.Parse(o.Address)
	if err != nil || u.Host == "" {
		return nil, fmt.Errorf("%q is not the address of a browser, such as http://127.0.0.1:9222", o.Address)
	}
	if ip := net.ParseIP(u.Hostname()); o.restricted() && u.Hostname() != "localhost" && !ip.IsLoopback() {
		return nil, llm.Unsupportedf("rules for domains with a browser on another machine, which has to be protected there; Domains can only have Private set")
	}
	address := o.Address
	if u.Scheme == "http" || u.Scheme == "https" {
		if address, err = debugger(ctx, u); err != nil {
			return nil, err
		}
	}
	return dial(ctx, address)
}

// debugger asks a browser for the address of its WebSocket.
func debugger(ctx context.Context, u *url.URL) (string, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, u.JoinPath("json/version").String(), nil)
	if err != nil {
		return "", err
	}
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	data, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if err != nil {
		return "", err
	}
	var v struct {
		URL string `json:"webSocketDebuggerUrl"`
	}
	if err := jsonx.Unmarshal(data, &v); err != nil || v.URL == "" {
		return "", fmt.Errorf("there is no browser at %s (HTTP status %d)", u.Redacted(), resp.StatusCode)
	}
	to, err := url.Parse(v.URL)
	if err != nil {
		return "", err
	}
	to.Host = u.Host // a browser behind a forwarded port does not know its address
	if to.Scheme = "ws"; u.Scheme == "https" {
		to.Scheme = "wss"
	}
	return to.String(), nil
}

// restricted reports whether there is anything that a browser may not reach.
func (o *Options) restricted() bool {
	return !o.Domains.Private || len(o.Domains.Allowed)+len(o.Domains.Blocked) > 0
}
