//go:build unix

package main

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"slices"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/ventrion/dachs/realtime/realtimetest"
)

// watch presses the button and tells the test what the page shows.
const watch = `<script type="module">
let last;
setInterval(() => {
	const now = document.querySelector("main").innerText.replace(/\s*\n\s*/g, "\n");
	if (now !== last) fetch("/seen", { method: "POST", body: last = now });
}, 20);
document.getElementById("call").click();
</script>`

// Test calls the waiter with a real browser, whose microphone hears beeps. A
// script plays the voice model.
func Test(t *testing.T) {
	chrome := ""
	for _, name := range []string{"chromium", "chromium-browser", "google-chrome", "google-chrome-stable"} {
		if p, err := exec.LookPath(name); err == nil && chrome == "" {
			chrome = p
		}
	}
	if chrome == "" || testing.Short() {
		t.Skip("there is no Chromium")
	}

	hears := func(ctx context.Context, c *realtimetest.Conn) error { return nil }
	m := realtimetest.Script(
		func(ctx context.Context, c *realtimetest.Conn) error { return hears(ctx, c) },
		realtimetest.Hear("Is there a table on Friday?"),
		realtimetest.Call("free_tables", `{"day":"Friday"}`),
		realtimetest.Say("Yes, there are three tables left on Friday, and all of them are nice."), // 7 s
		realtimetest.Pause(2*time.Second),
		realtimetest.Hear("One is enough."), // interrupts the model
		realtimetest.Say("All right."),
		realtimetest.Pause(1500*time.Millisecond),
		realtimetest.HangUp(),
	)
	hears = func(ctx context.Context, _ *realtimetest.Conn) error {
		for ctx.Err() == nil {
			if slices.ContainsFunc(m.Audio(), func(b byte) bool { return b > 0x20 && b < 0xE0 }) {
				return nil
			}
			time.Sleep(20 * time.Millisecond)
		}
		return ctx.Err()
	}

	h, err := handler(m, &Restaurant{Tables: 3})
	if err != nil {
		t.Fatal(err)
	}
	seen := make(chan string, 1000)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/seen":
			text, _ := io.ReadAll(r.Body)
			seen <- string(text)
		case "/":
			rec := httptest.NewRecorder()
			h.ServeHTTP(rec, r)
			w.Header().Set("Content-Type", "text/html")
			io.WriteString(w, strings.Replace(rec.Body.String(), "</html>", watch+"</html>", 1))
		default:
			h.ServeHTTP(w, r)
		}
	}))
	defer srv.Close()

	dir, err := os.MkdirTemp("", "dachs-voice")
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(t.Context(), 30*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, chrome, "--headless=new", "--user-data-dir="+dir, "--no-first-run", "--disable-gpu",
		"--disable-extensions", "--disable-background-networking", "--disable-component-update", "--disable-sync", "--mute-audio",
		"--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream", "--autoplay-policy=no-user-gesture-required", srv.URL)
	cmd.Env = append(os.Environ(), "TMPDIR="+dir) // it does not always tidy up
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	cmd.Cancel = func() error { return syscall.Kill(-cmd.Process.Pid, syscall.SIGTERM) }
	cmd.WaitDelay = 5 * time.Second
	if err := cmd.Start(); err != nil {
		t.Skipf("Chromium does not start: %v", err)
	}
	defer func() {
		cancel()
		cmd.Wait()
		for range 20 { // its helpers may still be writing
			if os.RemoveAll(dir) == nil {
				break
			}
			time.Sleep(50 * time.Millisecond)
		}
	}()

	var states []string
	for {
		select {
		case page := <-seen:
			lines := strings.Split(page, "\n")
			if state := lines[1]; len(states) == 0 || states[len(states)-1] != state {
				states = append(states, state)
			}
			if lines[1] != "The call has ended." {
				continue
			}
			// How much the guest has heard of the answer depends on the machine.
			talk := strings.Join(lines[2:], "\n")
			if !strings.HasPrefix(talk, "Is there a table on Friday?\nfree_tables: 3\nYes, there ") || !strings.HasSuffix(talk, " …\nOne is enough.\nAll right.\nCall") {
				t.Errorf("the page shows\n%s", page)
			}
			want := []string{"Calling …", "The waiter is listening.", "The waiter is speaking.", "The waiter is listening.", "The call has ended."}
			if !slices.Equal(states, want) {
				t.Errorf("the states were %q", states)
			}
			if cuts := m.Cuts(); len(cuts) != 1 || cuts[0].Heard < time.Second || cuts[0].Heard > 3*time.Second {
				t.Errorf("the model was told %+v", cuts)
			}
			return
		case <-ctx.Done():
			t.Fatalf("the call does not end; states %q", states)
		}
	}
}

func TestRestaurant(t *testing.T) {
	r := &Restaurant{Tables: 1}
	in := Reservation{Day{"Friday"}, "Grimbart"}
	if s, err := r.Reserve(t.Context(), in); err != nil || s != "Reserved for Grimbart on Friday." {
		t.Error(s, err)
	}
	if s, err := r.Reserve(t.Context(), in); err == nil {
		t.Error(s)
	}
	if n, _ := r.Free(t.Context(), Day{"friday"}); n != 0 {
		t.Error(n)
	}
}
