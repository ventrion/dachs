package workspace_test

import (
	"errors"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/ventrion/dachs/workspace"
)

func TestSandbox(t *testing.T) {
	needBwrap(t)
	dir, other, docs := t.TempDir(), t.TempDir(), t.TempDir()
	write(t, other+"/secret", "secret")
	write(t, docs+"/doc", "doc")
	write(t, dir+"/.git/hooks/pre-commit", "hook")
	write(t, dir+"/.git/config", "config")
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	must(t, err)
	defer listener.Close()
	_, port, _ := net.SplitHostPort(listener.Addr().String())

	t.Setenv("DACHS_TEST_TOKEN", "secret")
	ws := &workspace.Bubblewrap{Local: workspace.Local{Dir: dir, Readable: []string{docs, ".git/hooks", ".git/config"}, Env: map[string]string{"KEY": "hidden-value"}}}
	home, err := os.UserHomeDir()
	must(t, err)
	connect := "exec 3<>/dev/tcp/127.0.0.1/" + port
	for _, c := range []struct {
		line, out string
		ok        bool
	}{
		{"cat " + docs + "/doc", "doc", true},
		{"cat " + other + "/secret", "", false},
		{"echo x >" + docs + "/doc", "", false},
		{"echo x >.git/hooks/pre-commit", "", false},
		{"rm -rf .git/hooks/pre-commit", "", false},
		{"mv .git/hooks .git/old", "", false},
		{"mv .git old", "", false},
		{"echo x >.git/config", "", false},
		{"cat .git/config", "config", true},
		{"echo x >.git/index && cat .git/index", "x", true},
		{"echo x >/usr/dachs-test", "", false},
		{"echo x >/etc/dachs-test", "", false},
		{"cat /etc/shadow", "", false},
		{"ls -A /home/* /root 2>/dev/null | grep -v : | head -c 1000; test -e " + home + "/.ssh", "", false},
		{"echo x >\"$HOME/file\" && cat \"$HOME/file\"", "x", true},
		{"ls /proc | grep -c '^[0-9]'; test $(ls /proc | grep -c '^[0-9]') -lt 10", "", true},
		{"echo \"$DACHS_TEST_TOKEN\"", "", true},
		{"cat /proc/1/cmdline | tr '\\0' ' ' | grep 'KEY[=]'", "", false},
		{"ls -A /run", "", true},
	} {
		out, exit := sh(t, ws, c.line)
		if (exit == 0) != c.ok || c.out != "" && out != c.out {
			t.Errorf("%s: %q, status %d", c.line, out, exit)
		}
	}
	if _, err := exec.LookPath("bash"); err == nil {
		if out, exit := sh(t, ws, "bash -c '"+connect+"'"); exit == 0 {
			t.Errorf("the network can be used: %s", out)
		}
		ws.Network = true
		if out, exit := sh(t, ws, "bash -c '"+connect+"'"); exit != 0 {
			t.Errorf("the network cannot be used: %s", out)
		}
		if out, exit := sh(t, ws, "cat /etc/resolv.conf >/dev/null"); exit != 0 {
			t.Errorf("no /etc/resolv.conf: %s", out)
		}
		ws.Network = false
	}
	if data, _ := os.ReadFile(dir + "/.git/hooks/pre-commit"); string(data) != "hook" {
		t.Errorf("the hook has changed: %q", data)
	}

	ws.ReadOnly = true
	if out, exit := sh(t, ws, "cat .git/hooks/pre-commit; echo x >a"); exit == 0 || !strings.HasPrefix(out, "hook") {
		t.Errorf("read-only: %q", out)
	}
	if info, err := ws.Info(t.Context()); err != nil || len(info.Shell) == 0 {
		t.Errorf("read-only: %+v, %v", info, err)
	}
}

func TestSandboxDoesNotStart(t *testing.T) {
	dir := t.TempDir()
	run := func(ws *workspace.Bubblewrap) error {
		_, err := ws.Run(t.Context(), justTrue)
		return err
	}
	err := run(&workspace.Bubblewrap{Local: workspace.Local{Dir: dir}, Program: "dachs-no-bwrap"})
	if !errors.Is(err, workspace.ErrUnavailable) || !strings.Contains(err.Error(), "bubblewrap") {
		t.Errorf("without the program: %v", err)
	}
	write(t, dir+"/bwrap", "#!/bin/sh\n")
	must(t, os.Chmod(dir+"/bwrap", 0o755))
	if err := run(&workspace.Bubblewrap{Local: workspace.Local{Dir: dir}, Program: filepath.Join(dir, "bwrap")}); err == nil || !strings.Contains(err.Error(), "can be changed") {
		t.Errorf("a program that commands can write: %v", err)
	}
	needBwrap(t)
	err = run(&workspace.Bubblewrap{Local: workspace.Local{Dir: dir}, Args: []string{"--no-such-option"}})
	if !errors.Is(err, workspace.ErrUnavailable) || !strings.Contains(err.Error(), "no-such-option") {
		t.Errorf("with a bad argument: %v", err)
	}
	if err := run(&workspace.Bubblewrap{Local: workspace.Local{Dir: dir, Writable: []string{"/"}}}); err == nil {
		t.Error("the whole machine is writable")
	}
}
