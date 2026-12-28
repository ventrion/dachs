package workspace_test

import (
	"crypto/rand"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/ventrion/dachs/workspace"
	"github.com/ventrion/dachs/workspace/workspacetest"
)

func TestLocal(t *testing.T) {
	t.Parallel()
	workspacetest.Run(t, func(t *testing.T) workspace.Workspace { return &workspace.Local{Dir: t.TempDir()} })
}

func TestMemory(t *testing.T) {
	t.Parallel()
	workspacetest.Run(t, func(t *testing.T) workspace.Workspace { return &workspace.Memory{} })
}

func needBwrap(t *testing.T) {
	t.Helper()
	ws := &workspace.Bubblewrap{Local: workspace.Local{Dir: t.TempDir()}}
	if _, err := ws.Run(t.Context(), &workspace.Command{Args: []string{"true"}}); err != nil {
		t.Skip(err)
	}
}

func TestBubblewrap(t *testing.T) {
	t.Parallel()
	needBwrap(t)
	workspacetest.Run(t, func(t *testing.T) workspace.Workspace {
		return &workspace.Bubblewrap{Local: workspace.Local{Dir: t.TempDir()}}
	})
}

// fakeSSH installs a program that takes the arguments of ssh and passes the
// line to a shell of this machine, in a session of its own, like sshd does.
func fakeSSH(t *testing.T, home string) string {
	t.Helper()
	file := filepath.Join(t.TempDir(), "ssh")
	script := `#!/bin/sh
while [ "$1" != -- ]; do
	[ $# -gt 0 ] || exit 255
	echo "$1" >>` + file + `.args
	shift
done
[ "$2" = test@host ] || { echo "ssh: Could not resolve hostname $2" >&2; exit 255; }
cd ` + home + ` && echo "Welcome to the machine" && echo "motd" >&2
exec env -i HOME=` + home + ` PATH="$PATH" setsid -w /bin/sh -c "$3"
`
	if err := os.WriteFile(file, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	return file
}

func TestSSH(t *testing.T) {
	t.Parallel()
	if _, err := exec.LookPath("setsid"); err != nil {
		t.Skip(err)
	}
	workspacetest.Run(t, func(t *testing.T) workspace.Workspace {
		home := t.TempDir()
		if err := os.Mkdir(filepath.Join(home, "project dir"), 0o755); err != nil {
			t.Fatal(err)
		}
		ws := &workspace.Remote{Exec: (&workspace.SSH{Host: "test@host", Program: fakeSSH(t, home)}).Exec, Dir: "project dir"}
		t.Cleanup(func() { ws.Close() })
		return ws
	})
}

const testImage = "docker.io/library/postgres:17-alpine"

// containerImage returns the image for tests, which is not downloaded.
func containerImage(t *testing.T, mounts ...workspace.Mount) workspace.Image {
	t.Helper()
	if testing.Short() {
		t.Skip("short")
	}
	out, err := exec.Command("podman", "image", "exists", testImage).CombinedOutput()
	if err != nil {
		t.Skipf("podman with %s: %v %s", testImage, err, out)
	}
	return workspace.Image{
		Name: testImage, Program: "podman", Container: "dachs-ws-test-" + strings.ToLower(rand.Text()),
		Args: []string{"--pull=never"}, Mounts: mounts,
	}
}

func TestContainer(t *testing.T) {
	t.Parallel()
	c, err := containerImage(t).Start(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if err := c.Close(); err != nil {
			t.Error(err)
		}
		if out, err := exec.Command("podman", "container", "exists", c.ID).CombinedOutput(); err == nil {
			t.Errorf("the container is still there: %s", out)
		}
	})
	var n atomic.Int32
	workspacetest.Run(t, func(t *testing.T) workspace.Workspace {
		ws := &workspace.Remote{Exec: c.Exec}
		t.Cleanup(func() { ws.Close() })
		dir := fmt.Sprintf("/tmp/test %d", n.Add(1))
		if exit, err := ws.Run(t.Context(), &workspace.Command{Args: []string{"mkdir", dir}}); err != nil || exit != 0 {
			t.Fatal(exit, err)
		}
		ws.Dir = dir
		return ws
	})
}
