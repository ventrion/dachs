package workspace

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"unicode"
)

// SSH starts programs on another machine with the program ssh, which uses the
// settings, keys and known hosts of the user:
//
//	ws := &workspace.Remote{Exec: (&workspace.SSH{Host: "me@build.example.com"}).Exec, Dir: "/srv/project"}
//
// ssh cannot ask for anything, so the host has to be known and a key available.
// Agent and port forwarding are off, because commands there could use them.
//
// A [Remote] keeps some connections for its calls. With ControlMaster,
// ControlPath and ControlPersist in ~/.ssh/config or Args they are made faster.
// One that is dead for a minute is given up.
type SSH struct {
	// Host is where to connect: a host name, with a user if necessary, or a
	// name from ~/.ssh/config.
	Host string
	// Args are further arguments for ssh, such as "-p", "2222". They take
	// precedence over what is set here.
	Args []string
	// Program is the path of ssh if it is not in PATH.
	Program string
}

// Exec runs a program on the other machine. It is meant for [Remote.Exec].
func (s *SSH) Exec(ctx context.Context, args []string, stdin io.Reader, stdout, stderr io.Writer) error {
	if s.Host == "" || s.Host[0] == '-' || strings.ContainsFunc(s.Host, func(r rune) bool { return unicode.IsControl(r) || unicode.IsSpace(r) }) {
		return fmt.Errorf("workspace: %q is not a host", s.Host)
	}
	// The other side gets a line for the user's login shell.
	line := make([]string, len(args))
	for i, a := range args {
		if strings.ContainsRune(a, 0) {
			return errors.New("workspace: NUL in an argument")
		}
		line[i] = quote(a)
	}
	// Of an option -o the first one counts, of the others the last.
	argv := append([]string{"-a", "-x", "-T"}, s.Args...)
	argv = append(argv, "-o", "BatchMode=yes", "-o", "ClearAllForwardings=yes", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4", "--", s.Host, strings.Join(line, " "))
	return client(ctx, cmp.Or(s.Program, "ssh"), argv, stdin, stdout, stderr)
}

// client runs a program that connects to another place. Unlike a command it is
// trusted and gets the environment of this process.
func client(ctx context.Context, program string, args []string, stdin io.Reader, stdout, stderr io.Writer) error {
	path, err := exec.LookPath(program)
	if err == nil {
		path, err = filepath.Abs(path)
	}
	if err != nil {
		return err
	}
	dir, err := os.Getwd()
	if err != nil {
		return err
	}
	p := &process{path: path, args: append([]string{program}, args...), dir: dir, env: os.Environ(), stdin: stdin, stdout: stdout, stderr: stderr, client: true}
	exit, err := p.run(ctx)
	if err == nil && exit != 0 {
		err = fmt.Errorf("%s: exit status %d", filepath.Base(program), exit)
	}
	return err
}
