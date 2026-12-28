package mcp

import (
	"bytes"
	"context"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"net/http"
	"os"
	"os/exec"
	"regexp"
	"runtime"
	"slices"
	"strings"
	"sync"

	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/tool"
)

// Servers are several servers used together. Their tools get the name of the
// server in front, as in github_search, so the names have to be different.
type Servers []*Server

// Load reads the servers from a configuration file in the format that many
// programs share, in the order of the file:
//
//	{"mcpServers": {
//		"files":  {"command": "mcp-server-files", "args": ["${HOME}/notes"], "env": {"LEVEL": "info"}},
//		"github": {"url": "https://api.example.com/mcp", "headers": {"Authorization": "Bearer ${GITHUB_TOKEN}"}}
//	}}
//
// ${NAME} stands for an environment variable, which has to be set, and
// ${NAME:-default} for one that does not. Servers with "disabled": true are
// skipped, and settings that are not known are ignored. Whoever can write the
// file can start programs.
//
// The programs do not inherit the environment, which often contains secrets,
// except for a few variables such as HOME and PATH.
func Load(filename string) (Servers, error) {
	data, err := os.ReadFile(filename)
	if err != nil {
		return nil, fmt.Errorf("mcp: %w", err)
	}
	s, err := Parse(data)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", filename, err)
	}
	return s, nil
}

// Parse is [Load] for a configuration that is not in a file.
func Parse(data []byte) (Servers, error) {
	var file struct {
		Servers jsontext.Value `json:"mcpServers"`
	}
	if err := jsonx.Unmarshal(data, &file); err != nil {
		return nil, fmt.Errorf("mcp: %w", err)
	}
	if file.Servers.Kind() != '{' {
		return nil, errors.New(`mcp: the configuration has no object "mcpServers"`)
	}
	servers := Servers{}
	// A map would lose the order.
	dec := jsontext.NewDecoder(bytes.NewReader(file.Servers))
	if _, err := dec.ReadToken(); err != nil {
		return nil, fmt.Errorf("mcp: %w", err)
	}
	for dec.PeekKind() != '}' {
		token, err := dec.ReadToken()
		if err != nil {
			return nil, fmt.Errorf("mcp: %w", err)
		}
		name := token.String()
		raw, err := dec.ReadValue()
		if err != nil {
			return nil, fmt.Errorf("mcp: %w", err)
		}
		s, err := parseServer(name, raw)
		if err != nil {
			return nil, fmt.Errorf("mcp: server %s: %w", name, err)
		}
		if s != nil {
			servers = append(servers, s)
		}
	}
	return servers, nil
}

func parseServer(name string, raw jsontext.Value) (*Server, error) {
	var c struct {
		Type     string            `json:"type"`
		Command  string            `json:"command"`
		Args     []string          `json:"args"`
		Env      map[string]string `json:"env"`
		Dir      string            `json:"cwd"`
		URL      string            `json:"url"`
		Headers  map[string]string `json:"headers"`
		Disabled bool              `json:"disabled"`
	}
	if err := jsonx.Unmarshal(raw, &c); err != nil {
		return nil, err
	}
	if c.Disabled {
		return nil, nil
	}
	var missing []error
	expand := func(s *string) {
		var err error
		if *s, err = expandEnv(*s); err != nil {
			missing = append(missing, err)
		}
	}
	for _, s := range []*string{&c.Command, &c.Dir, &c.URL} {
		expand(s)
	}
	for i := range c.Args {
		expand(&c.Args[i])
	}
	for _, m := range []map[string]string{c.Env, c.Headers} {
		for key, value := range m {
			expand(&value)
			m[key] = value
		}
	}
	if missing != nil {
		return nil, errors.Join(missing...)
	}

	s := &Server{Name: name}
	switch {
	case c.Command != "":
		s.Command = command(c.Command, c.Args, c.Env)
		s.Command.Dir = c.Dir
	case c.URL != "":
		s.URL, s.SSE = c.URL, c.Type == "sse"
		for key, value := range c.Headers {
			if s.Header == nil {
				s.Header = http.Header{}
			}
			s.Header.Set(key, value)
		}
	default:
		return nil, errors.New("neither a command nor a url")
	}
	return s, nil
}

var envReference = regexp.MustCompile(`\$\{([^}:]+)(:-([^}]*))?\}`)

// expandEnv replaces references to environment variables.
func expandEnv(s string) (string, error) {
	var missing []error
	s = envReference.ReplaceAllStringFunc(s, func(ref string) string {
		m := envReference.FindStringSubmatch(ref)
		value, ok := os.LookupEnv(m[1])
		switch {
		case ok:
			return value
		case m[2] == "":
			missing = append(missing, fmt.Errorf("the environment variable %s is not set", m[1]))
		}
		return m[3]
	})
	return s, errors.Join(missing...)
}

// inherited are the environment variables that programs need to work at all.
var inherited = map[bool][]string{
	false: {"HOME", "LOGNAME", "PATH", "SHELL", "TERM", "USER"},
	true: {"APPDATA", "HOMEDRIVE", "HOMEPATH", "LOCALAPPDATA", "PATH", "PATHEXT", "PROCESSOR_ARCHITECTURE",
		"SYSTEMDRIVE", "SYSTEMROOT", "TEMP", "USERNAME", "USERPROFILE"},
}

// command returns a command that does not see the environment of this program,
// except for what everyone needs.
func command(name string, args []string, env map[string]string) *exec.Cmd {
	c := exec.Command(name, args...)
	c.Env = []string{} // nil would mean all of it
	for _, key := range inherited[runtime.GOOS == "windows"] {
		if value, ok := os.LookupEnv(key); ok {
			c.Env = append(c.Env, key+"="+value)
		}
	}
	for key, value := range env {
		c.Env = append(c.Env, key+"="+value)
	}
	slices.Sort(c.Env[len(c.Env)-len(env):])
	return c
}

// Tools implements tool.Set. The servers are asked at the same time.
func (all Servers) Tools(ctx context.Context) ([]tool.Tool, error) {
	lists := make([][]tool.Tool, len(all))
	errs := make([]error, len(all))
	var wg sync.WaitGroup
	for i, s := range all {
		wg.Go(func() {
			prefix := illegal.ReplaceAllString(s.name(), "_") + "_"
			lists[i], errs[i] = tool.Prefix(s, prefix).Tools(ctx)
			for j := range lists[i] {
				t := &lists[i][j]
				t.Name = shorten(t.Name, t.Name, false)
			}
		})
	}
	wg.Wait()
	return slices.Concat(lists...), errors.Join(errs...)
}

// Instructions implements tool.Instructor.
func (all Servers) Instructions(ctx context.Context) (string, error) {
	var texts []string
	for _, s := range all {
		text, err := s.Instructions(ctx)
		if err != nil {
			return "", err
		}
		if text != "" {
			texts = append(texts, "About the tools whose names begin with "+illegal.ReplaceAllString(s.name(), "_")+"_:\n"+text)
		}
	}
	return strings.Join(texts, "\n\n"), nil
}

// Close closes all servers.
func (all Servers) Close() error {
	errs := make([]error, len(all))
	var wg sync.WaitGroup
	for i, s := range all {
		wg.Go(func() { errs[i] = s.Close() })
	}
	wg.Wait()
	return errors.Join(errs...)
}
