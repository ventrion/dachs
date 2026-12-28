package mcp

import (
	"context"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"net/http"
	"net/url"
	"os/exec"
	"regexp"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/jsonschema"
	"github.com/ventrion/dachs/spec"
	"github.com/ventrion/dachs/tool"
)

// Register adds the ability "mcp" to a registry, with which the spec of an
// agent can ask for the tools of an MCP server:
//
//	use:
//	  - mcp: {url: "https://api.example.com/mcp", token: {env: EXAMPLE_TOKEN}, prefix: "example_"}
//
// A spec that starts a program with "command" is refused, unless allow is given
// and returns no error for it. It is called before every start, and may also
// change the command, for example to run it in a sandbox.
//
// Every run has a connection of its own, which ends with the run. To share one,
// give the agent a [Server] in Go.
func Register(r *spec.Registry, allow func(c *exec.Cmd) error) {
	r.Add("mcp", "Gives the agent the tools of an MCP server.", func(_ context.Context, c serverSpec) (agent.Option, error) {
		s, err := c.server(allow) // now, to find mistakes before the agent is used
		if err != nil {
			return nil, err
		}
		local := func(set tool.Set) tool.Set {
			if c.Prefix != "" {
				set = tool.Prefix(set, c.Prefix)
			}
			if c.Native {
				set = &fallback{s, set}
			}
			return set
		}
		o := PerRun(func(context.Context) (*Server, error) { return c.server(allow) }, local)
		if c.Native {
			o = agent.Options(o, s.native())
		}
		return o, nil
	})
}

type serverSpec struct {
	URL          string           `json:"url,omitzero" description:"Address of a server that is reached over HTTP"`
	Command      string           `json:"command,omitzero" description:"Program to start as a server, instead of url"`
	Args         []string         `json:"args,omitempty" description:"Arguments of the program"`
	Env          map[string]value `json:"env,omitempty" description:"Environment variables of the program, which does not see others"`
	Token        *spec.Env        `json:"token,omitzero" description:"Token to authenticate with"`
	Headers      map[string]value `json:"headers,omitempty" description:"HTTP headers"`
	Prefix       string           `json:"prefix,omitzero" description:"What to put in front of the names of the tools"`
	Tools        []string         `json:"tools,omitempty" description:"The only tools to offer"`
	Instructions bool             `json:"instructions,omitzero" description:"Pass on the instructions of the server"`
	Hints        bool             `json:"hints,omitzero" description:"Believe the server which of its tools only read"`
	Native       bool             `json:"native,omitzero" description:"Let the provider of the model use the server directly if it can"`
}

// value is a text or the name of an environment variable.
type value struct {
	Text string
	Env  *spec.Env
}

func (v *value) UnmarshalJSON(data []byte) error {
	if jsontext.Value(data).Kind() == '"' {
		return jsonx.Unmarshal(data, &v.Text)
	}
	return jsonx.Unmarshal(data, &v.Env, jsonx.Strict)
}

func (value) JSONSchema() *jsonschema.Schema {
	env, err := jsonschema.For[spec.Env]()
	if err != nil {
		panic(err)
	}
	return &jsonschema.Schema{AnyOf: []*jsonschema.Schema{jsonschema.String("The value, unless it is secret"), env}}
}

var secretName = regexp.MustCompile(`(?i)auth|cookie|token|secret|key|passw|credential|session|signature`)

// read returns the value called name. Secrets do not belong into a spec.
func (v value) read(name string) (string, error) {
	if v.Env != nil {
		return v.Env.Value()
	}
	if secretName.MatchString(name) {
		return "", fmt.Errorf(`%s looks like a secret, so take it from the environment: {"env": "NAME"}`, name)
	}
	return v.Text, nil
}

func (c *serverSpec) server(allow func(*exec.Cmd) error) (*Server, error) {
	s := &Server{AllowedTools: c.Tools, TrustInstructions: c.Instructions, TrustHints: c.Hints}
	if (c.URL == "") == (c.Command == "") {
		return nil, errors.New("either url or command is needed")
	}
	if c.Command != "" {
		if len(c.Headers) > 0 || c.Token != nil || c.Native {
			return nil, errors.New("headers, token and native are for servers with a url")
		}
		if allow == nil {
			return nil, errors.New("starting programs is not allowed here")
		}
		env := map[string]string{}
		for name, v := range c.Env {
			text, err := v.read(name)
			if err != nil {
				return nil, err
			}
			env[name] = text
		}
		s.Command = command(c.Command, c.Args, env)
		if err := allow(s.Command); err != nil {
			return nil, fmt.Errorf("%s: %w", c.Command, err)
		}
		return s, nil
	}

	if len(c.Args) > 0 || len(c.Env) > 0 {
		return nil, errors.New("args and env are for servers with a command")
	}
	u, err := url.Parse(c.URL)
	switch {
	case err != nil:
		return nil, errors.New("the url is malformed")
	case u.Scheme != "https" && u.Scheme != "http" || u.Host == "":
		return nil, errors.New("the url has to begin with https:// or http://")
	case u.User != nil:
		return nil, errors.New("the url contains a password; use token or headers")
	}
	for name := range u.Query() {
		if _, err := (value{}).read(name); err != nil {
			return nil, fmt.Errorf("the url has a parameter %s that looks like a secret; use token or headers", name)
		}
	}
	s.URL = c.URL
	if s.Token, err = c.Token.Value(); err != nil {
		return nil, err
	}
	for name, v := range c.Headers {
		text, err := v.read(name)
		if err != nil {
			return nil, err
		}
		if s.Header == nil {
			s.Header = http.Header{}
		}
		s.Header.Set(name, text)
	}
	return s, nil
}
