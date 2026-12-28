package mcp

import (
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	sdk "github.com/modelcontextprotocol/go-sdk/mcp"
)

func TestLoad(t *testing.T) {
	t.Setenv("MCP_KEY", "k3y")
	t.Setenv("MCP_EMPTY", "")
	t.Setenv("MCP_SECRET", "not for programs")
	os.Unsetenv("MCP_UNSET")
	file := filepath.Join(t.TempDir(), "mcp.json")
	err := os.WriteFile(file, []byte(`{
		"theme": "dark",
		"mcpServers": {
			"zeta": {"command": "sh", "args": ["-c", "${MCP_UNSET:-echo}", "${unclosed", "$MCP_KEY"], "env": {"B": "${MCP_KEY}", "A": "${MCP_EMPTY:-x}"}, "cwd": "/tmp/${MCP_KEY}", "url": "ignored", "timeout": 5},
			"off": {"disabled": true, "command": "${MCP_UNSET}"},
			"alpha": {"url": "https://${MCP_UNSET:-a.example}/mcp", "headers": {"x-key": "Bearer ${MCP_KEY}"}, "command": null, "args": null, "env": null},
			"mid": {"type": "sse", "url": "http://b.example/events"}
		}
	}`), 0o600)
	if err != nil {
		t.Fatal(err)
	}
	all, err := Load(file)
	if err != nil {
		t.Fatal(err)
	}
	if len(all) != 3 || all[0].Name != "zeta" || all[1].Name != "alpha" || all[2].Name != "mid" {
		t.Fatalf("%+v", all)
	}
	c := all[0].Command
	if !slices.Equal(c.Args, []string{"sh", "-c", "echo", "${unclosed", "$MCP_KEY"}) || c.Dir != "/tmp/k3y" || all[0].URL != "" {
		t.Errorf("command = %+v", c)
	}
	if n := len(c.Env); n < 3 || c.Env[n-2] != "A=" || c.Env[n-1] != "B=k3y" || !slices.Contains(c.Env, "PATH="+os.Getenv("PATH")) {
		t.Errorf("env = %q", c.Env)
	}
	if strings.Contains(strings.Join(c.Env, " "), "not for programs") {
		t.Error("the program sees the environment")
	}
	if all[1].URL != "https://a.example/mcp" || all[1].Header.Get("X-Key") != "Bearer k3y" || all[1].Command != nil || !all[2].SSE || all[1].SSE {
		t.Errorf("%+v %+v", all[1], all[2])
	}
}

func TestParseFails(t *testing.T) {
	os.Unsetenv("MCP_UNSET")
	for in, want := range map[string]string{
		`{`:                                     "mcp: ",
		`{"servers": {}}`:                       "no object",
		`{"mcpServers": 1}`:                     "no object",
		`{"mcpServers": {"a": {}}}`:             "server a: neither",
		`{"mcpServers": {"a": {"command": 5}}}`: "server a",
		`{"mcpServers": {"a": {"url": "${MCP_UNSET}", "headers": {"X": "${MCP_NO}"}}}}`: "MCP_UNSET is not set",
	} {
		if _, err := Parse([]byte(in)); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%s: %v", in, err)
		}
	}
	if s, err := Parse([]byte(`{"mcpServers": {}}`)); err != nil || len(s) != 0 {
		t.Errorf("%v, %v", s, err)
	}
	if _, err := Load(filepath.Join(t.TempDir(), "none.json")); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("err = %v", err)
	}
	bad := filepath.Join(t.TempDir(), "bad.json")
	os.WriteFile(bad, []byte("[]"), 0o600)
	if _, err := Load(bad); err == nil || !strings.Contains(err.Error(), "bad.json") {
		t.Errorf("err = %v", err)
	}
}

func TestServers(t *testing.T) {
	noLeaks(t)
	one, _ := connected(t, newServer(&sdk.ServerOptions{Instructions: "First."}), "")
	two, _ := connected(t, newServer(&sdk.ServerOptions{Instructions: "Second."}), "")
	one.Name, two.Name = "my server", strings.Repeat("x", 62)
	one.TrustInstructions = true
	all := Servers{one, two}
	tools, err := all.Tools(t.Context())
	if err != nil || len(tools) != 2 || tools[0].Name != "my_server_echo" || len(tools[1].Name) != 64 || tools[1].Err() != nil {
		t.Fatalf("%v, %v", names(tools), err)
	}
	if v, err := tools[1].Handler(t.Context(), []byte(`{"text":"x"}`)); err != nil {
		t.Errorf("%v, %v", v, err)
	}
	if text, err := all.Instructions(t.Context()); err != nil || text != "About the tools whose names begin with my_server_:\nFirst." {
		t.Errorf("%q, %v", text, err)
	}
	if err := all.Close(); err != nil {
		t.Error(err)
	}
	if _, err := all.Tools(t.Context()); !errors.Is(err, errClosed) {
		t.Errorf("err = %v", err)
	}
	if _, err := all.Instructions(t.Context()); !errors.Is(err, errClosed) {
		t.Errorf("err = %v", err)
	}
}
