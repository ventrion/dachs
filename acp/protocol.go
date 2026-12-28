package acp

import (
	"cmp"
	"encoding/base64"
	"encoding/json/jsontext"
	"mime"
	"net/url"
	"path"
	"path/filepath"
	"strings"

	"github.com/ventrion/dachs/internal/jsonrpc"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
)

const protocolVersion = 1

// Codes of errors of this protocol.
const (
	codeLogin    = -32000
	codeNotFound = -32002
)

func invalid(format string, args ...any) error {
	return jsonrpc.Errorf(jsonrpc.CodeInvalidParams, format, args...)
}

func noSession(id string) error {
	return jsonrpc.Errorf(codeNotFound, "Resource not found").With(map[string]string{"sessionId": id})
}

// yes is a capability that has no details.
type yes struct{}

type implementation struct {
	Name    string `json:"name"`
	Title   string `json:"title,omitzero"`
	Version string `json:"version"`
}

type initializeRequest struct {
	ProtocolVersion    int                `json:"protocolVersion"`
	ClientCapabilities clientCapabilities `json:"clientCapabilities"`
	ClientInfo         *implementation    `json:"clientInfo,omitzero"`
}

type clientCapabilities struct {
	Auth struct {
		Terminal bool `json:"terminal,omitzero"`
	} `json:"auth,omitzero"`
	FS struct {
		Read  bool `json:"readTextFile"`
		Write bool `json:"writeTextFile"`
	} `json:"fs,omitzero"`
	Terminal    bool `json:"terminal,omitzero"`
	Elicitation struct {
		Form *yes `json:"form,omitzero"`
	} `json:"elicitation,omitzero"`
	Plan    *yes `json:"plan,omitzero"`
	Session struct {
		Compaction *yes `json:"compaction,omitzero"`
	} `json:"session,omitzero"`
}

type initializeResponse struct {
	ProtocolVersion   int               `json:"protocolVersion"`
	AgentCapabilities agentCapabilities `json:"agentCapabilities"`
	AgentInfo         *implementation   `json:"agentInfo,omitzero"`
	AuthMethods       []authMethod      `json:"authMethods"`
}

type agentCapabilities struct {
	LoadSession bool               `json:"loadSession"`
	Prompt      promptCapabilities `json:"promptCapabilities"`
	MCP         struct {
		HTTP bool `json:"http"`
		SSE  bool `json:"sse"`
	} `json:"mcpCapabilities"`
	Session struct {
		List                  *yes `json:"list,omitzero"`
		Delete                *yes `json:"delete,omitzero"`
		Title                 *yes `json:"title,omitzero"`
		AdditionalDirectories *yes `json:"additionalDirectories,omitzero"`
		SystemPrompt          *yes `json:"systemPrompt,omitzero"`
		Resume                *yes `json:"resume,omitzero"`
		Close                 *yes `json:"close,omitzero"`
	} `json:"sessionCapabilities"`
	Auth struct {
		Logout *yes `json:"logout,omitzero"`
	} `json:"auth,omitzero"`
}

type promptCapabilities struct {
	Image           bool `json:"image"`
	Audio           bool `json:"audio"`
	EmbeddedContext bool `json:"embeddedContext"`
}

type authMethod struct {
	Type        string            `json:"type,omitzero"`
	ID          string            `json:"id"`
	Name        string            `json:"name"`
	Description string            `json:"description,omitzero"`
	Args        []string          `json:"args,omitempty"`
	Env         map[string]string `json:"env,omitempty"`
}

// MCPServer is an MCP server that the agent should use in a session. It is a
// program to start or has a URL.
type MCPServer struct {
	Name string
	// Command, Args and Env say how to start a program that talks through its
	// standard input and output. Env is added to its environment.
	Command string
	Args    []string
	Env     map[string]string

	URL    string
	SSE    bool // whether the URL is one for the older transport with this name
	Header map[string]string
}

type nameValue struct {
	Name  string `json:"name"`
	Value string `json:"value"`
}

type mcpServer struct {
	Type    string       `json:"type,omitzero"`
	Name    string       `json:"name"`
	Command string       `json:"command,omitzero"`
	Args    *[]string    `json:"args,omitzero"`
	Env     *[]nameValue `json:"env,omitzero"`
	URL     string       `json:"url,omitzero"`
	Headers *[]nameValue `json:"headers,omitzero"`
}

type sessionRequest struct {
	SessionID    string        `json:"sessionId,omitzero"` // not for new ones
	Dir          string        `json:"cwd"`
	Dirs         []string      `json:"additionalDirectories,omitempty"`
	MCPServers   []mcpServer   `json:"mcpServers"`
	SystemPrompt *systemPrompt `json:"systemPrompt,omitzero"`
}

type systemPrompt struct {
	Mode    string  `json:"mode"`
	Content []block `json:"content"`
}

type sessionResponse struct {
	SessionID string         `json:"sessionId,omitzero"`
	Modes     *modes         `json:"modes,omitzero"`
	Options   []configOption `json:"configOptions,omitempty"`
}

type modes struct {
	Current   string `json:"currentModeId"`
	Available []mode `json:"availableModes"`
}

type mode struct {
	ID          string `json:"id"`
	Name        string `json:"name"`
	Description string `json:"description,omitzero"`
}

type configOption struct {
	ID          string         `json:"id"`
	Name        string         `json:"name"`
	Description string         `json:"description,omitzero"`
	Category    string         `json:"category,omitzero"`
	Type        string         `json:"type"`
	Current     jsontext.Value `json:"currentValue"`
	Options     []configValue  `json:"options,omitempty"`
}

type configValue struct {
	Value       string `json:"value"`
	Name        string `json:"name"`
	Description string `json:"description,omitzero"`
	// Group and Options are set if this is a group of values.
	Group   string        `json:"group,omitzero"`
	Options []configValue `json:"options,omitempty"`
}

type sessionInfo struct {
	ID      string   `json:"sessionId"`
	Dir     string   `json:"cwd"`
	Dirs    []string `json:"additionalDirectories,omitempty"`
	Title   string   `json:"title,omitzero"`
	Updated string   `json:"updatedAt,omitzero"`
}

// block is a piece of content.
type block struct {
	Type        string    `json:"type"`
	Text        string    `json:"text,omitzero"`
	Data        string    `json:"data,omitzero"`
	MediaType   string    `json:"mimeType,omitzero"`
	URI         string    `json:"uri,omitzero"`
	Name        string    `json:"name,omitzero"`
	Title       string    `json:"title,omitzero"`
	Description string    `json:"description,omitzero"`
	Resource    *resource `json:"resource,omitzero"`
}

type resource struct {
	URI       string  `json:"uri"`
	MediaType string  `json:"mimeType,omitzero"`
	Text      *string `json:"text,omitzero"`
	Blob      *string `json:"blob,omitzero"`
}

func textBlock(text string) block { return block{Type: "text", Text: text} }

// toBlock returns the block for a piece of content, and false if there is
// nothing to show.
func toBlock(c llm.Content) (block, bool) {
	switch c := c.(type) {
	case llm.Text:
		return textBlock(string(c)), c != ""
	case *llm.File:
		name := cmp.Or(c.Name, strings.TrimSuffix("file."+c.Extension(), "."))
		uri := c.Name
		if filepath.IsAbs(name) {
			uri = (&url.URL{Scheme: "file", Path: "/" + strings.TrimPrefix(filepath.ToSlash(name), "/")}).String()
		} else if u, err := url.Parse(uri); err != nil || u.Scheme == "" {
			uri = "attachment:///" + url.PathEscape(name)
		}
		switch {
		case c.URL != "":
			return block{Type: "resource_link", URI: c.URL, Name: name, MediaType: c.MediaType}, true
		case len(c.Data) == 0:
			return textBlock("[" + c.Label() + "]"), true
		case c.IsImage():
			return block{Type: "image", Data: c.Base64(), MediaType: c.MediaType}, true
		case c.IsAudio():
			return block{Type: "audio", Data: c.Base64(), MediaType: c.MediaType}, true
		case c.IsText():
			return block{Type: "resource", Resource: &resource{URI: uri, MediaType: c.MediaType, Text: new(string(c.Data))}}, true
		}
		return block{Type: "resource", Resource: &resource{URI: uri, MediaType: c.MediaType, Blob: new(c.Base64())}}, true
	}
	return block{}, false
}

// content returns what a block contains.
func (b *block) content() (llm.Content, error) {
	switch b.Type {
	case "text":
		return llm.Text(b.Text), nil
	case "image", "audio":
		data, err := base64.StdEncoding.DecodeString(b.Data)
		if err != nil || len(data) == 0 {
			return nil, invalid("The data of the %s is not valid Base64", b.Type)
		}
		if !strings.HasPrefix(b.MediaType, b.Type+"/") {
			return nil, invalid("%q is no media type of an %s", b.MediaType, b.Type)
		}
		return &llm.File{MediaType: b.MediaType, Name: b.URI, Data: data}, nil
	case "resource_link":
		if b.URI == "" {
			return nil, invalid("A resource link has no URI")
		}
		where := b.URI
		if name, ok := filePath(b.URI); ok {
			where = name
		}
		text := "[" + cmp.Or(b.Title, b.Name, path.Base(where)) + "](" + where + ")"
		if b.Description != "" {
			text += " (" + b.Description + ")"
		}
		return llm.Text(text), nil
	case "resource":
		r := b.Resource
		if r == nil || r.URI == "" || (r.Text == nil) == (r.Blob == nil) {
			return nil, invalid("A resource needs a URI and either text or a blob")
		}
		name := r.URI
		if file, ok := filePath(r.URI); ok {
			name = file
		}
		f := &llm.File{MediaType: r.MediaType, Name: name}
		if r.Text != nil {
			f.Data = []byte(*r.Text)
			if !f.IsText() {
				f.MediaType = "text/plain"
			}
		} else {
			data, err := base64.StdEncoding.DecodeString(*r.Blob)
			if err != nil {
				return nil, invalid("The data of %s is not valid Base64", r.URI)
			}
			f.Data = data
			f.MediaType = cmp.Or(f.MediaType, mime.TypeByExtension(path.Ext(name)), "application/octet-stream")
		}
		if len(f.Data) == 0 {
			return llm.Text("[" + name + " is empty]"), nil
		}
		return f, nil
	}
	return nil, invalid("Content of the type %q is not supported", b.Type)
}

// filePath returns the path of a file URI.
func filePath(uri string) (string, bool) {
	u, err := url.Parse(uri)
	if err != nil || u.Scheme != "file" || u.Host != "" && u.Host != "localhost" || u.Path == "" {
		return "", false
	}
	if len(u.Path) > 2 && u.Path[2] == ':' { // file:///C:/dir
		return u.Path[1:], true
	}
	return u.Path, true
}

// Kinds of tool calls, by which an editor chooses an icon and how to show them.
const (
	Read       = "read"
	Edit       = "edit"
	Delete     = "delete"
	Move       = "move"
	Search     = "search"
	Execute    = "execute"
	Think      = "think"
	Fetch      = "fetch"
	SwitchMode = "switch_mode"
	Other      = "other"
)

var kinds = map[tool.Kind]string{
	tool.Reads: Read, tool.Searches: Search, tool.Fetches: Fetch, tool.Thinks: Think, tool.Edits: Edit, tool.Executes: Execute,
}

// The states of a tool call.
const (
	Pending    = "pending" // waits for its arguments or for a permission
	InProgress = "in_progress"
	Completed  = "completed"
	Failed     = "failed"
)

// ToolCall is a tool call as an editor shows it.
type ToolCall struct {
	ID     string
	Name   string // of the tool, if it is known
	Title  string // what the call does, for people
	Kind   string // such as Read
	Status string // such as Pending
	// Content is what there is to see: results, changes, terminals.
	Content []Content
	// Locations are files the call is about. An editor can follow them.
	Locations []Location
	// Input and Output are what the tool was called with and what it has returned.
	Input, Output jsontext.Value
}

// Location is a place in a file.
type Location struct {
	Path string `json:"path"`          // absolute
	Line int    `json:"line,omitzero"` // counted from 1, or 0
}

// Content is something to show with a tool call. One of its fields is set.
type Content struct {
	Text     string // Markdown
	File     *llm.File
	Diff     *Diff
	Terminal string // the ID of a terminal of the editor, which shows its output
}

// Diff is the change of a file.
type Diff struct {
	Path string // absolute
	Old  string
	New  string
	// Created means that there was no file before.
	Created bool
}

// toolCall is the form of a [ToolCall] in messages. In an update, what is
// missing has not changed.
type toolCall struct {
	Update    string         `json:"sessionUpdate,omitzero"`
	ID        string         `json:"toolCallId"`
	Title     string         `json:"title,omitzero"`
	Name      string         `json:"name,omitzero"`
	Kind      string         `json:"kind,omitzero"`
	Status    string         `json:"status,omitzero"`
	Content   []toolContent  `json:"content,omitzero"`
	Locations []Location     `json:"locations,omitzero"`
	Input     jsontext.Value `json:"rawInput,omitzero"`
	Output    jsontext.Value `json:"rawOutput,omitzero"`
}

type toolContent struct {
	Type     string         `json:"type"`
	Content  *block         `json:"content,omitzero"`
	Path     string         `json:"path,omitzero"`
	OldText  jsontext.Value `json:"oldText,omitzero"`
	NewText  *string        `json:"newText,omitzero"`
	Terminal string         `json:"terminalId,omitzero"`
}
