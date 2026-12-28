// Package native describes the tools model providers run themselves, such as
// web search. Give them to an agent with agent.Native. A provider reports the
// kinds it supports in llm.Profile.NativeTools and refuses the others.
//
// Fields that a provider has no equivalent for are ignored, unless ignoring
// them would widen what the model can do: a list of allowed domains is always
// enforced or refused.
package native

import "github.com/ventrion/dachs/llm"

// The kinds of native tools.
const (
	KindWebSearch       = "web_search"
	KindWebFetch        = "web_fetch"
	KindXSearch         = "x_search"
	KindCodeExecution   = "code_execution"
	KindImageGeneration = "image_generation"
	KindFileSearch      = "file_search"
	KindMemory          = "memory"
	KindMCP             = "mcp"
	KindToolSearch      = "tool_search"
	KindAdvisor         = "advisor"
	KindShell           = "shell"
)

// Location is where the user is, roughly.
type Location struct {
	City     string `json:"city,omitzero"`
	Region   string `json:"region,omitzero"`
	Country  string `json:"country,omitzero"` // ISO 3166-1 alpha-2, such as "NO"
	Timezone string `json:"timezone,omitzero"`
}

// WebSearch lets the model search the web.
type WebSearch struct {
	// ContextSize is how much of the results the model reads: low, medium or high.
	ContextSize    string    `json:"context_size,omitzero"`
	Location       *Location `json:"location,omitzero"`
	AllowedDomains []string  `json:"allowed_domains,omitempty"`
	BlockedDomains []string  `json:"blocked_domains,omitempty"`
	MaxUses        int       `json:"max_uses,omitzero"`
	// CachedOnly answers from the provider's index without visiting live pages.
	CachedOnly bool `json:"cached_only,omitzero"`
}

// WebFetch lets the model read pages at URLs that occur in the conversation.
type WebFetch struct {
	AllowedDomains []string `json:"allowed_domains,omitempty"`
	BlockedDomains []string `json:"blocked_domains,omitempty"`
	MaxUses        int      `json:"max_uses,omitzero"`
	MaxTokens      int      `json:"max_tokens,omitzero"` // per page
	Citations      bool     `json:"citations,omitzero"`
}

// XSearch lets the model search posts on X.
type XSearch struct {
	AllowedHandles []string `json:"allowed_handles,omitempty"`
	BlockedHandles []string `json:"blocked_handles,omitempty"`
	From           string   `json:"from,omitzero"` // YYYY-MM-DD
	To             string   `json:"to,omitzero"`
	Images         bool     `json:"images,omitzero"` // understand images in posts
	Videos         bool     `json:"videos,omitzero"`
}

// CodeExecution lets the model run code in the provider's sandbox.
type CodeExecution struct {
	// Files are uploaded files the code can read.
	Files []*llm.File `json:"files,omitempty"`
	// Container continues with the sandbox of an earlier response.
	Container string `json:"container,omitzero"`
	Memory    string `json:"memory,omitzero"` // such as "4g"
}

// ImageGeneration lets the model create and edit images.
type ImageGeneration struct {
	Model       string `json:"model,omitzero"`
	Size        string `json:"size,omitzero"`         // such as "1024x1024" or "2K"
	AspectRatio string `json:"aspect_ratio,omitzero"` // such as "16:9"
	Quality     string `json:"quality,omitzero"`      // low, medium, high or auto
	Background  string `json:"background,omitzero"`   // transparent, opaque or auto
	Format      string `json:"format,omitzero"`       // png, jpeg or webp
	Compression int    `json:"compression,omitzero"`
	Fidelity    string `json:"fidelity,omitzero"` // to input images: high or low
	Moderation  string `json:"moderation,omitzero"`
	Partial     int    `json:"partial,omitzero"` // number of previews while streaming
	Action      string `json:"action,omitzero"`  // generate, edit or auto
}

// FileSearch lets the model search files in stores kept by the provider.
type FileSearch struct {
	Stores     []string `json:"stores"`
	MaxResults int      `json:"max_results,omitzero"`
	// Filter is passed to the provider as it is.
	Filter any `json:"filter,omitzero"`
}

// Memory gives the model a directory of notes that outlives the conversation.
// The application stores it: add a function tool that serves the commands, for
// example with package kit/memory.
type Memory struct{}

// MCP connects the model to a remote MCP server through the provider. To run
// MCP tools from the application instead, see package mcp.
type MCP struct {
	Name         string            `json:"name"`
	URL          string            `json:"url,omitzero"`
	Connector    string            `json:"connector,omitzero"` // a connector hosted by the provider
	Token        string            `json:"-"`                  // sent as a bearer token
	Description  string            `json:"description,omitzero"`
	AllowedTools []string          `json:"allowed_tools,omitempty"`
	Headers      map[string]string `json:"-"`
}

// ToolSearch lets the provider search deferred tools itself. Agents add it
// when it is useful.
type ToolSearch struct {
	// Strategy is a provider's name for the kind of search, such as "bm25" or "regex".
	Strategy string `json:"strategy,omitzero"`
}

// Advisor lets the model consult a stronger one.
type Advisor struct {
	Model     string    `json:"model"`
	MaxUses   int       `json:"max_uses,omitzero"`
	MaxTokens int       `json:"max_tokens,omitzero"`
	Cache     llm.Cache `json:"cache,omitzero"`
}

// Shell lets the model run commands in a container of the provider.
type Shell struct {
	Container string `json:"container,omitzero"`
	// AllowedDomains can be reached from the container. The default is none.
	AllowedDomains []string `json:"allowed_domains,omitempty"`
}

func (*WebSearch) NativeKind() string       { return KindWebSearch }
func (*WebFetch) NativeKind() string        { return KindWebFetch }
func (*XSearch) NativeKind() string         { return KindXSearch }
func (*CodeExecution) NativeKind() string   { return KindCodeExecution }
func (*ImageGeneration) NativeKind() string { return KindImageGeneration }
func (*FileSearch) NativeKind() string      { return KindFileSearch }
func (*Memory) NativeKind() string          { return KindMemory }
func (*MCP) NativeKind() string             { return KindMCP }
func (*ToolSearch) NativeKind() string      { return KindToolSearch }
func (*Advisor) NativeKind() string         { return KindAdvisor }
func (*Shell) NativeKind() string           { return KindShell }
