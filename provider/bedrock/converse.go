package bedrock

import (
	"cmp"
	"context"
	"errors"
	"io"
	"iter"
	"maps"
	"slices"
	"strings"
	"time"

	"github.com/ventrion/dachs/internal/httpx"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/internal/safehttp"
	"github.com/ventrion/dachs/jsonschema"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/native"
)

// Model returns a model served by the Converse API. Claude models also
// implement llm.TokenCounter.
func (c Client) Model(name string) llm.Model {
	m := &model{name: name, family: familyOf(name)}
	m.profile = m.family.profile()
	m.client, m.err = c.connect()
	if m.err == nil && m.family.traits.has(elsewhere) {
		m.err = llm.Unsupportedf("%s with the Converse API; use package openai with Client.Authorizer", name)
	}
	if m.family.traits.has(claude) {
		return &counter{m}
	}
	return m
}

type model struct {
	client  *httpx.Client
	err     error // why there can be no requests
	name    string
	family  family
	profile llm.Profile
	fetch   safehttp.Fetcher
}

func (m *model) Info() llm.Info {
	return llm.Info{Provider: provider, Name: m.name, Profile: m.profile}
}

func (m *model) Generate(ctx context.Context, p *llm.Prompt) (*llm.Response, error) {
	body, documents, err := m.body(ctx, p, false)
	if err != nil {
		return nil, err
	}
	var failure error
	r := m.reader(func(_ llm.StreamEvent, err error) bool { failure = err; return true }, documents)
	var whole chunk
	h, err := m.client.JSON(ctx, m.request("converse", p, body), &whole)
	if err != nil {
		return nil, err
	}
	if whole.Output == nil {
		return nil, m.malformed("the response has no output")
	}
	r.a.Response.ID = h.Get("X-Amzn-Requestid")
	r.read(&whole)
	r.finish()
	if failure != nil {
		return nil, failure
	}
	return r.a.Response, nil
}

func (m *model) Stream(ctx context.Context, p *llm.Prompt) iter.Seq2[llm.StreamEvent, error] {
	return func(yield func(llm.StreamEvent, error) bool) {
		body, documents, err := m.body(ctx, p, true)
		if err != nil {
			yield(nil, err)
			return
		}
		resp, err := m.client.Do(ctx, m.request("converse-stream", p, body))
		if err != nil {
			yield(nil, err)
			return
		}
		defer resp.Body.Close()
		r := m.reader(yield, documents)
		r.a.Response.ID = resp.Header.Get("X-Amzn-Requestid")
		for !r.a.Stopped() {
			f, err := readFrame(resp.Body)
			if err == io.EOF {
				break
			}
			if err != nil {
				if _, ok := errors.AsType[*llm.APIError](err); !ok && ctx.Err() == nil { // not a timeout
					err = m.malformed("the stream broke off: " + err.Error())
				}
				r.a.Fail(err)
				return
			}
			if f.kind != "event" {
				r.a.Fail(m.failure(f))
				return
			}
			var c chunk
			if err := jsonx.Unmarshal(f.payload, &c); err != nil {
				r.a.Fail(m.malformed(err.Error()))
				return
			}
			c.stop = f.name == "contentBlockStop"
			r.read(&c)
		}
		if r.a.Stopped() {
			return
		}
		if r.a.Response.FinishReason == "" {
			r.a.Fail(m.malformed("the stream ended without a stop reason"))
			return
		}
		r.finish()
	}
}

func (m *model) malformed(message string) error {
	return &llm.APIError{Provider: provider, Model: m.name, Kind: llm.ErrBadResponse, Message: message}
}

// failure turns an exception in a stream into an error.
func (m *model) failure(f frame) error {
	e := &llm.APIError{Provider: provider, Model: m.name, Code: f.name, Body: f.payload, Kind: llm.ErrOverloaded}
	httpx.Describe(e, f.payload)
	e.Message = cmp.Or(e.Message, f.message)
	classify(e)
	return e
}

func (m *model) request(operation string, p *llm.Prompt, body any) httpx.Request {
	id := cmp.Or(options(p.Settings).InferenceProfile, m.name)
	return httpx.Request{Path: path(id, operation), Body: body, Settings: p.Settings, Model: m.name}
}

// counter is a model whose tokens Bedrock can count.
type counter struct{ *model }

// CountTokens implements llm.TokenCounter.
func (m *counter) CountTokens(ctx context.Context, p *llm.Prompt) (int, error) {
	body, _, err := m.body(ctx, p, false)
	if err != nil {
		return 0, err
	}
	counted := map[string]any{}
	for _, k := range []string{"messages", "system", "toolConfig", "additionalModelRequestFields"} {
		if v, ok := body[k]; ok {
			counted[k] = v
		}
	}
	var out struct {
		Tokens int `json:"inputTokens"`
	}
	// Inference profiles are not accepted here, nor are the fields of other
	// requests that Settings.Body may have.
	r := httpx.Request{Path: path(foundation(m.name), "count-tokens"), Body: map[string]any{"input": map[string]any{"converse": counted}}, Settings: p.Settings, Model: m.name}
	r.Settings.Body = nil
	_, err = m.client.JSON(ctx, r, &out)
	return out.Tokens, err
}

// body builds the request. It also returns the labels of the documents in it.
func (m *model) body(ctx context.Context, p *llm.Prompt, stream bool) (map[string]any, []string, error) {
	if m.err != nil {
		return nil, nil, m.err
	}
	s, o, t := p.Settings, options(p.Settings), m.family.traits
	switch {
	case p.WantsImage:
		return nil, nil, llm.Unsupportedf("image output with %s", m.Info().ID())
	case o.Citations && !t.has(claude):
		return nil, nil, llm.Unsupportedf("citations with %s", m.Info().ID())
	case len(s.Stop) > 0 && t.has(noStop):
		return nil, nil, llm.Unsupportedf("stop sequences with %s", m.Info().ID())
	}

	fields, inference := m.settings(s, o)
	b := map[string]any{"inferenceConfig": inference}

	c := &conversation{model: m.Info().ID(), family: m.family, fetch: &m.fetch, cite: o.Citations}
	c.code = p.ToolChoice.Mode != llm.ChooseNone && slices.ContainsFunc(p.NativeTools, func(n llm.NativeTool) bool { return n.NativeKind() == native.KindCodeExecution })
	instructions, turns := p.Turns(llm.TurnOptions{})
	if err := c.build(ctx, turns); err != nil {
		return nil, nil, err
	}
	tools, choice, err := m.tools(p, c.called, fields)
	if err != nil {
		return nil, nil, err
	}
	if c.cited && (p.Output != nil || choice != nil && choice["auto"] == nil || slices.ContainsFunc(p.Tools, func(t llm.ToolSpec) bool { return t.Output })) {
		return nil, nil, llm.Unsupportedf("citations together with structured output or a forced tool call with %s", m.Info().ID())
	}
	if p.Output != nil && p.Output.Mode != llm.OutputPrompted {
		if b["outputConfig"], err = m.format(p.Output); err != nil {
			return nil, nil, err
		}
	}

	ttl := map[llm.Cache]time.Duration{llm.CacheShort: 5 * time.Minute, llm.CacheLong: time.Hour}[s.Cache]
	system := []block{}
	stable := 0 // blocks that are the same in every request
	for _, i := range instructions {
		if strings.TrimSpace(i.Text) == "" {
			continue
		}
		system = append(system, block{"text": i.Text})
		if !i.Dynamic && stable == len(system)-1 {
			stable++
		}
	}
	if ttl > 0 {
		if stable > 0 && t.has(cacheSystem) {
			system = slices.Insert(system, stable, m.family.cachePoint(ttl))
		}
		if len(tools) > 0 && t.has(cacheTools) {
			tools = append(tools, m.family.cachePoint(ttl))
		}
		c.markEnds(ttl)
	}
	limitCachePoints(tools, system, c.messages)

	b["messages"], b["system"] = c.messages, system
	if len(tools) > 0 {
		config := map[string]any{"tools": tools}
		if choice != nil {
			config["toolChoice"] = choice
		}
		b["toolConfig"] = config
	}
	if len(fields) > 0 {
		b["additionalModelRequestFields"] = fields
	}
	if len(o.ResponseFields) > 0 {
		b["additionalModelResponseFieldPaths"] = o.ResponseFields
	}
	if len(o.Metadata) > 0 {
		b["requestMetadata"] = o.Metadata
	}
	if o.Latency != "" {
		b["performanceConfig"] = map[string]any{"latency": o.Latency}
	}
	if s.ServiceTier != "" && s.ServiceTier != "auto" {
		b["serviceTier"] = map[string]any{"type": s.ServiceTier}
	}
	if g := o.Guardrail; g != nil {
		config := map[string]any{"guardrailIdentifier": g.ID, "guardrailVersion": g.Version}
		if g.Trace != "" {
			config["trace"] = g.Trace
		}
		if g.Async && stream {
			config["streamProcessingMode"] = "async"
		}
		b["guardrailConfig"] = config
	}
	return b, c.documents, nil
}

// answerReserve is what a budget for thinking leaves for the answer.
const answerReserve = 4096

// settings returns the fields that are passed on to the model as they are, and
// the settings that Converse has for all models.
func (m *model) settings(s llm.Settings, o Options) (fields, inference map[string]any) {
	t := m.family.traits
	fields, inference = m.family.thinking(s, o.ThinkingSummary), map[string]any{}
	maxTokens := s.MaxTokens
	if limit := m.family.output; limit > 0 { // without a limit, Claude stops early
		maxTokens = min(cmp.Or(maxTokens, limit), limit)
	} else if thinking, ok := fields["thinking"].(map[string]any); ok && maxTokens == 0 {
		if budget, ok := thinking["budget_tokens"].(int); ok { // which has to be below the limit
			maxTokens = budget + answerReserve
		}
	}
	if maxTokens > 0 {
		inference["maxTokens"] = maxTokens
	}
	if len(s.Stop) > 0 {
		inference["stopSequences"] = s.Stop
	}

	maps.Copy(fields, o.ModelFields)

	temperature, topP, topK := s.Temperature, s.TopP, s.TopK
	nova, _ := fields[novaThinking].(map[string]any)
	switch {
	case t.has(noSampling) || nova["maxReasoningEffort"] == "high":
		temperature, topP, topK = nil, nil, 0
	case t.has(claude) && m.family.thinks(fields):
		temperature, topK = nil, 0
		if topP != nil && *topP < 0.95 {
			topP = nil
		}
	case t.has(oneSampling) && temperature != nil:
		topP = nil
	}
	if temperature != nil {
		inference["temperature"] = *temperature
	}
	if topP != nil {
		inference["topP"] = *topP
	}
	if topK > 0 && t.has(claude) && fields["top_k"] == nil {
		fields["top_k"] = topK
	}
	if topK > 0 && strings.HasPrefix(m.family.prefix, "nova") && fields["inferenceConfig"] == nil {
		fields["inferenceConfig"] = map[string]any{"topK": topK}
	}
	return fields, inference
}

// thinking returns the fields that tell the model how much to think.
func (f family) thinking(s llm.Settings, summary string) map[string]any {
	fields := map[string]any{}
	if len(f.efforts) == 0 || s.Thinking == "" && summary == "" {
		return fields
	}
	var e llm.Effort
	if s.Thinking != "" {
		e = f.effortFor(s.Thinking)
	}
	switch {
	case f.effort == novaThinking && e == llm.EffortNone:
		fields[f.effort] = map[string]any{"type": "disabled"}
	case f.effort == novaThinking && e != "":
		fields[f.effort] = map[string]any{"type": "enabled", "maxReasoningEffort": string(e)}
	case f.effort == nestedEffort:
		reasoning := map[string]any{}
		if e != "" {
			reasoning["effort"] = string(e)
		}
		if summary != "" {
			reasoning["summary"] = summary
		}
		fields[f.effort] = reasoning
	case f.effort == claudeThinking:
		f.claudeThinking(fields, s, e, summary)
	case e != "":
		fields[f.effort] = string(e)
	}
	return fields
}

func (f family) claudeThinking(fields map[string]any, s llm.Settings, e llm.Effort, summary string) {
	t := f.traits
	switch {
	case e == llm.EffortNone:
		if t.has(betweenTools) {
			fields["thinking"] = map[string]any{"type": "between_tools"}
		} else if t.has(thinksUnasked) {
			fields["thinking"] = map[string]any{"type": "disabled"}
		}
	case t.has(adaptive):
		if e == "" && !t.has(thinksUnasked) {
			return // a summary alone does not turn thinking on
		}
		thinking := map[string]any{"type": "adaptive"}
		if summary != "" || s.Thinking != llm.EffortNone { // unlike a model that had to think
			thinking["display"] = cmp.Or(summary, "summarized")
		}
		fields["thinking"] = thinking
		if e != "" {
			fields["output_config"] = map[string]any{"effort": string(e)}
		}
	case e != "":
		budget := map[llm.Effort]int{
			llm.EffortMinimal: 1024, llm.EffortLow: 2048, llm.EffortMedium: 10_000,
			llm.EffortHigh: 16_384, llm.EffortXHigh: 32_768, llm.EffortMax: 32_768,
		}[e]
		if s.MaxTokens > 0 && budget >= s.MaxTokens { // the answer needs some as well
			budget = max(1024, s.MaxTokens-answerReserve)
		}
		fields["thinking"] = map[string]any{"type": "enabled", "budget_tokens": budget, "display": cmp.Or(summary, "summarized")}
	}
}

func (m *model) format(o *llm.OutputSpec) (any, error) {
	if !m.profile.JSONSchema {
		return nil, llm.Unsupportedf("output constrained by a schema with %s", m.Info().ID())
	}
	schema := m.schema(o.Schema)
	if !m.family.traits.has(outputOnly) {
		var err error
		if schema, err = enforceable(schema); err != nil {
			return nil, err
		}
	}
	text, err := jsonx.Marshal(schema)
	if err != nil {
		return nil, err
	}
	f := map[string]any{"name": o.Name, "schema": string(text)}
	if o.Description != "" {
		f["description"] = o.Description
	}
	return map[string]any{"textFormat": map[string]any{"type": "json_schema", "structure": map[string]any{"jsonSchema": f}}}, nil
}

// schema returns s in the form that the model understands.
func (m *model) schema(s *jsonschema.Schema) *jsonschema.Schema {
	if s == nil {
		return jsonschema.Object()
	}
	if m.family.traits.has(inlineRefs) {
		s, _ = jsonschema.Inline(s)
	}
	return s
}

// Names of what Amazon runs itself, and marks of their calls and results.
const (
	codeInterpreter = "nova_code_interpreter"
	grounding       = "nova_grounding"
	serverTool      = "server_tool_use"
	resultSuffix    = "_result"
)

// tools returns the tools to offer, and the choice between them. Called are the
// tools in the history, which all have to be declared. A choice that Converse
// has no word for is added to fields.
func (m *model) tools(p *llm.Prompt, called []string, fields map[string]any) (list []block, choice block, err error) {
	t, c := m.family.traits, p.ToolChoice
	none := c.Mode == llm.ChooseNone
	tools := p.Tools
	if len(c.Names) > 0 && (len(c.Names) > 1 || c.Mode == llm.ChooseAuto) {
		// Several names cannot be expressed, so offer only those tools.
		tools = slices.DeleteFunc(slices.Clone(tools), func(t llm.ToolSpec) bool { return !slices.Contains(c.Names, t.Name) })
	}
	if none && (len(called) == 0 || !t.has(claude)) {
		tools = nil
	}
	offered := map[string]bool{}
	for _, spec := range tools {
		tool := block{"name": spec.Name}
		if d := describe(spec); d != "" { // an empty one is refused
			tool["description"] = d
		}
		schema := m.schema(spec.Parameters)
		if m.profile.StrictTools && spec.Strict != nil && *spec.Strict {
			if s, err := enforceable(schema); err == nil {
				schema, tool["strict"] = s, true
			}
		}
		tool["inputSchema"] = block{"json": schema}
		list = append(list, block{"toolSpec": tool})
		offered[spec.Name] = true
	}
	functions := len(list)
	for _, name := range called {
		if !offered[name] {
			offered[name] = true
			list = append(list, block{"toolSpec": block{
				"name": name, "description": "This tool is not available any more. Do not call it.",
				"inputSchema": block{"json": block{"type": "object"}},
			}})
		}
	}
	for _, n := range p.NativeTools {
		if !m.profile.Supports(n.NativeKind()) {
			return nil, nil, llm.Unsupportedf("the native tool %s with %s", n.NativeKind(), m.Info().ID())
		}
		name := codeInterpreter
		switch n := n.(type) {
		case *native.CodeExecution:
			if len(n.Files) > 0 {
				return nil, nil, llm.Unsupportedf("files for code execution with Bedrock")
			}
		case *native.WebSearch:
			if len(n.AllowedDomains) > 0 || len(n.BlockedDomains) > 0 || n.CachedOnly {
				return nil, nil, llm.Unsupportedf("limiting a web search to domains or cached pages with Bedrock")
			}
			name = grounding
		}
		if !none {
			list = append(list, block{"systemTool": block{"name": name}})
		}
	}

	forced := c.Mode == llm.ChooseRequired
	thinks := m.family.thinks(fields)
	// Adaptive thinking gives way to a forced call, so that has to be asked for.
	calm := thinks && t.has(forcedCalm)
	can := t.has(chooses) && !t.has(noForcing) && (!calm || t.has(adaptive))
	should := can && !calm && !t.has(worseForced)
	switch {
	case none:
		if len(list) > 0 && t.has(claude) {
			fields["tool_choice"] = map[string]any{"type": "none"}
		}
		return list, nil, nil
	case forced && !can:
		return nil, nil, llm.Unsupportedf("forcing a tool call with %s and these settings", m.Info().ID())
	case functions == 0 || !t.has(chooses):
		return list, nil, nil
	case !forced && !(c.Mode == llm.ChooseDefault && p.NeedsTool && should):
		return list, block{"auto": block{}}, nil
	case len(c.Names) == 1:
		return list, block{"tool": block{"name": c.Names[0]}}, nil
	}
	return list, block{"any": block{}}, nil
}

// describe adds the return type to a tool's description if it is to be shown.
func describe(t llm.ToolSpec) string {
	if t.Returns == nil {
		return t.Description
	}
	return strings.TrimSpace(t.Description + "\n\nReturns JSON with this schema: " + string(jsonx.MustMarshal(t.Returns)))
}
