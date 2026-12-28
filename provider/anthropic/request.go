package anthropic

import (
	"cmp"
	"context"
	"errors"
	"iter"
	"maps"
	"net/http"
	"slices"
	"strings"
	"time"

	"github.com/ventrion/dachs/internal/httpx"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/internal/safehttp"
	"github.com/ventrion/dachs/jsonschema"
	"github.com/ventrion/dachs/llm"
)

const (
	messagesEndpoint = "/v1/messages"
	countEndpoint    = "/v1/messages/count_tokens"
)

// Features that have to be asked for in the header anthropic-beta.
const (
	betaHeader        = "Anthropic-Beta"
	betaAdvisor       = "advisor-tool-2026-03-01"
	betaBinding       = "thinking-binding-controls-2026-08-01"
	betaCompact       = "compact-2026-01-12" // when a limit is reached
	betaCompactNow    = "compact-2026-09-04" // on demand
	betaContext       = "context-management-2025-06-27"
	betaFallback      = "server-side-fallback-2026-07-01"
	betaFast          = "fast-mode-2026-02-01"
	betaInterleaved   = "interleaved-thinking-2025-05-14"
	betaMCP           = "mcp-client-2025-11-20"
	betaThinkingNotes = "thinking-display-updates-2026-08-18"
)

const (
	// maxUnstreamed is the largest max_tokens for which a response may be
	// awaited in one piece. Anthropic's own clients refuse to wait for more,
	// because connections break when nothing arrives for ten minutes.
	maxUnstreamed    = 21_333
	defaultMaxTokens = 16_384 // for models with unknown limits
	minBudget        = 1024
	answerReserve    = 4096 // what a thinking budget leaves for the answer
)

type model struct {
	client     *httpx.Client
	name       string
	platform   platform
	family     family
	profile    llm.Profile
	noSampling bool
	fetch      safehttp.Fetcher
}

func (m *model) Info() llm.Info {
	return llm.Info{Provider: m.client.Provider, Name: m.name, Profile: m.profile}
}

func (m *model) Generate(ctx context.Context, p *llm.Prompt) (*llm.Response, error) {
	d, err := m.draft(ctx, p)
	if err != nil {
		return nil, err
	}
	return m.generate(ctx, d)
}

func (m *model) generate(ctx context.Context, d *draft) (*llm.Response, error) {
	if limit, _ := d.body["max_tokens"].(int); limit > maxUnstreamed {
		return llm.Collect(m.stream(ctx, d))
	}
	start := time.Now()
	var out reply
	if err := m.send(ctx, messagesEndpoint, d, &out); err != nil {
		return nil, err
	}
	resp, err := m.read(&out)
	if err == nil {
		resp.Time, resp.Duration = start, time.Since(start)
	}
	return resp, err
}

func (m *model) Stream(ctx context.Context, p *llm.Prompt) iter.Seq2[llm.StreamEvent, error] {
	return func(yield func(llm.StreamEvent, error) bool) {
		d, err := m.draft(ctx, p)
		if err != nil {
			yield(nil, err)
			return
		}
		m.stream(ctx, d)(yield)
	}
}

func (m *model) stream(ctx context.Context, d *draft) iter.Seq2[llm.StreamEvent, error] {
	return func(yield func(llm.StreamEvent, error) bool) {
		d.body["stream"] = true
		r := newReader(m, yield)
		for again := true; again; {
			again = false
			req, err := d.request(ctx, messagesEndpoint)
			if err != nil {
				r.a.Fail(err)
				return
			}
			for ev, err := range m.client.Events(ctx, req) {
				if err != nil {
					if again = d.repair(err); again {
						break
					}
					r.a.Fail(err)
					return
				}
				if r.event(ev.Data); r.done || r.a.Stopped() {
					return
				}
			}
		}
		r.a.Fail(m.malformed("the stream ended early", nil))
	}
}

// send sends a draft and decodes the answer into out.
func (m *model) send(ctx context.Context, endpoint string, d *draft, out any) error {
	for {
		req, err := d.request(ctx, endpoint)
		if err != nil {
			return err
		}
		if _, err = m.client.JSON(ctx, req, out); err == nil || !d.repair(err) {
			return err
		}
	}
}

func (m *model) malformed(message string, body []byte) error {
	return &llm.APIError{Provider: m.client.Provider, Model: m.name, Kind: llm.ErrBadResponse, Message: message, Body: body}
}

// draft is a request in the making.
type draft struct {
	m       *model
	p       *llm.Prompt
	options Options

	body     map[string]any // without the following three
	system   []block
	messages []message
	tools    []block

	output   map[string]any // output_config
	betas    []string
	thinks   bool       // the model is going to think
	cites    bool       // some documents are to be cited
	sandbox  bool       // code can be executed
	searches bool       // deferred tools can be found
	advised  bool       // an advisor can be consulted
	memory   block      // takes the place of the function tool that stores the notes
	boundary int        // number of blocks in system before the first that is dynamic
	enforced complexity // of the schemas that constrain the model
	uploads  []string   // IDs of files for the sandbox
	// container is set if the sandbox was taken from the history, so that it
	// may have expired.
	container bool
}

// draft prepares the request for a prompt.
func (m *model) draft(ctx context.Context, p *llm.Prompt) (*draft, error) {
	d := &draft{m: m, p: p, options: options(p.Settings), body: map[string]any{"model": m.name}, output: map[string]any{}}
	d.need(d.options.Betas...)
	for _, h := range []http.Header{m.client.Header, p.Settings.Headers} { // later ones would replace ours
		for _, v := range h.Values(betaHeader) {
			for name := range strings.SplitSeq(v, ",") {
				d.need(strings.TrimSpace(name))
			}
		}
	}
	d.think()
	if err := d.addTools(); err != nil {
		return nil, err
	}
	if err := d.addMessages(ctx); err != nil {
		return nil, err
	}
	if err := d.constrainOutput(); err != nil {
		return nil, err
	}
	d.addSettings()
	d.cache()
	return d, nil
}

// need adds beta features to the header.
func (d *draft) need(betas ...string) {
	for _, b := range betas {
		if b != "" && !slices.Contains(d.betas, b) {
			d.betas = append(d.betas, b)
		}
	}
}

func (d *draft) betaList() string { return strings.Join(d.betas, ",") }

// parameters returns the complete body.
func (d *draft) parameters() map[string]any {
	b := maps.Clone(d.body)
	b["messages"] = d.messages
	if len(d.system) > 0 {
		b["system"] = d.system
	}
	if len(d.tools) > 0 {
		b["tools"] = d.tools
	}
	if len(d.output) > 0 {
		b["output_config"] = d.output
	}
	return b
}

func (d *draft) request(ctx context.Context, endpoint string) (httpx.Request, error) {
	req := httpx.Request{Path: endpoint, Body: d.parameters(), Header: http.Header{}, Settings: d.p.Settings, Model: d.m.name}
	if len(d.betas) > 0 {
		req.Header.Set(betaHeader, d.betaList())
		req.Settings.Headers = req.Settings.Headers.Clone()
		req.Settings.Headers.Del(betaHeader)
	}
	if d.m.client.BaseURL == "" {
		return req, errNoAddress
	}
	if route := d.m.platform.route; route != nil {
		var err error
		if req.Path, err = route(ctx, endpoint, req.Body.(map[string]any)); err != nil {
			return req, err
		}
	}
	return req, nil
}

// repair changes the draft if the API refused it for something that the
// history brought along and that can be left out, and reports whether it did.
func (d *draft) repair(err error) bool {
	e, ok := errors.AsType[*llm.APIError](err)
	switch {
	case !ok:
		return false
	case d.container && (e.Status == http.StatusNotFound && strings.Contains(e.Message, "Container not found") ||
		e.Status == http.StatusInternalServerError && len(d.uploads) > 0): // the same, as reported when there are files
		// Sandboxes expire. The model gets a new one.
		d.container = false
		delete(d.body, "container")
		return true
	case e.Status == http.StatusBadRequest && strings.Contains(e.Message, "bound to a different conversation"):
		// Something before the thinking has changed since, such as a message
		// that was removed to save tokens. The thinking is lost then.
		return d.dropStaleThinking()
	}
	return false
}

// dropStaleThinking asks the API to ignore thinking that no longer belongs to
// the conversation. It reports whether that is new.
func (d *draft) dropStaleThinking() bool {
	thinking, _ := d.body["thinking"].(map[string]any)
	if thinking == nil {
		thinking = map[string]any{"type": "adaptive"}
	}
	if thinking["type"] != "adaptive" || thinking["block_binding"] != nil {
		return false
	}
	thinking["block_binding"] = map[string]any{"prefix_mismatch_behavior": "drop_block"}
	d.body["thinking"] = thinking
	d.need(betaBinding)
	return true
}

var thinkingBudgets = map[llm.Effort]int{
	llm.EffortMinimal: minBudget, llm.EffortLow: 2048, llm.EffortMedium: 10_000,
	llm.EffortHigh: 16_384, llm.EffortXHigh: 32_768, llm.EffortMax: 32_768,
}

// think sets thinking, effort and max_tokens, which depend on each other.
func (d *draft) think() {
	f, s, o := d.m.family, d.p.Settings, d.options
	limit := s.MaxTokens
	if f.output > 0 && limit > f.output && !slices.ContainsFunc(d.betas, func(b string) bool { return strings.HasPrefix(b, "output-") }) {
		limit = f.output
	}
	var thinking map[string]any
	effort, budget := o.Effort, 0
	asked := s.Thinking != llm.EffortDefault || o.ThinkingBudget > 0
	switch {
	case s.Thinking == llm.EffortNone && f.off != "":
		thinking = map[string]any{"type": f.off}
	case s.Thinking == llm.EffortNone && f.traits.has(thinksUnasked):
		thinking, effort = map[string]any{"type": "adaptive"}, cmp.Or(effort, llm.EffortLow)
	case s.Thinking == llm.EffortNone:
	case asked && f.traits.has(budgets) && (o.ThinkingBudget > 0 || !f.traits.has(adaptive)):
		budget = max(minBudget, cmp.Or(o.ThinkingBudget, thinkingBudgets[s.Thinking], thinkingBudgets[llm.EffortMedium]))
	case asked && f.traits.has(adaptive):
		thinking, effort = map[string]any{"type": "adaptive", "display": cmp.Or(o.ThinkingDisplay, "summarized")}, cmp.Or(effort, s.Thinking)
	case o.ThinkingDisplay != "" && f.traits.has(thinksUnasked):
		thinking = map[string]any{"type": "adaptive", "display": o.ThinkingDisplay}
	}
	if limit == 0 {
		limit = cmp.Or(f.output, max(defaultMaxTokens, budget+answerReserve))
	}
	if budget >= limit && !slices.Contains(d.betas, betaInterleaved) {
		budget = max(minBudget, limit-answerReserve)
	}
	if budget > 0 && limit > minBudget { // there is no room for thinking otherwise
		thinking = map[string]any{"type": "enabled", "budget_tokens": budget}
		if o.ThinkingDisplay != "" {
			thinking["display"] = o.ThinkingDisplay
		}
	}
	if thinking != nil {
		d.body["thinking"] = thinking
		if thinking["display"] == "updates" {
			d.need(betaThinkingNotes)
		}
	}
	d.body["max_tokens"] = limit
	d.thinks = thinking["type"] == "adaptive" || thinking["type"] == "enabled" || thinking == nil && f.traits.has(thinksUnasked)

	if effort != llm.EffortDefault && effort != llm.EffortNone && len(f.efforts) > 0 {
		e := f.effort(effort)
		if !d.thinks && f.traits.has(calmWithout) && !slices.Contains(upToHigh, e) {
			e = llm.EffortHigh
		}
		d.output["effort"] = e
	}
}

// addTools adds the tools and says which of them the model may or must call.
func (d *draft) addTools() error {
	if err := d.addNativeTools(); err != nil {
		return err
	}
	native := d.tools // go after the others
	d.tools = nil
	choice := d.p.ToolChoice
	required := choice.Mode == llm.ChooseRequired
	forced := required || choice.Mode == llm.ChooseDefault && d.p.NeedsTool
	if thinking, _ := d.body["thinking"].(map[string]any); forced && (!d.m.profile.RequiredToolChoice || thinking["type"] == "enabled") {
		if required {
			return llm.Unsupportedf("forcing a tool call with %s and these settings", d.m.Info().ID())
		}
		forced = false
	}
	if d.thinks && !required { // a model that is forced to call a tool does not think first
		forced = false
	}
	tools := d.p.Tools
	single := forced && len(choice.Names) == 1
	if len(choice.Names) > 0 && !single {
		// Several names cannot be expressed, so offer only those tools.
		tools = slices.DeleteFunc(slices.Clone(tools), func(t llm.ToolSpec) bool { return !slices.Contains(choice.Names, t.Name) })
	}
	for _, t := range tools {
		if t.Name == memoryName && d.memory != nil {
			d.tools = append(d.tools, d.memory)
		} else {
			d.tools = append(d.tools, d.tool(t))
		}
	}
	own := len(d.tools)
	d.tools = append(d.tools, native...)
	if required && len(d.tools) == 0 {
		return llm.Unsupportedf("forcing a tool call without tools")
	}

	c := map[string]any{"type": "auto"}
	switch {
	case len(d.tools) == 0:
		return nil
	case choice.Mode == llm.ChooseNone:
		c["type"] = "none"
	case single:
		c["type"], c["name"] = "tool", choice.Names[0]
	case forced:
		c["type"] = "any"
	case own == 0: // Anthropic's tools are used as the model likes
		return nil
	}
	if s := d.p.Settings.ParallelTools; s != nil && !*s && c["type"] != "none" {
		c["disable_parallel_tool_use"] = true
	}
	d.body["tool_choice"] = c
	return nil
}

func (d *draft) tool(t llm.ToolSpec) block {
	schema := t.Parameters
	if schema == nil {
		schema = jsonschema.Object()
	}
	b := block{"name": t.Name, "input_schema": schema}
	if t.Strict != nil && *t.Strict && d.m.profile.StrictTools {
		if strict, err := enforceable(schema); err == nil && d.enforce(strict, 1) {
			b["input_schema"], b["strict"] = strict, true
		}
	}
	description := t.Description
	if t.Returns != nil {
		description = strings.TrimSpace(description + "\n\nReturns JSON with this schema: " + string(jsonx.MustMarshal(t.Returns)))
	}
	if description != "" {
		b["description"] = description
	}
	if t.Deferred && d.searches {
		b["defer_loading"] = true
	}
	if d.options.EagerToolInput {
		b["eager_input_streaming"] = true
	}
	return b
}

// enforce reports whether the limits on schemas have room for one more, and
// counts it if so.
func (d *draft) enforce(s *jsonschema.Schema, tools int) bool {
	c := d.enforced.add(s)
	c.tools += tools
	if !c.fits(d.m.family.traits) {
		return false
	}
	d.enforced = c
	return true
}

// constrainOutput makes the model answer with JSON that matches a schema.
func (d *draft) constrainOutput() error {
	o := d.p.Output
	if o == nil || o.Mode == llm.OutputPrompted {
		return nil
	}
	if !d.m.profile.JSONSchema {
		return llm.Unsupportedf("output constrained by a schema with %s", d.m.Info().ID())
	}
	if d.cites {
		return llm.Unsupportedf("citations together with output constrained by a schema")
	}
	schema, err := enforceable(o.Schema)
	if err == nil && !d.enforce(schema, 0) {
		err = llm.Unsupportedf("enforcing a schema with that many optional properties and alternatives")
	}
	if strict := o.Strict != nil && *o.Strict; strict && err != nil {
		return err
	} else if err != nil || o.Strict != nil && !strict {
		// There is no weaker form of the constraint, but the model can be told.
		text := "Answer with JSON that matches this schema, and nothing else:\n" + string(jsonx.MustMarshal(o.Schema))
		d.system = slices.Insert(d.system, d.boundary, textBlock(text))
		d.boundary++
		return nil
	}
	if o.Description != "" && schema.Description == "" {
		schema.Description = o.Description
	}
	d.output["format"] = map[string]any{"type": "json_schema", "schema": schema}
	return nil
}

func (d *draft) addSettings() {
	s, o, f, b := d.p.Settings, d.options, d.m.family, d.body
	if len(s.Stop) > 0 {
		b["stop_sequences"] = s.Stop
	}
	if !d.m.noSampling {
		// A model that thinks insists on a temperature of 1 and a high top_p.
		if s.Temperature != nil && (!d.thinks || *s.Temperature == 1) {
			b["temperature"] = *s.Temperature
		}
		if s.TopP != nil && (!d.thinks || *s.TopP >= 0.95) && (b["temperature"] == nil || !f.traits.has(oneSampling)) {
			b["top_p"] = *s.TopP
		}
		if s.TopK > 0 && !d.thinks {
			b["top_k"] = s.TopK
		}
	}
	switch s.ServiceTier {
	case "auto":
		b["service_tier"] = "auto"
	case "default", "standard", "standard_only":
		b["service_tier"] = "standard_only"
	}
	if o.UserID != "" {
		b["metadata"] = map[string]any{"user_id": o.UserID}
	}
	if !d.m.platform.cloud {
		if o.InferenceGeo != "" {
			b["inference_geo"] = o.InferenceGeo
		}
		if o.Speed == "fast" && f.traits.has(fast) {
			b["speed"] = o.Speed
			d.need(betaFast)
		}
		if len(o.Fallbacks) > 0 {
			d.need(betaFallback)
			b["fallbacks"] = fallbacks(o.Fallbacks)
		}
	}
	d.manageContext()
}

func fallbacks(names []string) any {
	if len(names) == 1 && names[0] == "default" {
		return "default"
	}
	var list []any
	for _, n := range names {
		list = append(list, map[string]any{"model": n})
	}
	return list
}

// manageContext lets the API shorten the conversation when it gets long.
func (d *draft) manageContext() {
	o := d.options
	edits := slices.Clone(o.ContextEdits)
	summarised, onDemand := false, false // the conversation starts with a summary
	if len(d.messages) > 0 {
		if first := d.messages[0].Content[0]; first["type"] == "compaction" {
			onDemand = first["signature"] != nil
			summarised = !onDemand
		}
	}
	// A summary that was made on demand rules out automatic ones, and one that
	// was made automatically is accepted only if there may be more.
	if d.m.family.traits.has(compacts) && !onDemand && (o.CompactAt > 0 || summarised) {
		edit := map[string]any{"type": "compact_20260112"}
		if o.CompactAt > 0 {
			edit["trigger"] = map[string]any{"type": "input_tokens", "value": o.CompactAt}
		}
		if o.CompactInstructions != "" {
			edit["instructions"] = o.CompactInstructions
		}
		edits = append(edits, edit)
	}
	if onDemand {
		d.need(betaCompactNow)
	}
	for _, e := range edits {
		if kind, _ := e["type"].(string); strings.HasPrefix(kind, "compact_") {
			d.need(betaCompact)
		} else {
			d.need(betaContext)
		}
	}
	if len(edits) > 0 {
		d.body["context_management"] = map[string]any{"edits": edits}
	}
}

// maxBreakpoints is how many cache breakpoints a request can have.
const maxBreakpoints = 4

// cache places the breakpoints for prompt caching: where the application asked
// for them, and with a caching policy also after what is the same in all
// conversations (tools and static instructions) and at the end.
func (d *draft) cache() {
	policy := d.p.Settings.Cache
	points := d.cachePoints() // removes them from the messages, too
	if policy == llm.CacheOff {
		return
	}
	free := maxBreakpoints
	if policy != llm.CacheDefault {
		if last := len(points) - 1; last < 0 || !points[last].atEnd {
			d.body["cache_control"] = cacheControl(policy)
			free--
		}
		if i := lastEager(d.tools); d.boundary > 0 {
			d.system[d.boundary-1]["cache_control"] = cacheControl(policy)
			free--
		} else if i >= 0 {
			d.tools[i]["cache_control"] = cacheControl(policy)
			free--
		}
	}
	if len(points) > free { // the newest ones matter most
		points = points[len(points)-free:]
	}
	for _, p := range points {
		ttl := cmp.Or(policy, llm.CacheShort)
		if p.ttl > 0 {
			ttl = llm.CacheShort
			if p.ttl > 5*time.Minute {
				ttl = llm.CacheLong
			}
		}
		p.block["cache_control"] = cacheControl(ttl)
	}

	// What is kept for longer must come first.
	var order []map[string]any
	add := func(b block) {
		if c, ok := b["cache_control"].(map[string]any); ok {
			order = append(order, c)
		}
	}
	for _, b := range slices.Concat(d.tools, d.system) {
		add(b)
	}
	for _, m := range d.messages {
		for _, b := range m.Content {
			add(b)
		}
	}
	add(d.body)
	long := false
	for _, c := range slices.Backward(order) {
		if long = long || c["ttl"] == string(llm.CacheLong); long {
			c["ttl"] = string(llm.CacheLong)
		}
	}
}

func cacheControl(ttl llm.Cache) map[string]any {
	return map[string]any{"type": "ephemeral", "ttl": string(ttl)}
}

// lastEager returns the index of the last tool that is not deferred, or -1.
func lastEager(tools []block) int {
	for i, t := range slices.Backward(tools) {
		if t["defer_loading"] != true {
			return i
		}
	}
	return -1
}
