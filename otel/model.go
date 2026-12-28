package otel

import (
	"cmp"
	"context"
	"errors"
	"iter"
	"slices"
	"sync/atomic"
	"time"

	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/attribute"
	"go.opentelemetry.io/otel/metric"
	semconv "go.opentelemetry.io/otel/semconv/v1.45.0"
	"go.opentelemetry.io/otel/trace"

	"github.com/ventrion/dachs/embedding"
	"github.com/ventrion/dachs/imagegen"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/pricing"
	"github.com/ventrion/dachs/transcribe"
)

// Model returns a model that records its requests, for programs that use it
// without an agent. In a run that is recorded by [Trace] a request is not
// recorded twice. If the model is wrapped by llm.WithRetry, each attempt is a
// request; if it wraps such a model, all of them are one.
func Model(m llm.Model, c Config) llm.Model { return &model{m, newTelemetry(c)} }

// Embeddings returns a model that records its requests.
func Embeddings(m embedding.Model, c Config) embedding.Model {
	e := &embeddings{m, newTelemetry(c)}
	if counter, ok := m.(embedding.TokenCounter); ok {
		return struct {
			*embeddings
			embedding.TokenCounter
		}{e, counter}
	}
	return e
}

// Images returns a model that records its requests.
func Images(m imagegen.Model, c Config) imagegen.Model { return &images{m, newTelemetry(c)} }

// Transcription returns a model that records its requests.
func Transcription(m transcribe.Model, c Config) transcribe.Model {
	return &transcription{m, newTelemetry(c)}
}

// telemetry is a Config with its instruments.
type telemetry struct {
	Config
	requests, firstChunk, costs, embeds, tools, runs                metric.Float64Histogram
	input, output, embedInput, runRequests, runCalls                metric.Int64Histogram
	totalInput, totalOutput, totalRead, totalWritten, totalThinking metric.Int64Counter
}

func newTelemetry(c Config) *telemetry {
	meters := c.Meters
	if meters == nil {
		meters = otel.GetMeterProvider()
	}
	meter := meters.Meter(scope, metric.WithSchemaURL(semconv.SchemaURL))
	seconds := []float64{0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60}
	long := []float64{0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120, 300, 600, 1800, 3600, 7200, 21600, 43200, 86400}
	tokens := []float64{1, 4, 16, 64, 256, 1024, 4096, 16384, 65536, 262144, 1048576, 4194304, 16777216, 67108864}
	times := []float64{1, 2, 4, 8, 16, 32, 64, 128}
	floats := func(name, unit, description string, buckets ...float64) metric.Float64Histogram {
		h, err := meter.Float64Histogram(name, metric.WithUnit(unit), metric.WithDescription(description), metric.WithExplicitBucketBoundaries(buckets...))
		if err != nil {
			otel.Handle(err)
		}
		return h
	}
	ints := func(name, unit, description string, buckets ...float64) metric.Int64Histogram {
		h, err := meter.Int64Histogram(name, metric.WithUnit(unit), metric.WithDescription(description), metric.WithExplicitBucketBoundaries(buckets...))
		if err != nil {
			otel.Handle(err)
		}
		return h
	}
	counter := func(name, description string) metric.Int64Counter {
		n, err := meter.Int64Counter(name, metric.WithUnit("{token}"), metric.WithDescription(description))
		if err != nil {
			otel.Handle(err)
		}
		return n
	}
	return &telemetry{
		Config:      c,
		requests:    floats("gen_ai.client.inference.duration", "s", "Duration of requests to models", seconds...),
		firstChunk:  floats("gen_ai.client.inference.time_to_first_chunk", "s", "Time until the first part of a streamed response arrived", seconds...),
		costs:       floats("operation.cost", "{USD}", "Cost of requests in US dollars", 0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1, 5, 10),
		embeds:      floats("gen_ai.client.embeddings.duration", "s", "Duration of requests for embeddings", seconds...),
		tools:       floats("gen_ai.execute_tool.duration", "s", "Duration of tool calls", seconds...),
		runs:        floats("gen_ai.invoke_agent.duration", "s", "Duration of runs of agents", long...),
		input:       ints("gen_ai.client.inference.operation.input_tokens", "{token}", "Input tokens of a request", tokens...),
		output:      ints("gen_ai.client.inference.operation.output_tokens", "{token}", "Output tokens of a request", tokens...),
		embedInput:  ints("gen_ai.client.embeddings.operation.input_tokens", "{token}", "Input tokens of a request for embeddings", tokens...),
		runRequests: ints("gen_ai.invoke_agent.inference_calls", "{inference_call}", "Requests to models in a run of an agent", times...),
		runCalls:    ints("gen_ai.invoke_agent.tool_calls", "{tool_call}", "Tool calls in a run of an agent", times...),

		totalInput:    counter("gen_ai.client.inference.usage.input_tokens", "Input tokens used"),
		totalOutput:   counter("gen_ai.client.inference.usage.output_tokens", "Output tokens used"),
		totalRead:     counter("gen_ai.client.inference.usage.cache_read.input_tokens", "Input tokens read from a cache of the provider"),
		totalWritten:  counter("gen_ai.client.inference.usage.cache_write.input_tokens", "Input tokens written to a cache of the provider"),
		totalThinking: counter("gen_ai.client.inference.usage.reasoning.output_tokens", "Output tokens used for reasoning"),
	}
}

// question is a request to a model that has been sent.
type question struct {
	*telemetry
	ctx     context.Context // with the span
	span    trace.Span
	op      string
	model   string
	run     *runTrace // nil if no agent asks
	start   time.Time
	labels  []attribute.KeyValue // for metrics
	content []attribute.KeyValue // what was asked
	cost    float64              // set when it was answered

	streams atomic.Bool
	first   atomic.Int64 // nanoseconds until the first chunk
}

type questionKey struct{}

// begin starts the span of a request. labels are for the metrics as well.
func (t *telemetry) begin(ctx context.Context, op, by, model string, labels, attrs []attribute.KeyValue) *question {
	q := &question{telemetry: t, op: op, model: model, start: time.Now()}
	q.labels = append(slices.Clip(labels), provider(by), attribute.String("gen_ai.request.model", model))
	q.ctx, q.span = t.Config.start(ctx, op, model, trace.SpanKindClient, append(attrs, q.labels...)...)
	q.labels = append(q.labels, operation(op))
	return q
}

// ask starts the span of a request to a language model.
func (t *telemetry) ask(ctx context.Context, m llm.Info, p *llm.Prompt) (context.Context, *question) {
	attrs := settings(p)
	var labels []attribute.KeyValue
	run, _ := ctx.Value(runKey{}).(*runTrace)
	if run != nil {
		attrs = append(attrs, run.conversation())
		labels = run.who
	}
	q := t.begin(ctx, "chat", m.Provider, m.Name, labels, attrs)
	q.run = run
	if t.records(q.span) {
		q.content = t.asked(p)
		q.span.SetAttributes(q.content...)
		q.span.SetAttributes(t.offered(p)...)
	}
	t.corrections(q.span, p)
	return context.WithValue(q.ctx, questionKey{}, q), q
}

func settings(p *llm.Prompt) []attribute.KeyValue {
	var attrs []attribute.KeyValue
	s := p.Settings
	switch {
	case p.WantsImage:
		attrs = append(attrs, attribute.String("gen_ai.output.type", "image"))
	case p.Output != nil:
		attrs = append(attrs, attribute.String("gen_ai.output.type", "json"))
	}
	for name, v := range map[string]*float64{
		"gen_ai.request.temperature": s.Temperature, "gen_ai.request.top_p": s.TopP,
		"gen_ai.request.presence_penalty": s.PresencePenalty, "gen_ai.request.frequency_penalty": s.FrequencyPenalty,
	} {
		if v != nil {
			attrs = append(attrs, attribute.Float64(name, *v))
		}
	}
	if s.MaxTokens != 0 {
		attrs = append(attrs, attribute.Int("gen_ai.request.max_tokens", s.MaxTokens))
	}
	if s.TopK != 0 {
		attrs = append(attrs, attribute.Int("gen_ai.request.top_k", s.TopK))
	}
	if s.Seed != nil {
		attrs = append(attrs, attribute.Int("gen_ai.request.seed", *s.Seed))
	}
	if len(s.Stop) > 0 {
		attrs = append(attrs, attribute.StringSlice("gen_ai.request.stop_sequences", s.Stop))
	}
	if s.Thinking != llm.EffortDefault {
		attrs = append(attrs, attribute.String("gen_ai.request.reasoning.level", string(s.Thinking)))
	}
	if s.ServiceTier != "" {
		attrs = append(attrs, attribute.String("gen_ai.request.service_tier", s.ServiceTier))
	}
	return attrs
}

// chunk notes that a part of the response has arrived.
func (q *question) chunk() { q.first.CompareAndSwap(0, int64(time.Since(q.start))) }

// answered records the outcome.
func (q *question) answered(resp *llm.Response, err error) {
	took := time.Since(q.start)
	var attrs []attribute.KeyValue
	first := time.Duration(q.first.Load()).Seconds()
	if q.streams.Load() {
		attrs = append(attrs, attribute.Bool("gen_ai.request.stream", true))
	}
	if first > 0 {
		attrs = append(attrs, attribute.Float64("gen_ai.response.time_to_first_chunk", first))
	}
	q.labels = append(q.labels, q.fail(q.span, err)...)
	switch {
	case resp != nil:
		if resp.Model != "" {
			q.labels = append(q.labels, attribute.String("gen_ai.response.model", resp.Model))
			attrs = append(attrs, attribute.String("gen_ai.response.model", resp.Model))
		}
		if resp.ID != "" {
			attrs = append(attrs, attribute.String("gen_ai.response.id", resp.ID))
		}
		if resp.FinishReason != "" {
			attrs = append(attrs, finishedBecause(string(resp.FinishReason)))
		}
		for _, p := range resp.Parts {
			if _, ok := p.(*llm.CompactionPart); ok {
				attrs = append(attrs, attribute.Bool("gen_ai.conversation.compacted", true))
			}
		}
		u := resp.Usage
		if u.Cost == 0 {
			prices := q.Prices
			if prices == nil {
				prices = pricing.Default()
			}
			if c, err := prices.Of(resp); err == nil {
				u.Cost = c.Total
			}
		}
		q.cost = u.Cost
		attrs = append(attrs, usageOf(u)...)
		if q.records(q.span) && len(resp.Parts) > 0 {
			attrs = append(attrs, q.json("gen_ai.output.messages", []message{q.response(resp)}))
		}
		q.count(u)
	case q.op != "chat":
	case errors.Is(err, context.Canceled) || err == nil: // nobody wanted to hear the rest
		attrs = append(attrs, finishedBecause("interrupted"))
	case first > 0:
		attrs = append(attrs, finishedBecause("error"))
	}
	q.span.SetAttributes(attrs...)
	if q.run != nil {
		q.run.add(q, q.model, resp)
	}

	set := metric.WithAttributeSet(attribute.NewSet(q.labels...))
	if q.op == "embeddings" {
		q.embeds.Record(q.ctx, took.Seconds(), set)
	} else {
		q.requests.Record(q.ctx, took.Seconds(), set)
	}
	if first > 0 {
		q.firstChunk.Record(q.ctx, first, set)
	}
}

// count adds usage to the metrics.
func (q *question) count(u llm.Usage) {
	set := metric.WithAttributeSet(attribute.NewSet(q.labels...))
	if u.Cost > 0 {
		q.costs.Record(q.ctx, u.Cost, set)
	}
	if q.op == "embeddings" {
		if u.InputTokens > 0 {
			q.embedInput.Record(q.ctx, int64(u.InputTokens), set)
		}
		return
	}
	if u.InputTokens > 0 || u.OutputTokens > 0 {
		q.input.Record(q.ctx, int64(u.InputTokens), set)
		q.output.Record(q.ctx, int64(u.OutputTokens), set)
	}
	add := func(c metric.Int64Counter, n int, modality string) {
		if n > 0 {
			c.Add(q.ctx, int64(n), set, metric.WithAttributes(attribute.String("gen_ai.token.modality", modality)))
		}
	}
	add(q.totalInput, u.InputAudioTokens, "audio")
	add(q.totalInput, u.InputTokens-u.InputAudioTokens, "unknown")
	add(q.totalOutput, u.OutputAudioTokens, "audio")
	add(q.totalOutput, u.OutputTokens-u.OutputAudioTokens, "unknown")
	add(q.totalRead, u.CacheReadTokens, "unknown")
	add(q.totalWritten, u.CacheWriteTokens, "unknown")
	add(q.totalThinking, u.ThinkingTokens, "unknown")
}

func finishedBecause(reason string) attribute.KeyValue {
	return attribute.StringSlice("gen_ai.response.finish_reasons", []string{reason})
}

// usageOf returns the attributes for usage, without what is zero.
func usageOf(u llm.Usage) []attribute.KeyValue {
	var attrs []attribute.KeyValue
	if u.InputTokens > 0 || u.OutputTokens > 0 {
		attrs = append(attrs, attribute.Int("gen_ai.usage.input_tokens", u.InputTokens), attribute.Int("gen_ai.usage.output_tokens", u.OutputTokens))
	}
	for name, n := range map[string]int{
		"gen_ai.usage.cache_read.input_tokens": u.CacheReadTokens, "gen_ai.usage.cache_write.input_tokens": u.CacheWriteTokens,
		"gen_ai.usage.reasoning.output_tokens": u.ThinkingTokens,
		"gen_ai.usage.audio.input_tokens":      u.InputAudioTokens, "gen_ai.usage.audio.output_tokens": u.OutputAudioTokens,
	} {
		if n > 0 {
			attrs = append(attrs, attribute.Int(name, n))
		}
	}
	if u.Cost > 0 {
		attrs = append(attrs, attribute.Float64("operation.cost", u.Cost))
	}
	return attrs
}

// provider returns the provider by the name that the conventions have for it.
func provider(name string) attribute.KeyValue {
	switch name {
	case "openai-chat":
		name = "openai"
	case "azure":
		name = "azure.ai.openai"
	case "anthropic-foundry":
		name = "azure.ai.inference"
	case "bedrock", "bedrock-mantle":
		name = "aws.bedrock"
	case "google":
		name = "gcp.gemini"
	case "google-cloud", "anthropic-vertex":
		name = "gcp.vertex_ai"
	case "xai":
		name = "x_ai"
	case "moonshotai":
		name = "moonshot_ai"
	}
	return attribute.String("gen_ai.provider.name", cmp.Or(name, "unknown"))
}

type model struct {
	llm.Model
	t *telemetry
}

// Unwrap makes llm.As work.
func (m *model) Unwrap() llm.Model { return m.Model }

func (m *model) Generate(ctx context.Context, p *llm.Prompt) (*llm.Response, error) {
	if ctx.Value(questionKey{}) != nil {
		return m.Model.Generate(ctx, p)
	}
	ctx, q := m.t.ask(ctx, m.Info(), p)
	defer q.span.End()
	resp, err := m.Model.Generate(ctx, p)
	q.answered(resp, err)
	return resp, err
}

func (m *model) Stream(ctx context.Context, p *llm.Prompt) iter.Seq2[llm.StreamEvent, error] {
	return func(yield func(llm.StreamEvent, error) bool) {
		var resp *llm.Response
		var failure error
		q, asked := ctx.Value(questionKey{}).(*question)
		if !asked {
			ctx, q = m.t.ask(ctx, m.Info(), p)
			defer q.span.End()
			defer func() { q.answered(resp, failure) }()
		}
		q.streams.Store(true)
		for ev, err := range m.Model.Stream(ctx, p) {
			if failure = err; err == nil {
				q.chunk()
			}
			if f, ok := ev.(*llm.Finished); ok {
				resp = f.Response
			}
			if !yield(ev, err) {
				return
			}
		}
	}
}

type embeddings struct {
	embedding.Model
	t *telemetry
}

func (m *embeddings) Embed(ctx context.Context, r *embedding.Request) (*embedding.Result, error) {
	info := m.Info()
	q := m.t.begin(ctx, "embeddings", info.Provider, info.Name, nil, nil)
	defer q.span.End()
	if m.t.records(q.span) {
		q.span.SetAttributes(m.t.given(r.Texts, nil))
	}
	res, err := m.Model.Embed(q.ctx, r)
	if err != nil || res == nil {
		q.answered(nil, err)
		return res, err
	}
	if len(res.Vectors) > 0 {
		q.span.SetAttributes(attribute.Int("gen_ai.embeddings.dimension.count", len(res.Vectors[0])))
	}
	q.answered(&llm.Response{Provider: res.Provider, Model: res.Model, ID: res.ID, Usage: res.Usage}, nil)
	return res, nil
}

type images struct {
	imagegen.Model
	t *telemetry
}

func (m *images) Images(ctx context.Context, r *imagegen.Request) (*imagegen.Result, error) {
	info := m.Info()
	q := m.t.begin(ctx, "image_generation", info.Provider, info.Name, nil, []attribute.KeyValue{attribute.String("gen_ai.output.type", "image")})
	defer q.span.End()
	if m.t.records(q.span) {
		q.span.SetAttributes(m.t.given([]string{r.Prompt}, r.Input))
	}
	res, err := m.Model.Images(q.ctx, r)
	if err != nil || res == nil {
		q.answered(nil, err)
		return res, err
	}
	resp := &llm.Response{Provider: res.Provider, Model: res.Model, ID: res.ID, Usage: res.Usage}
	for _, i := range res.Images {
		resp.Parts = append(resp.Parts, &llm.FilePart{File: i.File})
	}
	q.answered(resp, nil)
	return res, nil
}

type transcription struct {
	transcribe.Model
	t *telemetry
}

func (m *transcription) Transcribe(ctx context.Context, r *transcribe.Request) (*transcribe.Result, error) {
	info := m.Info()
	q := m.t.begin(ctx, "transcription", info.Provider, info.Name, nil, []attribute.KeyValue{attribute.String("gen_ai.output.type", "text")})
	defer q.span.End()
	if m.t.records(q.span) {
		var texts []string
		if r.Prompt != "" {
			texts = append(texts, r.Prompt)
		}
		q.span.SetAttributes(m.t.given(texts, []*llm.File{r.Audio}))
	}
	res, err := m.Model.Transcribe(q.ctx, r)
	if err != nil || res == nil {
		q.answered(nil, err)
		return res, err
	}
	q.answered(&llm.Response{Provider: res.Provider, Model: res.Model, ID: res.ID, Usage: res.Usage, Parts: []llm.ResponsePart{&llm.TextPart{Text: res.Text}}}, nil)
	return res, nil
}
