package decision

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"iter"
	"math"
	"slices"
	"strconv"
	"strings"
	"uuid"

	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/internal/safehttp"
	"github.com/ventrion/dachs/llm"
)

// Model makes a decision model usable by agents. It implements [llm.Model],
// and [Decider] is all it needs:
//
//	model := &decision.Model{Decider: d}
//
// Settings that tune how text is written have no effect.
type Model struct {
	Decider Decider
	Limits  Limits
	// Options are used where the settings of a request have none.
	Options Options

	fetch safehttp.Fetcher
}

// Options say how likely an answer must be. All numbers are probabilities from
// 0 to 1. Put them in llm.Settings.Extra, or into a [Model].
type Options struct {
	// Yes is how likely a yes must be for a boolean to be true. Zero means
	// 0.5. Set it higher if a wrong yes is worse than a wrong no.
	Yes float64
	// Route is how likely the choice of a tool or an output must be. The model
	// leaves the step to another one with a [HandOff] if it is less likely.
	// Zero means that the likeliest is always taken.
	//
	// This is no protection for tools that do harm when called by mistake.
	// Require an approval for those.
	Route float64
	// Answer is likewise how likely the answer for each field must be. It does
	// not apply to numbers that are themselves a probability.
	Answer float64
}

// ProviderOptions implements llm.ProviderOptions.
func (*Options) ProviderOptions() {}

// HandOff is the error of a step that a decision model leaves to another
// model: it has chosen a tool or output that it cannot fill in, it is less sure
// than [Options] demand, or the conversation is too much for it.
//
// It also matches [*llm.APIError], so that llm.Fallback goes on to the next
// model and llm.WithRetry does not try again.
type HandOff struct {
	Provider, Model string
	// Tool is the name of the tool or output the model has chosen, if it came
	// to that.
	Tool string
	// Field is set if it is the answer for this field that is not sure enough.
	Field string
	// Probability is that of the choice, or of the answer for Field, and
	// Threshold is what it should have been. Threshold is zero if there is
	// another reason, which is then in Err.
	Probability, Threshold float64
	Err                    error
	// Certainty has everything the model has answered so far.
	Certainty llm.Certainty
}

func (e *HandOff) Error() string {
	return fmt.Sprintf("%s:%s left the step to another model: %s", e.Provider, e.Model, e.reason())
}

func (e *HandOff) reason() string {
	switch {
	case e.Err != nil && e.Tool != "":
		return fmt.Sprintf("it chose %s, but cannot fill it in: %v", e.Tool, e.Err)
	case e.Err != nil:
		return e.Err.Error()
	case e.Field != "":
		return fmt.Sprintf("the answer for %s of %s has a probability of %.2f, less than %.2f", e.Field, e.Tool, e.Probability, e.Threshold)
	}
	return fmt.Sprintf("it chose %s with a probability of %.2f, less than %.2f", e.Tool, e.Probability, e.Threshold)
}

// Unwrap returns an [*llm.APIError] and Err.
func (e *HandOff) Unwrap() []error {
	refusal := &llm.APIError{Provider: e.Provider, Model: e.Model, Message: e.reason()}
	if e.Err == nil {
		return []error{refusal}
	}
	return []error{refusal, e.Err}
}

// Info implements [llm.Model].
func (m *Model) Info() llm.Info {
	info := m.Decider.Info()
	p := &info.Profile
	p.Tools, p.RequiredToolChoice, p.SystemInHistory, p.DefaultOutput = true, true, true, llm.OutputTool
	return info
}

func (m *Model) handOff(err error) *HandOff {
	info := m.Decider.Info()
	return &HandOff{Provider: info.Provider, Model: info.Name, Err: err}
}

// Decide asks questions directly. It checks the request against the limits of
// the model, downloads images that are given by their URL, and makes sure that
// every question has got an answer that fits.
func (m *Model) Decide(ctx context.Context, r *Request) (*Result, error) {
	c := *r
	info := m.Decider.Info()
	if len(r.Questions) == 0 {
		return nil, errors.New("decision: there are no questions")
	}
	if n := m.Limits.Questions; n > 0 && len(r.Questions) > n {
		return nil, llm.Unsupportedf("%d questions in one request; %s takes at most %d", len(r.Questions), info.ID(), n)
	}
	if _, ok := r.Settings.Body["questions"]; ok {
		return nil, errors.New("decision: Settings.Body cannot replace the questions")
	}
	c.Questions = make([]Named, len(r.Questions))
	names := map[string]bool{}
	for i, q := range r.Questions {
		if q.Name == "" || names[q.Name] {
			return nil, fmt.Errorf("decision: the question %q needs a name of its own", q.Name)
		}
		names[q.Name] = true
		checked, err := complete(q.Question, m.Limits)
		if err != nil {
			return nil, fmt.Errorf("decision: question %q: %w", q.Name, err)
		}
		c.Questions[i] = Named{q.Name, checked}
	}
	if err := m.load(ctx, &c); err != nil {
		return nil, err
	}
	res, err := m.Decider.Decide(ctx, &c)
	if err != nil {
		return nil, err
	}
	var refused []string
	answers := map[string]Answer{}
	for _, q := range c.Questions {
		a, ok := res.Answers[q.Name]
		if a.Refused {
			refused = append(refused, strconv.Quote(q.Name))
			continue
		}
		if !ok {
			return nil, invalid(info, q.Name, errors.New("it is missing"))
		}
		if err := check(q.Question, a); err != nil {
			return nil, invalid(info, q.Name, err)
		}
		if _, ok := q.Question.(YesNo); !ok {
			a.Yes = 0 // it can be NaN
		}
		answers[q.Name] = a
	}
	if len(res.Answers) != len(c.Questions) {
		return nil, invalid(info, "", errors.New("there are more answers than questions"))
	}
	if len(refused) > 0 {
		return nil, &llm.APIError{
			Provider: info.Provider, Model: info.Name, Kind: llm.ErrContentFiltered,
			Message: "it declined to answer " + strings.Join(refused, ", "),
		}
	}
	out := *res
	out.Answers = answers
	out.Usage.Requests = max(out.Usage.Requests, 1)
	return &out, nil
}

// load makes sure that the model takes the images, and that they have data.
func (m *Model) load(ctx context.Context, r *Request) error {
	info := m.Decider.Info()
	if n := m.Limits.Images; n > 0 && len(r.Images) > n {
		return m.handOff(fmt.Errorf("there are %d images, but it takes at most %d", len(r.Images), n))
	}
	images, loaded := slices.Clone(r.Images), map[*llm.File]*llm.File{}
	for i, f := range images {
		if len(info.Profile.InputTypes) == 0 {
			return llm.Unsupportedf("images with %s", info.ID())
		}
		if len(f.Data) == 0 {
			if f.URL == "" {
				return llm.Unsupportedf("files uploaded to a provider with %s; use the data or a URL", info.ID())
			}
			if loaded[f] == nil {
				got, err := m.fetch.Get(ctx, f.URL)
				if err != nil {
					return err
				}
				c := *f
				if c.Data = got.Data; strings.HasPrefix(got.MediaType, "image/") {
					c.MediaType = got.MediaType
				}
				loaded[f] = &c
			}
			images[i] = loaded[f]
		}
		mediaType := images[i].MediaType
		if !slices.ContainsFunc(info.Profile.InputTypes, func(prefix string) bool { return strings.HasPrefix(mediaType, prefix) }) {
			return llm.Unsupportedf("files of type %q with %s", mediaType, info.ID())
		}
	}
	if len(loaded) > 0 {
		r.Images, r.Messages = images, replaceFiles(r.Messages, loaded)
	}
	return nil
}

// options returns the thresholds for a request.
func (m *Model) options(s llm.Settings) (Options, error) {
	o := m.Options
	if r := llm.OptionsOf[*Options](s); r != nil {
		o = Options{Yes: cmp.Or(r.Yes, o.Yes), Route: cmp.Or(r.Route, o.Route), Answer: cmp.Or(r.Answer, o.Answer)}
	}
	o.Yes = cmp.Or(o.Yes, 0.5)
	for _, p := range []float64{o.Yes, o.Route, o.Answer} {
		if !isProbability(p) {
			return o, fmt.Errorf("decision: the option %v is not a probability between 0 and 1", p)
		}
	}
	return o, nil
}

// Stream implements [llm.Model]. The answers arrive all at once.
func (m *Model) Stream(ctx context.Context, p *llm.Prompt) iter.Seq2[llm.StreamEvent, error] {
	return func(yield func(llm.StreamEvent, error) bool) {
		r, err := m.Generate(ctx, p)
		if err != nil {
			yield(nil, err)
			return
		}
		llm.Replay(r)(yield)
	}
}

// Generate implements [llm.Model]. The response is always the call of one
// tool, which may be that for the output.
func (m *Model) Generate(ctx context.Context, p *llm.Prompt) (*llm.Response, error) {
	id := m.Decider.Info().ID()
	o, err := m.options(p.Settings)
	if err != nil {
		return nil, err
	}
	switch {
	case p.WantsImage:
		return nil, llm.Unsupportedf("images as output of %s", id)
	case len(p.NativeTools) > 0:
		return nil, llm.Unsupportedf("native tools with %s", id)
	case p.Output != nil:
		return nil, llm.Unsupportedf("the output mode %s with %s; use tool", p.Output.Mode, id)
	case p.ToolChoice.Mode == llm.ChooseNone || !p.NeedsTool && p.ToolChoice.Mode != llm.ChooseRequired:
		return nil, llm.Unsupportedf("text as output of %s, which only makes decisions; give the agent an output of another type", id)
	}
	c, err := converse(p.Messages)
	if err != nil {
		return nil, err
	}

	// A model that has called a tool would do it again, because the text still
	// asks for it.
	offered, left := 0, []llm.ToolSpec(nil)
	for _, t := range p.Tools {
		if len(p.ToolChoice.Names) > 0 && !slices.Contains(p.ToolChoice.Names, t.Name) {
			continue
		}
		if offered++; t.Output || !c.called[t.Name] {
			left = append(left, t)
		}
	}
	if len(left) == 0 {
		return nil, m.handOff(errors.New("there is no tool left that has not been called"))
	}
	routes := m.routes(left, p.SystemText())
	req := &Request{State: c.state(), Images: c.images, Messages: p.Messages, Settings: p.Settings}
	run := &run{Model: m, ctx: ctx, options: o, req: req}

	if len(routes) == 1 {
		r := routes[0]
		switch {
		case r.err != nil && offered == 1:
			return nil, llm.Unsupportedf("%s with %s: %v", r.tool.Name, id, r.err)
		case offered == 1 && r.tool.Output && !r.asks():
			return nil, llm.Unsupportedf("the output %s with %s: it has no fields that could be asked for", r.tool.Name, id)
		case r.err != nil:
			h := m.handOff(r.err)
			h.Tool, h.Probability = r.tool.Name, 1
			return nil, h
		}
		return run.fill(r)
	}
	return run.choose(routes, p.SystemText())
}

// run is what it takes to answer one prompt.
type run struct {
	*Model
	ctx     context.Context
	options Options
	req     *Request

	result    Result // of the last request, with the usage of all
	certainty llm.Certainty
}

// ask sends questions and returns the answers in the same order.
func (r *run) ask(questions []Named) ([]Answer, error) {
	if err := r.load(r.ctx, r.req); err != nil { // here, so that images are not downloaded twice
		return nil, err
	}
	r.req.Questions = questions
	res, err := r.Decide(r.ctx, r.req)
	if err != nil {
		return nil, err
	}
	used := r.result.Usage
	r.result = *res
	r.result.Usage = used.Add(res.Usage)
	answers := make([]Answer, len(questions))
	for i, q := range questions {
		answers[i] = res.Answers[q.Name]
	}
	return answers, nil
}

// fill asks for the fields of a route and returns the call.
func (r *run) fill(t *route) (*llm.Response, error) {
	var answers []Answer
	if len(t.form.questions) > 0 {
		var err error
		if answers, err = r.ask(t.form.questions); err != nil {
			return nil, err
		}
	}
	return r.call(t, answers)
}

// call returns a call of a route with the answers to its questions.
func (r *run) call(t *route, answers []Answer) (*llm.Response, error) {
	info := r.Info()
	args, fields, doubt := t.form.fill(answers, r.options)
	r.certainty.Fields = fields
	if doubt != nil {
		doubt.Provider, doubt.Model, doubt.Tool, doubt.Certainty = info.Provider, info.Name, t.tool.Name, r.certainty
		return nil, doubt
	}
	data, err := jsonx.Marshal(args)
	if err != nil {
		return nil, fmt.Errorf("decision: arguments of %s: %w", t.tool.Name, err)
	}
	return &llm.Response{
		Parts: []llm.ResponsePart{&llm.ToolCallPart{Tool: t.tool.Name, CallID: "call_" + uuid.NewV7().String(), Args: string(data)}},
		Usage: r.result.Usage, FinishReason: llm.FinishToolCalls,
		Provider: info.Provider, Model: cmp.Or(r.result.Model, info.Name), ID: r.result.ID,
		Certainty: &r.certainty,
	}, nil
}

// choose has the model pick one of several routes, and fills it.
func (r *run) choose(routes []*route, instructions string) (*llm.Response, error) {
	info := r.Info()
	question, err := r.question(routes, instructions)
	if err != nil {
		return nil, llm.Unsupportedf("%v", err)
	}
	asked := r.ahead(routes)
	var questions []Named
	first := map[*route]int{} // the index of its first question
	names := map[string]bool{}
	for _, t := range asked {
		first[t] = len(questions)
		for _, q := range t.form.questions {
			name := t.label + "." + q.Name
			for names[name] {
				name += "_"
			}
			names[name] = true
			questions = append(questions, Named{name, q.Question})
		}
	}
	answers, err := r.ask(append(questions, Named{"route", question}))
	if err != nil {
		return nil, err
	}

	choice := answers[len(answers)-1]
	var picked *route
	r.certainty.Tools = map[string]float64{}
	for _, t := range routes {
		r.certainty.Tools[t.tool.Name] = choice.Probabilities[t.label]
		if t.label == choice.Choice {
			picked = t
		}
	}
	probability := choice.Probabilities[choice.Choice]
	if probability < r.options.Route || picked.err != nil {
		h := &HandOff{Provider: info.Provider, Model: info.Name, Tool: picked.tool.Name, Probability: probability, Certainty: r.certainty}
		if probability < r.options.Route {
			h.Threshold = r.options.Route
		} else {
			h.Err = picked.err
		}
		return nil, h
	}
	if i, ok := first[picked]; ok {
		return r.call(picked, answers[i:i+len(picked.form.questions)])
	}
	response, err := r.fill(picked)
	if err != nil {
		return nil, fmt.Errorf("filling in %s: %w", picked.tool.Name, err)
	}
	return response, nil
}

// question returns the one that asks for the route.
func (r *run) question(routes []*route, instructions string) (Question, error) {
	if !slices.ContainsFunc(routes, func(t *route) bool { return t.err == nil }) {
		return nil, fmt.Errorf("nothing that %s could fill in: %w", r.Info().ID(), routes[0].err)
	}
	if n := r.Limits.Options; n > 0 && len(routes) > n {
		return nil, fmt.Errorf("a choice between %d tools and outputs; %s takes at most %d", len(routes), r.Info().ID(), n)
	}
	outputs := 0
	for _, t := range routes {
		if t.tool.Output && t.asks() {
			outputs++
		}
	}
	q := Choice{Text: "Which of these does this call for?"}
	if instructions != "" {
		q.Context = []Note{{"background", instructions}}
	}
	for _, t := range routes {
		purpose := t.purpose()
		if purpose == "" && t.tool.Output && t.asks() {
			// The instructions can say what a single output is for, but not
			// tell two of them apart.
			if outputs > 1 || instructions == "" {
				return nil, fmt.Errorf("the output %s without a description, because %s chooses by it", t.tool.Name, r.Info().ID())
			}
			purpose = instructions
		}
		q.Options = append(q.Options, Option{t.label, purpose})
	}
	return q, nil
}

// These are estimates by the Pydantic AI project, made with jev-latest.
const (
	requestTokens         = 260    // that every request costs
	aheadTokens           = 16_000 // from which a request becomes slow
	stateCharsPerToken    = 6
	questionCharsPerToken = 4
)

// ahead returns the routes whose questions are asked together with that for
// the route, although only the answers for one of them are used. That costs the
// other questions, but saves a second request with the state. If it would cost
// more, only a single output is asked for, because that is the usual case.
func (r *run) ahead(routes []*route) []*route {
	var ask, outputs []*route
	total, smallest, count := 0.0, math.Inf(1), 1
	for _, t := range routes {
		size := 0.0
		if t.err == nil && t.asks() {
			ask = append(ask, t)
			count += len(t.form.questions)
			for _, q := range t.form.questions {
				size += float64(length(q)) / questionCharsPerToken
			}
		}
		if t.tool.Output && t.asks() {
			outputs = append(outputs, t)
		}
		total, smallest = total+size, min(smallest, size)
	}
	fits := func(count int) bool { return r.Limits.Questions == 0 || count <= r.Limits.Questions }
	state := 0.0
	if b, err := jsonx.Marshal(r.req.State); err == nil {
		state = float64(len(b)) / stateCharsPerToken
	}
	if total-smallest <= requestTokens+state && state+total <= aheadTokens && fits(count) {
		return ask
	}
	if len(outputs) == 1 && outputs[0].err == nil && fits(1+len(outputs[0].form.questions)) {
		return outputs
	}
	return nil
}

// length is about how many characters a question has in a request.
func length(q Named) int {
	const syntax = 40
	n := syntax + len(q.Name) + len(Text(q.Question))
	switch q := q.Question.(type) {
	case YesNo:
		n += len(q.Yes) + len(q.No)
	case Choice:
		for _, o := range q.Options {
			n += len(o.Name) + len(o.Description) + len(`"":"",`)
		}
	case Score:
		for _, level := range q.Levels {
			n += len(level) + len(`"",`)
		}
	}
	return n
}
