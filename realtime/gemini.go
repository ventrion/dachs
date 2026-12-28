package realtime

import (
	"cmp"
	"context"
	"encoding/base64"
	"errors"
	"fmt"
	"maps"
	"net/http"
	"os"
	"path"
	"slices"
	"strings"
	"time"

	"github.com/ventrion/dachs/internal/gcpauth"
	"github.com/ventrion/dachs/internal/httpx"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/internal/safehttp"
	"github.com/ventrion/dachs/jsonschema"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/native"
	"github.com/ventrion/dachs/provider/google"
)

// Gemini is a model by Google that is used through the Live API, with an API
// key or through Google Cloud. It takes images and can search the web by itself
// with the tool WebSearch of package native.
//
// Gemini cannot be told how much of its speech was heard. It works that out by
// itself when the person interrupts it by speaking, but after
// [Session.Interrupt] it believes that everything was heard. Most models only
// speak; [Options].TextOutput is for those that can write.
//
// Google ends connections after some time, and keeps the conversation for the
// next one. Settings that have no field here can be given in llm.Settings.Body,
// which is added to the setup message as Google defines it, for example
// "proactivity", for which BaseURL has to end in "/v1alpha".
type Gemini struct {
	// Model defaults to gemini-4-live.
	Model string
	// Voice is a name such as "Kore".
	Voice string
	// AsyncTools has the model go on with the conversation while tools run.
	// Otherwise it is silent until it has the results, unless it is a model that
	// thinks in the background, which never waits.
	AsyncTools bool
	// Client has the key or the credentials, and the address.
	Client google.Client
}

func (m Gemini) name() string { return cmp.Or(m.Model, "gemini-4-live") }

func (m Gemini) cloud() bool {
	c := m.Client
	return c.Cloud || c.Project != "" || c.Location != "" || len(c.Credentials) > 0 || c.Token != nil
}

// Info implements [Model].
func (m Gemini) Info() llm.Info {
	t := geminiTraitsOf(m.name())
	info := llm.Info{Provider: "google", Name: m.name(), Profile: llm.Profile{
		Tools: true, ParallelTool: true, Thinking: t.levels != nil || t.budgets,
		NativeTools: []string{native.KindWebSearch}, InputTypes: []string{"image/", "text/"},
	}}
	if m.cloud() {
		info.Provider = "google-cloud"
	}
	return info
}

// geminiTraits says what a model can do.
type geminiTraits struct {
	levels  []llm.Effort // of thinking, or
	budgets bool         // thinking is limited by tokens
	// background is set if a model thinks in the background, at any level but
	// the lowest or always. It does not wait for tools then.
	background, always bool

	async     bool // it can go on while tools run
	asyncs    bool // and does so unless it is told otherwise
	files     bool // results of tools can have files
	hears     bool // it understands recordings in messages
	calls     bool // the history can have tool calls
	listener  bool // the history can only have messages of the person
	writes    bool // it never speaks
	updatable bool // instructions and tools can be changed
}

func geminiTraitsOf(model string) geminiTraits {
	name := path.Base(model)
	four := []llm.Effort{llm.EffortMinimal, llm.EffortLow, llm.EffortMedium, llm.EffortHigh}
	switch has := func(prefix string) bool { return strings.HasPrefix(name, prefix) }; {
	case has("gemini-2") || strings.Contains(name, "native-audio"):
		return geminiTraits{budgets: true, async: true}
	case has("gemini-live-2"):
		return geminiTraits{}
	case has("gemini-3.1-"):
		return geminiTraits{levels: four, files: true, hears: true}
	case has("gemini-3.8-live-extended-thinking"):
		return geminiTraits{levels: four[1:], background: true, always: true, async: true, asyncs: true, files: true, calls: true}
	case has("gemini-3"):
		return geminiTraits{async: true, asyncs: true, files: true, hears: true, calls: true}
	case has("gemini-robotics-"):
		return geminiTraits{writes: true}
	case has("gemini-live-1"):
		return geminiTraits{levels: four, background: true, async: true, asyncs: true, files: true, listener: true, updatable: true}
	}
	return geminiTraits{levels: four, background: true, async: true, asyncs: true, files: true, calls: true, updatable: true}
}

const googleAPI = "https://generativelanguage.googleapis.com/v1beta"

// service returns a client for the service, and the project and location that
// belong into the names of resources.
func (m Gemini) service(ctx context.Context) (client *httpx.Client, place string, err error) {
	c := m.Client
	client = &httpx.Client{Provider: m.Info().Provider, HTTP: c.HTTP, Header: c.Header, Classify: geminiError}
	key := func(env ...string) func(context.Context, *http.Request, []byte) error {
		return func(_ context.Context, r *http.Request, _ []byte) error {
			key, err := httpx.Key(c.Key, env...)
			r.Header.Set("X-Goog-Api-Key", key)
			return err
		}
	}
	if !m.cloud() {
		client.BaseURL, client.Authorize = base(c.BaseURL, googleAPI), key("GOOGLE_API_KEY", "GEMINI_API_KEY")
		return client, "", nil
	}
	location := cmp.Or(c.Location, os.Getenv("GOOGLE_CLOUD_LOCATION"), "global")
	host := location + "-aiplatform.googleapis.com"
	switch location {
	case "global":
		host = "aiplatform.googleapis.com"
	case "us", "eu":
		host = "aiplatform." + location + ".rep.googleapis.com"
	}
	client.BaseURL = base(c.BaseURL, "https://"+host+"/v1beta1")
	project, credentials := c.Project, &gcpauth.Credentials{JSON: c.Credentials, HTTP: c.HTTP}
	switch {
	case c.Token != nil:
		project = cmp.Or(project, os.Getenv("GOOGLE_CLOUD_PROJECT"))
		client.Authorize = func(ctx context.Context, r *http.Request, _ []byte) error {
			token, err := c.Token(ctx)
			r.Header.Set("Authorization", "Bearer "+token)
			return err
		}
	case c.Key != "":
		client.Authorize = key()
		if project == "" {
			return client, "", nil // the key belongs to one
		}
	default:
		client.Authorize = credentials.Authorize
		if project == "" {
			if project, err = credentials.Project(ctx); err != nil {
				return nil, "", fmt.Errorf("google-cloud: %w", err)
			}
		}
	}
	if project == "" {
		return nil, "", errors.New("google-cloud: no project: set Client.Project or GOOGLE_CLOUD_PROJECT")
	}
	return client, "projects/" + project + "/locations/" + location + "/", nil
}

// geminiError refines the kind of an error with what Google says about it. When
// a connection is closed, there is nothing but the message.
func geminiError(e *llm.APIError) {
	message := strings.ToLower(e.Message)
	for part, kind := range map[string]error{
		"api key": llm.ErrAuth, "permission": llm.ErrAuth, "unauthenticated": llm.ErrAuth, "credential": llm.ErrAuth,
		"not found": llm.ErrNotFound, "quota": llm.ErrQuota, "billing": llm.ErrQuota,
	} {
		if strings.Contains(message, part) {
			e.Kind = kind
		}
	}
}

// Connect implements [Model].
func (m Gemini) Connect(ctx context.Context, c *Config) (Conn, error) {
	ctx, cancel := context.WithTimeout(ctx, setupTimeout)
	defer cancel()
	client, place, err := m.service(ctx)
	if err != nil {
		return nil, err
	}
	setup, err := m.setup(c, place)
	if err != nil {
		return nil, err
	}
	at, version := path.Split(client.BaseURL)
	target := at + "ws/google.ai.generativelanguage." + version + ".GenerativeService.BidiGenerateContent"
	if m.cloud() {
		target = at + "ws/google.cloud.aiplatform." + version + ".LlmBidiService/BidiGenerateContent"
	}

	if lost, ok := c.Lost.(*gemini); ok {
		if handle := lost.resumable(); handle != "" {
			setup["sessionResumption"] = object{"handle": handle}
			g, err := m.connect(ctx, c, client, target, setup, nil)
			if err == nil {
				if err := g.add(ctx, c.Unsent, false, true); err != nil && !replaced(err) {
					g.Close()
					return nil, err
				}
				return g, nil
			}
			if ctx.Err() != nil {
				return nil, err
			}
			setup["sessionResumption"] = object{} // Google has forgotten the conversation
		}
	}
	history, err := m.history(ctx, c.Prompt, setup, c.Restores)
	if err != nil {
		return nil, err
	}
	return m.connect(ctx, c, client, target, setup, history)
}

func (m Gemini) connect(ctx context.Context, c *Config, client *httpx.Client, target string, setup, history object) (*gemini, error) {
	s, err := dial(ctx, client, target, nil, c.Prompt.Settings.Headers, m.name())
	if err != nil {
		return nil, err
	}
	_, background := m.thinking(c.Prompt.Settings.Thinking)
	g := &gemini{socket: s, model: m, turns: c.Turns, last: time.Now(), calls: map[string]bool{}, async: m.AsyncTools || background, background: background,
		writes: c.TextOutput || geminiTraitsOf(m.name()).writes, silent: c.NoTranscript}
	err = g.tell(ctx, "setup", setup)
	for err == nil {
		var data []byte
		if data, err = g.receive(ctx); err != nil {
			if ctx.Err() != nil {
				err = &llm.APIError{Provider: client.Provider, Model: m.name(), Kind: llm.ErrTimeout, Message: "no answer while setting up the session"}
			}
			err = g.refused(err)
			break
		}
		var message struct {
			Complete *struct{} `json:"setupComplete"`
		}
		if jsonx.Unmarshal(data, &message); message.Complete != nil {
			break
		}
	}
	if err == nil && history != nil {
		err = g.tell(ctx, "clientContent", history)
	}
	if err != nil {
		s.Close()
		return nil, err
	}
	s.keepAlive(g.beat)
	return g, nil
}

// thinking returns the setting for how much the model thinks, and whether it
// does so in the background.
func (m Gemini) thinking(effort llm.Effort) (config object, background bool) {
	t := geminiTraitsOf(m.name())
	switch {
	case t.always && effort == "":
		effort = t.levels[0]
	case effort == "":
		return nil, false
	}
	if t.budgets {
		return object{"thinkingBudget": map[llm.Effort]int{llm.EffortNone: 0, llm.EffortMinimal: 512, llm.EffortLow: 2048, llm.EffortMedium: 8192,
			llm.EffortHigh: 24576, llm.EffortXHigh: 24576, llm.EffortMax: 24576}[effort]}, false
	}
	if t.levels == nil {
		return nil, false
	}
	level := t.levels[len(t.levels)-1] // the highest, unless there is a better match
	order := []llm.Effort{llm.EffortNone, llm.EffortMinimal, llm.EffortLow, llm.EffortMedium, llm.EffortHigh}
	for _, l := range slices.Backward(t.levels) {
		if i := slices.Index(order, effort); i >= 0 && slices.Index(order, l) >= i {
			level = l
		}
	}
	return object{"thinkingLevel": strings.ToUpper(string(level))}, t.background && level != llm.EffortMinimal
}

// setup returns the message that configures a conversation.
func (m Gemini) setup(c *Config, place string) (object, error) {
	p, t := c.Prompt, geminiTraitsOf(m.name())
	switch {
	case c.Turns.Semantic:
		return nil, llmUnsupported("Turns.Semantic with Gemini")
	case c.Turns.Idle != 0:
		return nil, llmUnsupported("Turns.Idle with Gemini")
	case c.Transcriber != "":
		return nil, llmUnsupported("another model for transcripts with Gemini")
	}
	name := m.name()
	switch publisher, rest, qualified := strings.Cut(name, "/"); {
	case !m.cloud() && !qualified:
		name = "models/" + name
	case m.cloud() && publisher != "projects":
		if !qualified || publisher == "models" {
			name = "publishers/google/models/" + cmp.Or(rest, name)
		}
		name = place + name
	}
	generation := object{"responseModalities": []string{"AUDIO"}}
	if c.TextOutput || t.writes {
		generation["responseModalities"] = []string{"TEXT"}
	}
	if m.Voice != "" {
		generation["speechConfig"] = object{"voiceConfig": object{"prebuiltVoiceConfig": object{"voiceName": m.Voice}}}
	}
	for k, v := range map[string]*float64{"temperature": p.Settings.Temperature, "topP": p.Settings.TopP} {
		if v != nil {
			generation[k] = *v
		}
	}
	for k, v := range map[string]int{"topK": p.Settings.TopK, "maxOutputTokens": p.Settings.MaxTokens} {
		if v > 0 {
			generation[k] = v
		}
	}
	thinking, background := m.thinking(p.Settings.Thinking)
	if thinking != nil {
		generation["thinkingConfig"] = thinking
	}
	tools, err := m.tools(p, background)
	if err != nil {
		return nil, err
	}
	s := object{"model": name, "generationConfig": generation, "outputAudioTranscription": object{},
		"sessionResumption": object{}, "contextWindowCompression": object{"slidingWindow": object{}}}
	if text := instructions(p); text != "" {
		s["systemInstruction"] = object{"role": "user", "parts": []object{{"text": text}}}
	}
	if len(tools) > 0 {
		s["tools"] = tools
	}
	if !c.NoTranscript {
		s["inputAudioTranscription"] = object{}
		if c.Language != "" {
			s["inputAudioTranscription"] = object{"languageCodes": []string{c.Language}}
		}
	}
	if input := geminiDetection(c.Turns); len(input) > 0 {
		s["realtimeInputConfig"] = input
	}
	if c.Reconnects < 0 {
		delete(s, "sessionResumption")
	}
	return merge(s, p.Settings.Body), nil
}

func geminiDetection(t Turns) object {
	input, detection := object{}, object{}
	switch t.Sensitivity {
	case "low", "high":
		s := strings.ToUpper(t.Sensitivity)
		detection["startOfSpeechSensitivity"], detection["endOfSpeechSensitivity"] = "START_SENSITIVITY_"+s, "END_SENSITIVITY_"+s
	}
	if t.Lead > 0 {
		detection["prefixPaddingMs"] = t.Lead.Milliseconds()
	}
	if t.Silence > 0 {
		detection["silenceDurationMs"] = t.Silence.Milliseconds()
	}
	if t.Manual {
		detection["disabled"] = true
	}
	if len(detection) > 0 {
		input["automaticActivityDetection"] = detection
	}
	if t.Uninterrupted {
		input["activityHandling"] = "NO_INTERRUPTION"
	}
	return input
}

func (m Gemini) tools(p *llm.Prompt, background bool) ([]object, error) {
	t := geminiTraitsOf(m.name())
	if m.AsyncTools && !t.async {
		return nil, llmUnsupported("a conversation with %s while tools run", m.name())
	}
	declarations, tools := functions(p), []object{}
	for i, f := range declarations {
		delete(f, "type")
		s, err := openAPI(p.Tools[i].Parameters)
		if err != nil {
			return nil, fmt.Errorf("tool %s: %w", p.Tools[i].Name, err)
		}
		f["parameters"] = s
		switch {
		case m.AsyncTools || background:
			f["behavior"] = "NON_BLOCKING"
		case t.asyncs:
			f["behavior"] = "BLOCKING"
		}
	}
	if len(declarations) > 0 {
		tools = append(tools, object{"functionDeclarations": declarations})
	}
	for _, n := range p.NativeTools {
		s, ok := n.(*native.WebSearch)
		if !ok {
			return nil, llmUnsupported("the native tool %s with Gemini's Live API", n.NativeKind())
		}
		search := object{}
		switch {
		case len(s.AllowedDomains) > 0:
			return nil, llmUnsupported("limiting Google Search to domains")
		case len(s.BlockedDomains) > 0 && !m.cloud():
			return nil, llmUnsupported("excluding domains from Google Search outside of Google Cloud")
		case len(s.BlockedDomains) > 0:
			search["excludeDomains"] = s.BlockedDomains
		}
		tools = append(tools, object{"googleSearch": search})
	}
	return tools, nil
}

// openAPI returns a schema in the form Gemini takes, which has fewer keywords
// than JSON Schema. The description says what else the schema demands.
func openAPI(s *jsonschema.Schema) (object, error) {
	if s == nil {
		return object{"type": "OBJECT", "properties": object{}}, nil
	}
	s = s.Clone()
	s.Walk(func(n *jsonschema.Schema) {
		if a := n.AdditionalProperties; a != nil && a.Bool == nil {
			n.Describe("The names are free.")
		}
		n.AdditionalProperties, n.PatternProperties, n.PropertyNames = nil, nil, nil
	})
	s, ok := jsonschema.Inline(s)
	if !ok {
		return nil, llmUnsupported("a schema that contains itself with Gemini's Live API")
	}
	out := openAPINode(s)
	if out["properties"] == nil {
		out["properties"] = object{}
	}
	return out, nil
}

func openAPINode(s *jsonschema.Schema) object {
	out, notes := object{}, []string{}
	put := func(k string, v any, set bool) {
		if set {
			out[k] = v
		}
	}
	types, options := slices.Clone(s.Types), slices.Concat(s.AnyOf, s.OneOf)
	null := func(o *jsonschema.Schema) bool { return o.Is("null") }
	nullable := slices.Contains(types, "null") || slices.ContainsFunc(options, null)
	types = slices.DeleteFunc(types, func(t string) bool { return t == "null" })
	options = slices.DeleteFunc(options, null)

	values := s.Enum
	if s.Const != nil {
		values = []any{s.Const}
	}
	if len(values) > 0 {
		var names []string
		for _, v := range values {
			if name, ok := v.(string); ok {
				names = append(names, name)
			}
		}
		if len(names) == len(values) {
			put("enum", names, true)
			types = []string{"string"}
		} else {
			notes = append(notes, "One of these: "+string(jsonx.MustMarshal(values)))
		}
	}
	if len(types) == 0 && len(s.Properties) > 0 {
		types = []string{"object"}
	}
	alternatives := []object{}
	for _, o := range options {
		alternatives = append(alternatives, openAPINode(o))
	}
	switch {
	case len(types) == 1:
		put("type", strings.ToUpper(types[0]), true)
	case len(types) > 1:
		for _, t := range types {
			alternatives = append(alternatives, object{"type": strings.ToUpper(t)})
		}
	}
	if len(alternatives) == 1 {
		maps.Copy(out, alternatives[0])
	} else {
		put("anyOf", alternatives, len(alternatives) > 1)
	}
	put("nullable", true, nullable)

	if slices.Contains(types, "object") {
		properties, order := object{}, []string{}
		for _, p := range s.Properties {
			properties[p.Name] = openAPINode(p.Schema)
			order = append(order, p.Name)
		}
		put("properties", properties, len(properties) > 0)
		put("propertyOrdering", order, len(order) > 1)
		put("required", s.Required, len(s.Required) > 0)
	}
	if s.Items != nil {
		put("items", openAPINode(s.Items), true)
	}
	for k, v := range map[string]*float64{"minimum": s.Minimum, "maximum": s.Maximum} {
		put(k, v, v != nil)
	}
	for k, v := range map[string]*int{"minLength": s.MinLength, "maxLength": s.MaxLength, "minItems": s.MinItems, "maxItems": s.MaxItems} {
		put(k, v, v != nil)
	}
	put("pattern", s.Pattern, s.Pattern != "")
	put("default", s.Default, s.Default != nil)

	rest := jsonschema.Schema{PrefixItems: s.PrefixItems, AllOf: s.AllOf, Not: s.Not, If: s.If, Then: s.Then, Else: s.Else, Format: s.Format,
		ExclusiveMinimum: s.ExclusiveMinimum, ExclusiveMaximum: s.ExclusiveMaximum, MultipleOf: s.MultipleOf, UniqueItems: s.UniqueItems}
	if text := rest.String(); text != "{}" && text != "true" {
		notes = append(notes, "It has to match this JSON Schema, too: "+text)
	}
	if text := strings.Join(slices.DeleteFunc(append([]string{s.Description}, notes...), func(s string) bool { return s == "" }), "\n"); text != "" {
		out["description"] = text
	}
	return out
}

// Content

// history returns the message with the conversation so far, or nil. If lenient is
// set, notes take the place of files that the model cannot read.
func (m Gemini) history(ctx context.Context, p *llm.Prompt, setup object, lenient bool) (object, error) {
	t := geminiTraitsOf(m.name())
	answered, native := map[string]bool{}, false // those that can be told as calls
	for _, r := range p.Messages {
		if r, ok := r.(*llm.Request); ok && t.calls {
			for _, p := range r.Parts {
				if p, ok := p.(*llm.ToolResultPart); ok && len(p.Files) == 0 {
					answered[p.CallID] = true
				}
			}
		}
	}
	var out []object
	add := func(role string, parts ...object) {
		if len(parts) > 0 {
			out = append(out, object{"role": role, "parts": parts})
		}
	}
	_, turns := p.Turns(llm.TurnOptions{})
	for _, turn := range turns {
		if turn.Response == nil {
			var results []object
			for _, p := range turn.Parts {
				switch p := p.(type) {
				case *llm.ToolResultPart:
					if answered[p.CallID] {
						results = append(results, object{"functionResponse": object{"id": p.CallID, "name": p.Tool, "response": geminiResult(p)}})
						continue
					}
					parts, err := m.parts(ctx, resultText(p).Content, true, true)
					if err != nil {
						return nil, err
					}
					add("user", parts...)
				case *llm.UserPart:
					parts, err := m.parts(ctx, p.Content, true, lenient)
					if err != nil {
						return nil, err
					}
					add("user", parts...)
				}
			}
			if len(results) > 0 { // which have to follow the calls
				at := len(out)
				for at > 0 && out[at-1]["role"] == "user" {
					at--
				}
				out = slices.Insert(out, at, object{"role": "user", "parts": results})
				native = true
			}
			continue
		}
		var parts []object
		for _, p := range turn.Response.Parts {
			text := ""
			switch p := p.(type) {
			case *llm.TextPart:
				text = p.Text
			case *llm.SpeechPart:
				text = p.Transcript
			case *llm.ToolCallPart:
				args := object{}
				jsonx.Unmarshal([]byte(p.Args), &args)
				if answered[p.CallID] {
					parts = append(parts, object{"functionCall": object{"id": p.CallID, "name": p.Tool, "args": args}})
					continue
				}
				text = "[I called the tool " + p.Tool + " with " + cmp.Or(p.Args, "{}") + "]"
			}
			if text != "" {
				parts = append(parts, object{"text": text})
			}
		}
		add("model", parts...)
	}
	if t.listener && slices.ContainsFunc(out, func(o object) bool { return o["role"] == "model" }) {
		all := []object{{"text": "This is our conversation so far."}}
		for _, turn := range out {
			who := "I said:"
			if turn["role"] == "model" {
				who = "You said:"
			}
			all = append(append(all, object{"text": who}), turn["parts"].([]object)...)
		}
		out = []object{{"role": "user", "parts": all}}
	}
	if len(out) == 0 {
		return nil, nil
	}
	if native {
		setup["historyConfig"] = object{"initialHistoryInClientContent": true}
	}
	return object{"turns": out, "turnComplete": native}, nil
}

func geminiResult(r *llm.ToolResultPart) object {
	if r.Outcome != llm.Succeeded {
		return object{"error": r.Text}
	}
	return object{"output": r.Text}
}

// parts returns the contents of a message.
func (m Gemini) parts(ctx context.Context, content []llm.Content, history, lenient bool) ([]object, error) {
	var out []object
	hears := geminiTraitsOf(m.name()).hears
	recording := slices.ContainsFunc(content, func(c llm.Content) bool { f, ok := c.(*llm.File); return ok && f.IsAudio() })
	transcribed := slices.ContainsFunc(content, func(c llm.Content) bool { t, ok := c.(llm.Text); return ok && t != "" && t != Spoken })
	for _, c := range content {
		switch c := c.(type) {
		case llm.Text:
			if c != "" && !(c == Spoken && recording && hears) {
				out = append(out, object{"text": string(c)})
			}
		case *llm.File:
			if c.IsAudio() && history && (transcribed || len(out) > 0 && !hears) {
				continue
			}
			f, err := m.readable(ctx, c)
			switch {
			case err != nil && lenient:
				out = append(out, object{"text": unreadable(c)})
			case err != nil:
				return nil, err
			case f.IsText():
				out = append(out, object{"text": string(f.Data)})
			default:
				out = append(out, object{"inlineData": inline(f)})
			}
		}
	}
	return out, nil
}

// readable returns a file in the form in which the model gets it.
func (m Gemini) readable(ctx context.Context, f *llm.File) (*llm.File, error) {
	switch {
	case f.IsImage():
		return loadImage(ctx, f)
	case f.IsAudio() && geminiTraitsOf(m.name()).hears:
		audio, err := unwav(f, geminiHears)
		if err != nil {
			return nil, err
		}
		return &llm.File{MediaType: geminiAudio, Data: audio}, nil
	case f.IsText() && len(f.Data) > 0:
		return f, nil
	}
	return nil, llmUnsupported("%s as input of %s", cmp.Or(f.MediaType, "a file"), m.name())
}

// load implements loader.
func (m Gemini) load(ctx context.Context, content []llm.Content) ([]llm.Content, error) {
	content = slices.Clone(content)
	for i, c := range content {
		if f, ok := c.(*llm.File); ok && f.IsImage() {
			loaded, err := loadImage(ctx, f)
			if err != nil {
				return nil, err
			}
			content[i] = loaded
		}
	}
	return content, nil
}

// loadImage returns an image with its data, which Gemini does not fetch.
func loadImage(ctx context.Context, f *llm.File) (*llm.File, error) {
	if len(f.Data) == 0 && f.URL != "" {
		var fetch safehttp.Fetcher
		got, err := fetch.Get(ctx, f.URL)
		if err != nil {
			if ctx.Err() != nil {
				return nil, context.Cause(ctx)
			}
			return nil, fmt.Errorf("%w: getting an image: %w", llm.ErrInvalidRequest, err)
		}
		f = &llm.File{MediaType: cmp.Or(f.MediaType, got.MediaType), Name: f.Name, Data: got.Data}
	}
	if len(f.Data) == 0 {
		return nil, llmUnsupported("images that are neither data nor a URL")
	}
	if f.MediaType == "" {
		f = llm.Data(f.Data, "")
	}
	return f, nil
}

func inline(f *llm.File) object {
	return object{"mimeType": f.MediaType, "data": base64.StdEncoding.EncodeToString(f.Data)}
}

// secret implements [Secret]. The key works with the method
// BidiGenerateContentConstrained of the Live API.
func (m Gemini) secret(ctx context.Context, c *Config, ttl time.Duration) (string, time.Time, error) {
	if m.cloud() {
		return "", time.Time{}, llmUnsupported("keys for browsers with Google Cloud")
	}
	client, _, err := m.service(ctx)
	if err != nil {
		return "", time.Time{}, err
	}
	setup, err := m.setup(c, "")
	if err != nil {
		return "", time.Time{}, err
	}
	expires := time.Now().Add(cmp.Or(ttl, time.Minute))
	var out struct {
		Name string `json:"name"`
	}
	body := object{"uses": 1, "newSessionExpireTime": expires.UTC().Format(time.RFC3339), "bidiGenerateContentSetup": setup}
	if _, err := client.JSON(ctx, httpx.Request{Path: "/auth_tokens", Body: body, Model: m.name()}, &out); err != nil {
		return "", time.Time{}, err
	}
	if out.Name == "" {
		return "", time.Time{}, &llm.APIError{Provider: client.Provider, Model: m.name(), Kind: llm.ErrBadResponse, Message: "the response has no key"}
	}
	return out.Name, expires, nil
}
