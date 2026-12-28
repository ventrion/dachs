package realtime_test

import (
	"errors"
	"regexp"
	"strings"
	"testing"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/native"
	"github.com/ventrion/dachs/provider/compat"
	"github.com/ventrion/dachs/provider/google"
	"github.com/ventrion/dachs/provider/openai"
	"github.com/ventrion/dachs/provider/xai"
	"github.com/ventrion/dachs/realtime"
)

type session = realtime.Session[string]

type scene struct {
	*testing.T
	tape    *tape
	session *session
	watch   *watch
}

func (c scene) speak() { c.session.Write(seconds(0.5)) }

// type_ sends the n-th text of the recording.
func (c scene) type_(n int) {
	c.Helper()
	must(c.T, c.session.Send(c.Context(), c.tape.texts()[n]))
}

// listen plays the audio and waits until the model has said n things.
func (c scene) listen(n int) {
	c.Helper()
	if n == 1 {
		go play(c.session)
	}
	c.watch.until(n, "said ")
}

func speaks(c scene) { c.speak(); c.listen(1) }

// interrupts speaks again after the model has said a little.
func interrupts(c scene) {
	c.speak()
	c.session.Read(make([]byte, 48))
	c.watch.until(2, "speech_started")
	c.listen(1)
}

func types(c scene) { c.type_(0); c.listen(1) }

var alice = agent.Continue(agent.Conversation{Messages: llm.History{
	&llm.Request{Parts: []llm.RequestPart{&llm.UserPart{Content: []llm.Content{llm.Text("My name is Alice and my favorite color is teal.")}}}},
	&llm.Response{Parts: []llm.ResponsePart{&llm.TextPart{Text: "Nice to meet you, Alice!"}}},
}})

var paris = agent.Continue(agent.Conversation{Messages: llm.History{
	&llm.Request{Parts: []llm.RequestPart{&llm.UserPart{Content: []llm.Content{llm.Text("What is the weather in Paris?")}}}},
	&llm.Response{Parts: []llm.ResponsePart{&llm.ToolCallPart{Tool: "get_weather", CallID: "call_1", Args: `{"city":"Paris"}`}}},
	&llm.Request{Parts: []llm.RequestPart{&llm.ToolResultPart{Tool: "get_weather", CallID: "call_1", Text: "Hailing, wind code ZEBRA-7"}}},
	&llm.Response{Parts: []llm.ResponsePart{&llm.TextPart{Text: "It is hailing in Paris."}}},
}})

// spoken is a conversation of which there is a recording, but no transcript.
var spoken = agent.Continue(agent.Conversation{Messages: llm.History{
	&llm.Request{Parts: []llm.RequestPart{&llm.UserPart{Content: []llm.Content{llm.Text(realtime.Spoken), llm.Data([]byte(
		"RIFF\x28\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00\x01\x00\x80\x3e\x00\x00\x00\x7d\x00\x00\x02\x00\x10\x00data\x04\x00\x00\x00\x02\x00\x02\x00"), "audio/wav")}}}},
	&llm.Response{Parts: []llm.ResponsePart{&llm.TextPart{Text: "Nice to meet you!"}}},
}})

// always are the things we send to Gemini that the recorded client did not.
var always = []string{"gemini/setup/sessionResumption", "gemini/setup/contextWindowCompression", "gemini/setup/tools/*/functionDeclarations/*/parameters/propertyOrdering"}

// cutOff is what was interrupted, of which more or less is heard each time.
var cutOff = regexp.MustCompile(`(?m)^model: .* \(interrupted\)\n`)

// TestRecorded holds the recorded conversations again.
func TestRecorded(t *testing.T) {
	oai := func(m realtime.OpenAI) func(p *tape) realtime.Model {
		return func(p *tape) realtime.Model {
			m := m
			m.Client = openai.Client{Key: "secret", BaseURL: p.url}
			return m
		}
	}
	grok := func(p *tape) realtime.Model {
		return realtime.XAI{Client: xai.Client{Key: "secret", BaseURL: p.url}}
	}
	eleven := func(p *tape) realtime.Model { return realtime.ElevenLabs{Key: "secret", BaseURL: p.url} }
	azure := func(p *tape) realtime.Model {
		return realtime.Azure{Model: "gpt-realtime", Client: compat.Azure{Key: "secret", Endpoint: p.url}}
	}
	live := func(m realtime.VoiceLive) func(p *tape) realtime.Model {
		return func(p *tape) realtime.Model {
			m := m
			m.Client = compat.Azure{Key: "secret", Endpoint: p.url}
			return m
		}
	}
	gemini := func(m realtime.Gemini) func(p *tape) realtime.Model {
		return func(p *tape) realtime.Model {
			m := m
			m.Model = strings.TrimPrefix(p.session()["model"].(string), "models/")
			m.Client = google.Client{Key: "secret", BaseURL: p.url + "/v1beta"}
			return m
		}
	}
	google := gemini(realtime.Gemini{})
	minimal := []agent.Option{agent.Settings(llm.Settings{Thinking: llm.EffortMinimal})}
	mini := realtime.OpenAI{Model: "gpt-realtime-2.1-mini"}
	whisper := realtime.Options{Transcriber: "gpt-realtime-whisper"}
	writing := realtime.Options{Transcriber: "gpt-realtime-whisper", TextOutput: true}
	for _, c := range []struct {
		tape     string
		model    func(p *tape) realtime.Model
		options  realtime.Options
		agent    []agent.Option
		until    int
		script   func(c scene)
		expected []string // differences
		history  string
	}{
		{tape: "openai_vad", model: oai(mini), options: whisper, script: speaks, history: `
user: Hello, my name is Marcelo.
model: Hello, Marcelo! Great to meet you. How can I help you today?`},
		{tape: "openai_barge_in", model: oai(mini), options: whisper, script: interrupts, expected: []string{"conversation.item.truncate/audio_end_ms"}, history: `
user: Hello, my name is Marcelo.
user: Hello, my name is Marcelo.
model: Oi, Marcelo! Que bom falar com você. Como posso te ajudar hoje?`},
		{tape: "openai_tool", model: oai(mini), options: writing, script: types, history: `
user: What is the weather in London?
call get_weather { "city": "London" }
result call_uMNE0Myi2tDTPu0w:  It is foggy and 12 degrees in London.
text: It is foggy and 12 degrees in London.`},
		{tape: "openai_history", model: oai(mini), options: writing, agent: []agent.Option{alice}, script: func(c scene) { c.type_(1); c.listen(1) }, history: `
user: What is my name and favorite color?
text: Your name is Alice, and your favorite color is teal!`},
		{tape: "openai_failed", model: oai(mini), options: writing, script: func(c scene) {
			must(c.T, c.session.Add(c.Context(), &llm.File{MediaType: "image/png", Data: []byte("this is not a png")}))
			c.type_(0)
			c.watch.until(1, "trouble")
		}, history: `
user: <image/png 17>
user: What is in the image?`},
		{tape: "openai_idle", model: oai(mini), options: realtime.Options{Transcriber: "gpt-realtime-whisper", Turns: realtime.Turns{Idle: 5 * time.Second}}, script: func(c scene) {
			c.type_(0)
			c.listen(1)
			c.speak()
			c.listen(2)
		}, history: `
user: Say hi in two words.
model: Hi there.
model: Hey, I'm still here! Anything you want to chat about?`},
		{tape: "openai_interrupt", model: oai(mini), expected: []string{"conversation.item.truncate/audio_end_ms"}, script: func(c scene) {
			c.type_(0)
			b := make([]byte, 48)
			c.session.Read(b)
			c.session.Read(b)
			c.watch.until(1, "end")
			must(c.T, c.session.Interrupt(c.Context()))
			c.type_(1)
			c.watch.until(1, "interrupted ")
			c.listen(1)
		}, history: `
user: Tell me about the moon.
user: Say goodbye.
model: Alright, take care and goodbye for now. We'll talk again soon!`},
		{tape: "openai_crossing", model: oai(mini), script: func(c scene) {
			c.speak()
			c.watch.until(1, "speech_stopped")
			c.type_(0)
			c.listen(1)
			c.listen(2)
		}, history: `
user: Also, what is 2 plus 2? Answer with the number.
user: Hello, my name is Marcelo.
model: Hi Marcelo, it’s great to meet you!
model: Alright, let me think this through for a moment.
model: Four`},
		{tape: "openai_call", model: oai(realtime.OpenAI{Model: "gpt-realtime", Call: "rtc_1"}), options: whisper, script: types, history: `
user: Say hello.
model: Hello there.`},
		{tape: "openai_hang_up", model: oai(realtime.OpenAI{Model: "gpt-realtime", Call: "rtc_1"}), options: whisper, script: func(scene) {}},

		{tape: "xai_vad", model: grok, script: speaks, history: `
user: Hello, my name is Marcelo.
model: Hello Marcelo! Nice to meet you. How can I help you today?`},
		{tape: "xai_barge_in", model: grok, script: interrupts, history: `
user: Hello, my name is Marcelo.
user: Hello, my name is Marcelo.
model: Hi Marcelo!`},
		{tape: "xai_tool", model: grok, script: func(c scene) { c.type_(0); c.listen(1); c.listen(2) }, history: `
user: What is the weather in London?
model: I'll check the weather for London right away.
call get_weather {"city":"London"}
result call-af8ed632-2074-4b5f-b719-7aa47250d3c6-0:  It is foggy and 12 degrees in London.
model: It is foggy and 12 degrees in London. The weather is foggy and 12 degrees.`},
		{tape: "xai_history", model: grok, agent: []agent.Option{alice}, script: func(c scene) { c.type_(1); c.listen(1) }, history: `
user: What is my name and favorite color?
model: Your name is Alice and your favorite color is teal. If there's anything else you'd like to share or chat about, I'm all ears!`},
		{tape: "xai_thinking", model: grok, agent: []agent.Option{agent.Settings(llm.Settings{Thinking: llm.EffortNone})}, script: types, history: `
user: Say a short greeting.
model: Hello there!`},
		{tape: "xai_resumed", model: grok, script: speaks, history: `
user: Can you look up on the web how many people live in Amsterdam? What is my favorite color?
model: I can't browse the web, but Amsterdam has roughly nine hundred thousand residents. And I don't know your favorite color.`},
		{tape: "xai_reconnect", model: grok, script: func(c scene) { c.type_(0); c.listen(1); c.type_(2); c.listen(2) }, history: `
user: Remember exactly: the code word is cobalt. Briefly acknowledge it.
model: Got it—code word noted.
user: What code word did I ask you to remember?
model: Cobalt.`},
		{tape: "xai_reconnect_tool", model: grok, script: func(c scene) { c.type_(0); c.listen(1); c.listen(2); c.type_(2); c.listen(3) }, history: `
user: What is the weather in Paris?
model: I'll check the weather for you.
call get_weather {"city":"Paris"}
result call-29e01a9a-5839-4918-8bdf-86aa5658e867-0:  It is foggy and 12 degrees in Paris.
model: It is foggy and 12 degrees in Paris.
user: How many degrees did the weather tool report? Answer with just the number.
model: 12`},
		{tape: "xai_push", model: grok, until: 34, options: realtime.Options{Turns: realtime.Turns{Manual: true}}, script: func(c scene) {
			c.speak()
			must(c.T, c.session.Add(c.Context(), c.tape.texts()[0]))
			must(c.T, c.session.Commit(c.Context()))
			c.listen(1)
		}, history: `
user: Greet me by name.
user: Hello, my name is Marcelo.
model: Hello Marcelo! Nice to meet you!`},

		{tape: "elevenlabs_vad", model: eleven, script: speaks, history: `
user: Hello, my name is Marcelo.
model: Hello Marcelo, nice to meet you!`},
		{tape: "elevenlabs_barge_in", model: eleven, script: interrupts, history: `
user: Hello, my name is Marcelo.
user: Hello, my name is Marcelo.
model: Hello Marcelo. It is nice to meet you. How can I help you today?`},
		{tape: "elevenlabs_tool", model: eleven, script: types, history: `
user: What is the weather in London?
call get_weather {"city": "London"}
result chatcmpl-tool-bd9079791dba771b:  It is foggy and 12 degrees in London.
model: It is foggy and twelve degrees in London.`},
		{tape: "elevenlabs_parallel", model: eleven, expected: []string{"conversation.item.create/item/*"}, script: func(c scene) { c.type_(0); c.listen(1); c.type_(1); c.listen(2) }, history: `
user: What is the weather in Paris and in Berlin? Check both at once.
call get_weather {"city": "Paris"}
result chatcmpl-tool-93c885a3aaa851c3:  It is foggy and 12 degrees in Paris.
call get_weather {"city": "Berlin"}
result chatcmpl-tool-9ca75c7325a318a0:  It is foggy and 12 degrees in Berlin.
model: The weather in Paris is foggy with a temperature of twelve degrees, and the same goes for Berlin, which is also foggy and at twelve degrees.
user: What is two plus two?
model: Two plus two equals four.`},
		// The recorded client did not ask for a response when it ended the turn.
		{tape: "elevenlabs_push", model: eleven, until: 33, expected: []string{"input_audio_buffer.commit", "conversation.item.create"}, options: realtime.Options{Turns: realtime.Turns{Manual: true}}, script: func(c scene) {
			c.speak()
			must(c.T, c.session.Add(c.Context(), c.tape.texts()[0]))
			must(c.T, c.session.Commit(c.Context()))
			c.listen(1)
		}, history: `
user: Greet me by name.
user: Hello, my name is Marcelo.
model: Hello Marcelo, it is wonderful to meet you.`},
		{tape: "elevenlabs_reconnect", model: eleven, script: func(c scene) { c.type_(0); c.listen(1); c.type_(2); c.listen(2) }, history: `
user: Remember exactly: the code word is cobalt. Briefly acknowledge it.
model: I have noted the code word.
user: What code word did I ask you to remember?
model: The code word you asked me to remember is cobalt.`},

		{tape: "azure_vad", model: azure, script: speaks, history: `
user: Hello, my name is Marcelo.
model: Hi Marcelo, it's great to meet you! What can I help you with today?`},
		{tape: "azure_no_transcriber", model: azure, script: speaks, history: `
user: (The person said something. There is no transcript.)
model: Hi Marcelo, it's great to meet you. How can I help you today?`},
		{tape: "azure_tool", model: azure, options: realtime.Options{Transcriber: "gpt-4o-transcribe"}, script: speaks, history: `
user: Hello, my name is Marcelo.
call remember_name { "name": "Marcelo" }
result call_42LHxWvnwPP9TAch:  Stored Marcelo.
model: Hello Marcelo, it's great to meet you! How can I help you today?`},

		{tape: "voicelive_vad", model: live(realtime.VoiceLive{Model: "gpt-realtime"}), script: speaks, history: `
user: Cześć, nazywam się Marcelo.
model: Hi Marcelo, nice to meet you! How can I help you today?`},
		{tape: "voicelive_cascade", model: live(realtime.VoiceLive{Model: "gpt-5-mini", NoiseReduction: "azure_deep_noise_suppression", EchoCancellation: true}),
			agent: []agent.Option{agent.Settings(llm.Settings{Body: map[string]any{"turn_detection": map[string]any{
				"type": "azure_semantic_vad_multilingual", "languages": []string{"en", "fr"},
				"end_of_utterance_detection": map[string]any{"model": "semantic_detection_v1_multilingual", "timeout_ms": 800}}}})}, script: speaks, history: `
user: Hello, my name is Marcelo.
model: Hello Marcelo! Nice to meet you.`},
		{tape: "voicelive_reasoning", model: live(realtime.VoiceLive{Model: "gpt-5"}), options: realtime.Options{TextOutput: true, Turns: realtime.Turns{Semantic: true}},
			agent: []agent.Option{agent.Settings(llm.Settings{Thinking: llm.EffortHigh})}, script: types, history: `
user: A bat and a ball cost 1.10 in total, and the bat costs 1.00 more than the ball. How much is the ball?
text: The ball costs 5 cents.`},
		{tape: "voicelive_history", model: live(realtime.VoiceLive{Model: "gpt-realtime"}), options: realtime.Options{TextOutput: true}, agent: []agent.Option{alice}, script: func(c scene) { c.type_(1); c.listen(1) }, history: `
user: What is my name and favorite color?
text: Your name is Alice, and your favorite color is teal. I’ve got it locked in!`},
		{tape: "voicelive_text", model: live(realtime.VoiceLive{Model: "gpt-realtime"}), options: realtime.Options{TextOutput: true}, script: types, history: `
user: Say a short greeting.
text: Hello there!`},
		{tape: "voicelive_tool", model: live(realtime.VoiceLive{Model: "gpt-realtime"}), options: realtime.Options{TextOutput: true},
			agent: []agent.Option{agent.Settings(llm.Settings{ParallelTools: new(false)})}, script: types, history: `
user: What is the weather in London?
call get_weather { "city": "London" }
result call_gjzQgB58ZBkvkAhK:  It is foggy and 12 degrees in London.
text: It is foggy and 12 degrees in London.`},

		{tape: "gemini_vad", model: google, script: speaks, history: `
user: Hello, my name is Marcelo.
model: Hi Marcelo, I'm Gemini.`},
		{tape: "gemini_barge", model: google, script: interrupts, history: `
user: Hello, my name is Marcelo.
user: Hello, my name is Marcelo.
model: Hello again Marcelo. How can I assist you today?`},
		{tape: "gemini_tool", model: google, script: types, history: `
user: Please record a reading of 5 with the note "steady".
call record_reading {"qbf_note":"steady","zqx_measurement":5}
result function-call-3225422447732038294:  Recorded 5 (steady).
model: I have recorded a reading of 5 with the note "steady."`},
		{tape: "gemini_search", model: google, agent: []agent.Option{agent.Native(&native.WebSearch{})}, script: types, history: `
user: Search the web: who won the most recent Formula 1 race?
model: Kimi Antonelli won the most recent Formula 1 race, the Italian Grand Prix in 2026.
*llm.NativeCallPart
*llm.NativeResultPart`},
		{tape: "gemini_context", model: google, script: func(c scene) {
			must(c.T, c.session.Add(c.Context(), c.tape.texts()[0]))
			c.type_(1)
			c.listen(1)
		}, history: `
user: The visitor is called Ada.
user: What is the visitor called?
model: The visitor is Ada.`},
		{tape: "gemini_history", model: google, agent: []agent.Option{alice}, script: func(c scene) { c.type_(1); c.listen(1) }, history: `
user: What is my name and favorite color?
model: Your name is Alice, and your favorite color is teal.`},
		{tape: "gemini_history_audio", model: google, agent: []agent.Option{spoken}, expected: []string{"gemini/clientContent/turns/0/parts/0/inlineData/data"}, script: func(c scene) { c.type_(0); c.listen(1) }, history: `
user: What is my name?
model: Your name is Alice.`},
		{tape: "gemini_history_calls", model: google, agent: []agent.Option{paris}, script: func(c scene) { c.type_(1); c.listen(1) }, history: `
user: What wind code did the weather tool return?
model: The weather tool returned wind code ZEBRA-7.`},
		{tape: "gemini_image_spoken", model: google, script: func(c scene) {
			must(c.T, c.session.Show(c.Context(), c.tape.image()))
			speaks(c)
		}, history: `
user: What fruit is in the image?
model: That fruit is a kiwi.`},
		{tape: "gemini_image_spoken4", model: google, agent: minimal, script: func(c scene) {
			must(c.T, c.session.Show(c.Context(), c.tape.image()))
			speaks(c)
		}, history: `
user: What fruit is in the image?
model: The image shows a sliced kiwi fruit.`},
		{tape: "gemini_4_image", model: google, agent: minimal, script: func(c scene) {
			must(c.T, c.session.Show(c.Context(), c.tape.image()))
			types(c)
		}, history: `
user: What fruit is in the image?
model: The image shows a sliced kiwifruit.`},
		{tape: "gemini_writes", model: google, script: types, history: `
user: What is the capital of France?
text: The capital of France is Paris.`},
		{tape: "gemini_thinking", model: google, script: func(c scene) { c.type_(0); c.listen(1); c.listen(2) }, history: `
user: Find me a flight from Amsterdam to Lisbon, then tell me the cheapest one.
model: Let me check the available flights for you.
call search_flights {"destination":"Lisbon","origin":"Amsterdam"}
result call_3850_fc_0_0:  KLM at 120 dollars
model: The flight found from Amsterdam to Lisbon is KLM for $120, which is currently the cheapest (and only available) option.`},
		{tape: "gemini_4_tool", model: google, agent: minimal, script: func(c scene) { c.type_(0); c.listen(1); c.type_(1); c.listen(2) }, history: `
user: Please tell me the vault code.
call get_vault_code {}
result fc_16565034557415972871:  {"error":"The tool raised an unhandled error."}
model: I'm sorry, but I am unable to retrieve the vault code right now.
user: What is two plus two?
model: Two plus two equals four.`},
		{tape: "gemini_result_image", model: gemini(realtime.Gemini{AsyncTools: true}), script: types, history: `
user: What fruit is on the table?
call take_photo {}
result call_584331:  Photo taken.
model: There is a kiwi on the table.`},
		{tape: "gemini_4_result_image", model: gemini(realtime.Gemini{AsyncTools: true}), agent: minimal, script: types, history: `
user: What fruit is on the table?
call take_photo {}
result call_12868197510504339466:  Photo taken.
model: There is a sliced kiwi sitting on the table.`},
		{tape: "gemini_async_speech", model: gemini(realtime.Gemini{AsyncTools: true}), script: func(c scene) { c.type_(0); c.listen(1); c.listen(2) }, history: `
user: Find me a flight to Lisbon please.
call search_flights {"destination":"Lisbon"}
result function-call-8636846655804430165:  Cheapest flight to Lisbon: KLM 1234 at 09:15 for 180 euros.
model: Please hold while I search for flights to Lisbon.
model: The cheapest flight to Lisbon is KLM 1234 at 9:15 for 180 euros.`},
		{tape: "gemini_typed_during_tool", model: gemini(realtime.Gemini{AsyncTools: true}), script: func(c scene) { c.type_(0); c.watch.until(1, "delta"); c.type_(1); c.listen(1); c.listen(3) }, history: `
user: Find me a flight to Lisbon please.
call search_flights {"destination":"Lisbon"}
result function-call-16530652496524815862:  Cheapest flight to Lisbon: KLM 1234 at 09:15 for 180 euros.
model: Please hold on, I am searching for flights to Lisbon for you.
user: While you search: what is the capital of Portugal? Answer in one word.
model: Lisbon. The flight search is still running.
model: The cheapest flight to Lisbon is KLM 1234 at 9 15 AM for 180 euros.`},
		{tape: "gemini_when_idle", model: google, script: func(c scene) { c.type_(0); c.listen(1); c.type_(1); c.listen(2) }, history: `
user: Begin.
model: FIRST RESPONSE COMPLETE
user: <system>Say exactly "QUEUED MARKER RECEIVED".</system>
model: QUEUED MARKER RECEIVED`},
		{tape: "gemini_unheard", model: google, options: realtime.Options{NoTranscript: true}, script: speaks, history: `
user: (The person said something. There is no transcript.)
model: Hello Marcelo, nice to meet you.`},
	} {
		t.Run(c.tape, func(t *testing.T) {
			t.Parallel()
			p := load(t, c.tape)
			if c.until > 0 {
				p.until(c.until)
			}
			s, err := realtime.Connect(t.Context(), p.agent(c.agent...), c.model(p), realtime.Configure(c.options))
			must(t, err)
			defer s.Close()
			w := follow(t, s)
			c.script(scene{t, p, s, w})
			must(t, s.Close())
			w.finish()
			res, _ := s.Result()
			if got := cutOff.ReplaceAllString("\n"+show(res.Messages()), ""); got != c.history+"\n" {
				t.Errorf("history:%swant:%s", got, c.history)
			}
			p.compare(append(c.expected, always...)...)
			if last := p.requests[len(p.requests)-1]; strings.HasPrefix(c.history, "\nuser: Say hello.") && last.URL.Path != "/realtime/calls/rtc_1/hangup" {
				t.Errorf("the last request was for %s", last.URL)
			}
		})
	}
}

func TestRecordedRefusal(t *testing.T) {
	p := load(t, "gemini_rejected")
	m := realtime.Gemini{Model: "gemini-2.5-flash-native-audio-preview-09-2025", Voice: "alloy", Client: google.Client{Key: "secret", BaseURL: p.url + "/v1beta"}}
	_, err := realtime.Connect(t.Context(), p.agent(), m)
	if !errors.Is(err, llm.ErrInvalidRequest) || !strings.Contains(err.Error(), "'alloy' is not available") {
		t.Errorf("error %v", err)
	}
	p.compare(always...)
	if r := p.requests[0]; r.URL.Path != "/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent" || r.Header.Get("X-Goog-Api-Key") != "secret" {
		t.Errorf("request to %s with %v", r.URL, r.Header)
	}
}
