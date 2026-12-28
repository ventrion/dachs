// Package decision runs agents on models that decide instead of writing.
//
// A decision model answers typed questions about a text: yes or no, one of
// several options, or a level of a rubric. Every answer comes with a
// probability. That is faster and cheaper than having a language model write
// the same as JSON, and it tells how sure the model is.
//
// # Agents
//
// The packages provider/systemone, provider/openai and provider/google have
// decision models. They are used like any other model. The output of the agent
// is what is asked:
//
//	type Triage struct {
//		_      struct{} `description:"Triage a support ticket."`
//		Urgent bool     `json:"urgent" description:"Does this need a reply within the hour?"`
//		Team   string   `json:"team" enum:"billing,technical,sales" description:"Which team owns it?"`
//	}
//
//	model, err := llm.Open("typesafe:jev-latest")
//	triage, err := agent.New[Triage](model, agent.Instructions("You sort the mail of an online store."))
//	result, err := triage.Run(ctx, "I was charged twice!")
//
// The probabilities are in llm.Response.Certainty.
//
// A question needs something to ask: the description of the field or, if the
// output is a single value, the instructions of the agent. What becomes a
// question, by the schema of the field:
//
//   - A boolean is a question of yes or no. The answer is yes if that is at
//     least as likely as [Options].Yes.
//   - An enum of texts or numbers is a choice. If the field is optional, or can
//     be null, "none of these" is one more option.
//   - An array of an enum is a question of yes or no for each value.
//   - An object is all of its fields. With booleans as values and an enum for
//     the names it is a question of yes or no for each name.
//   - A number between 0 and a maximum is the probability of yes, in these
//     units: a maximum of 100 makes it a percentage.
//   - Successive whole numbers that all have a description are the levels of a
//     rubric.
//
// Constants are filled in. Fields that cannot be asked, such as free text, are
// left out if they are optional or have a default. If they are required, the
// model cannot be used for this output or tool.
//
// A schema can describe the options too, which struct tags cannot. A type gets
// one by its method JSONSchema, and each kind of question can make it:
//
//	type Urgency int
//
//	func (Urgency) JSONSchema() *jsonschema.Schema {
//		return decision.Score{
//			Text:   "How urgent is it?",
//			Levels: []string{"Can wait a week", "Should be handled today", "Needs a reply within the hour"},
//		}.Schema()
//	}
//
// # Tools
//
// With tools, or with several kinds of output, the model first chooses among
// them by their descriptions, and then answers the questions of the chosen
// one. Both are asked in one request as long as that is cheaper than two.
//
// A decision model does not know what it has done before, so a tool it has
// called is not offered to it again until the user writes something new.
//
// If the model chooses a tool it cannot fill in, or is not sure enough
// according to [Options], the step fails with a [HandOff]. That is an error
// with which llm.Fallback goes on to the next model, so a language model can
// do what is left:
//
//	model := llm.NewFallback(
//		llm.WithSettings(small, llm.Settings{Extra: []llm.ProviderOptions{&decision.Options{Route: 0.8}}}),
//		large,
//	)
//
// Decision models cannot write text, so an agent whose output is a string does
// not work with them.
//
// # Without an agent
//
// Questions can also be asked directly, with [Model].Decide. To use another
// decision model, implement [Decider] and put it into a [Model].
package decision
