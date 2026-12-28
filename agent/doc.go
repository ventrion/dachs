// Package agent runs language models in a loop with tools until they produce
// an answer of a Go type.
//
//	type Forecast struct {
//		Summary string  `json:"summary"`
//		High    float64 `json:"high" description:"In degrees Celsius"`
//	}
//
//	a, err := agent.New[Forecast](model,
//		agent.Instructions("You are a meteorologist."),
//		agent.Tools(tool.New("weather", "Current weather in a city.", station.Weather)),
//	)
//	...
//	res, err := a.Run(ctx, "What's Oslo like tomorrow?")
//	fmt.Println(res.Output.High)
//
// # Options
//
// An agent is a model and a list of options. The same options can be given to
// [New], to [Agent.With] and to a single [Agent.Run], where later ones add to
// or replace earlier ones. There is no separate concept of a plugin: anything
// that extends an agent, from a rate limiter to a memory, is an [Option],
// usually made of other options.
//
// Options are applied anew for every run. State an option creates while it is
// applied therefore belongs to one run, and state captured when the option was
// made is shared by all runs:
//
//	func MaxSearches(n int) agent.Option {
//		// shared by all runs
//		return func(s *agent.Setup) error {
//			used := 0 // this run only
//			return s.Apply(agent.Use(agent.Hooks{ ... }))
//		}
//	}
//
// # Errors
//
// A tool or validator that returns llm.Retryf asks the model to correct
// itself; llm.Failf tells it that something does not work. Any other error ends
// the run. The error returned by Run is then a [*RunError], which has the
// conversation up to that point. When a tool call has to wait for a person or
// another system, Run returns a [*Paused] instead; continue it with [Resume].
package agent
