// Weather shows the smallest useful agent: Go functions as tools, and an answer
// that is a Go value.
//
//	go run ./examples/weather "Oslo and Rome"
package main

import (
	"cmp"
	"context"
	"fmt"
	"log"
	"os"
	"strings"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/llm"
	_ "github.com/ventrion/dachs/provider/all"
	"github.com/ventrion/dachs/tool"
)

// Comparison is the answer. The model gets a schema made from it.
type Comparison struct {
	Warmest string `json:"warmest" description:"The city where it is warmest"`
	Advice  string `json:"advice" description:"What to wear there, in one sentence"`
}

// station knows the weather. A real one would ask a service.
type station map[string]float64

type place struct {
	City string `json:"city" description:"Name of the city in English"`
}

type weather struct {
	Celsius float64 `json:"celsius"`
}

// Weather is an ordinary method; its doc comment is for you, the description of
// the tool for the model.
func (s station) Weather(_ context.Context, in place) (weather, error) {
	t, ok := s[in.City]
	if !ok {
		// The model reads this and can correct itself.
		return weather{}, llm.Retryf("no station in %q; there are some in Oslo, Rome and Cairo", in.City)
	}
	return weather{t}, nil
}

func newAgent(model llm.Model) (*agent.Agent[Comparison], error) {
	s := station{"Oslo": -4, "Rome": 13, "Cairo": 21}
	return agent.New[Comparison](model,
		agent.Instructions("Compare the weather in the cities the user names."),
		agent.Tools(tool.New("weather", "Current weather in a city.", s.Weather)),
	)
}

func run(ctx context.Context, model llm.Model) error {
	a, err := newAgent(model)
	if err != nil {
		return err
	}
	res, err := a.Run(ctx, cmp.Or(strings.Join(os.Args[1:], " "), "Oslo and Rome"))
	if err != nil {
		return err
	}
	fmt.Printf("%s. %s\n(%s)\n", res.Output.Warmest, res.Output.Advice, res.Usage)
	return nil
}

func main() {
	model, err := llm.Open(cmp.Or(os.Getenv("DACHS_MODEL"), "anthropic:claude-sonnet-5-6"))
	if err != nil {
		log.Fatal(err)
	}
	if err := run(context.Background(), model); err != nil {
		log.Fatal(err)
	}
}
