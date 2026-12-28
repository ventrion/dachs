package mcp_test

import (
	"context"
	"fmt"
	"net/http/httptest"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/mcp"
	"github.com/ventrion/dachs/tool"
)

// A program that offers a tool, and an agent that uses it.
func Example() {
	type city struct {
		City string `json:"city"`
	}
	weather := tool.New("weather", "Tells the weather.", func(_ context.Context, in city) (string, error) {
		return "It is raining in " + in.City + ".", nil
	})
	web := httptest.NewServer(&mcp.Service{Name: "weather", Tools: weather})
	defer web.Close()

	server := &mcp.Server{URL: web.URL}
	defer server.Close()
	model := agenttest.Script( // stands for a real model
		agenttest.Call("met_weather", `{"city":"Oslo"}`),
		agenttest.Text("Take an umbrella."),
	)
	a, err := agent.New[string](model, agent.Tools(tool.Prefix(server, "met_")))
	if err != nil {
		panic(err)
	}
	res, err := a.Run(context.Background(), "What should I take to Oslo?")
	if err != nil {
		panic(err)
	}
	fmt.Println(res.Output)
	// Output: Take an umbrella.
}
