package main

import (
	"testing"

	"github.com/ventrion/dachs/agenttest"
)

func Test(t *testing.T) {
	m := agenttest.Script(
		agenttest.Call("weather", `{"city":"Oslo"}`), agenttest.Call("weather", `{"city":"Rom"}`), agenttest.Call("weather", `{"city":"Rome"}`),
		agenttest.Call("final_result", `{"warmest":"Rome","advice":"A light coat."}`))
	a, err := newAgent(m)
	if err != nil {
		t.Fatal(err)
	}
	res, err := a.Run(t.Context(), "Oslo and Rome")
	if err != nil || res.Output != (Comparison{"Rome", "A light coat."}) || res.Usage.Requests != 4 {
		t.Error(res, err)
	}
}
