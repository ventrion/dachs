package main

import (
	"context"
	"strings"
	"testing"

	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/llm"
)

func Test(t *testing.T) {
	m := agenttest.Func(func(ctx context.Context, p *llm.Prompt) (*llm.Response, error) {
		text := p.Messages[0].(*llm.Request).Parts[0].(*llm.UserPart).Text()
		day := "2027-05-03"
		if strings.Contains(text, "Tomorrow") && strings.Contains(p.Instructions[0].Text, "relative") {
			day = "2027-05-04"
		}
		if strings.HasPrefix(p.Instructions[0].Text, "Extract") {
			return agenttest.Call("final_result", `{"title":"Event","day":"`+day+`"}`)(ctx, p)
		}
		return agenttest.Auto().Generate(ctx, p) // the judge
	})
	reports, err := compare(t.Context(), m)
	if err != nil || len(reports) != 2 {
		t.Fatal(err)
	}
	for i, right := range []float64{0.5, 1} {
		if got := reports[i].Summary().Checks["day"]; got != right {
			t.Errorf("%s: %v days are right\n%s", reports[i].Name, got, reports[i])
		}
	}
}
