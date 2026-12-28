package a2a_test

import (
	"context"
	"fmt"
	"log"
	"net/http/httptest"

	"github.com/ventrion/dachs/a2a"
	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/agenttest"
)

// One agent is served to others, and another one uses it as a tool.
func Example() {
	ctx := context.Background()

	model := agenttest.Script(agenttest.Text("The train leaves at 9:05."))
	timetable, err := agent.New[string](model, agent.Name("Timetable"), agent.Description("Knows when trains leave."))
	if err != nil {
		log.Fatal(err)
	}
	server := a2a.New(timetable, a2a.Options{})
	defer server.Shutdown(ctx)
	web := httptest.NewServer(server)
	defer web.Close()

	remote := &a2a.Client{URL: web.URL}
	card, err := remote.Describe(ctx)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(card.Name, "-", card.Description)

	model = agenttest.Script(
		agenttest.Call("timetable", `{"message":"When does the next train to Rome leave?"}`),
		agenttest.Text("You have to be there at nine."),
	)
	assistant, err := agent.New[string](model, agent.Tools(remote.Tool("timetable", card.String())))
	if err != nil {
		log.Fatal(err)
	}
	res, err := assistant.Run(ctx, "When do I have to be at the station?", agent.OnEvent(func(_ context.Context, ev agent.Event) {
		if u, ok := ev.(*a2a.Update); ok && u.Status != nil {
			fmt.Println(u.Status.Status.State)
		}
	}))
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(res.Output)

	// Output:
	// Timetable - Knows when trains leave.
	// TASK_STATE_COMPLETED
	// You have to be there at nine.
}
