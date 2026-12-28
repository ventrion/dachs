package realtime_test

import (
	"context"
	"fmt"
	"io"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/realtime"
	"github.com/ventrion/dachs/realtime/realtimetest"
	"github.com/ventrion/dachs/tool"
)

func ExampleConnect() {
	tables := tool.New("free_tables", "Counts the free tables.", func(_ context.Context, in struct{ Day string }) (int, error) {
		return 2, nil
	})
	waiter := agent.Must(agent.New[string](nil, agent.Instructions("You take reservations. Be brief."), agent.Tools(tables)))

	// Instead of realtime.OpenAI{Voice: "marin"}, a script plays the model and
	// the person.
	model := realtimetest.Script(
		realtimetest.Hear("Is there a table on Friday?"),
		realtimetest.Call("free_tables", `{"Day":"Friday"}`),
		realtimetest.Say("Yes, two."),
		realtimetest.HangUp(),
	)
	s, err := realtime.Connect(context.Background(), waiter, model)
	if err != nil {
		fmt.Println(err)
		return
	}
	defer s.Close()
	go io.Copy(io.Discard, s) // the speaker
	for ev := range s.Events() {
		switch ev := ev.(type) {
		case *realtime.Heard:
			fmt.Println("you:", ev.Text)
		case *agent.ToolFinished:
			fmt.Println("tool:", ev.Result.Text)
		case *realtime.Said:
			fmt.Println("waiter:", ev.Text)
		}
	}
	// Output:
	// you: Is there a table on Friday?
	// tool: 2
	// waiter: Yes, two.
}
