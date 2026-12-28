package question

import (
	"encoding/json/jsontext"
	"testing"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/kit/ask"
	"github.com/ventrion/dachs/tool"
)

func Test(t *testing.T) {
	for _, test := range []struct {
		name  string
		call  agent.PendingCall
		known bool
		want  string
	}{
		{"ask_user", agent.PendingCall{CallID: "1", Tool: ask.ToolName, Kind: tool.ForAnswer, Args: jsontext.Value(`{"questions":[
			{"header":"Color","question":"Which color?","options":[{"label":"Red"},{"label":"Blue","description":"like the sky"}]},
			{"header":"Size","question":"Which size?","options":[{"label":"S"},{"label":"L"}]}]}`)},
			true, "Which color?\n- Red\n- Blue: like the sky\n\nWhich size?\n- S\n- L\n"},
		{"a message", agent.PendingCall{Tool: "login", Kind: tool.ForAnswer, Meta: map[string]any{"question": "", "message": "Who are you?"}}, false, "Who are you?\n"},
		{"nothing", agent.PendingCall{Tool: "login", Kind: tool.ForAnswer}, false, "The agent needs an answer.\n"},
	} {
		q, known := From(test.call)
		if got := Text(q); known != test.known || got != test.want {
			t.Errorf("%s: %v, %q, want %q", test.name, known, got, test.want)
		}
	}
}
