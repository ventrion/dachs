package main

import (
	"testing"

	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/workspace"
)

func Test(t *testing.T) {
	ws := &workspace.Memory{}
	m := agenttest.Script(agenttest.Call("write_file", `{"path":"a.go","content":"package a\n"}`), agenttest.Text("Done."))
	a, err := newAgent(m, ws)
	if err != nil {
		t.Fatal(err)
	}
	if res, err := a.Run(t.Context(), "Begin a package"); err != nil || res.Output != "Done." {
		t.Fatal(res, err)
	}
	if info, err := ws.Stat(t.Context(), "a.go"); err != nil || info.Size() != 10 {
		t.Error(info, err)
	}
}
