package llm_test

import (
	"runtime"
	"strings"
	"testing"

	"github.com/ventrion/dachs/llm"
)

// Long arguments that arrive in tiny pieces must not be copied for each of them.
func TestManyDeltas(t *testing.T) {
	const pieces, piece = 40_000, "12345678"
	want := strings.Repeat(piece, pieces)
	var p llm.Partial
	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	a := llm.NewAssembler(func(ev llm.StreamEvent, _ error) bool { p.Add(ev); return true })
	for range pieces {
		a.ToolCall("call", "write", "1", piece)
	}
	early := p.Response().Parts[0].(*llm.ToolCallPart).Args
	a.Text("text", "a")
	a.Update("text", nil, func(p llm.ResponsePart) { p.(*llm.TextPart).Text = "b" })
	a.Text("text", "c")
	runtime.ReadMemStats(&after)
	if early != want {
		t.Error("the partial response has other arguments")
	}
	if got := a.Response.Parts[0].(*llm.ToolCallPart).Args; got != want {
		t.Error("the response has other arguments")
	}
	if got := a.Response.Parts[1].(*llm.TextPart).Text; got != "bc" {
		t.Errorf("after a change of the text: %q", got)
	}
	if mb := (after.TotalAlloc - before.TotalAlloc) >> 20; mb > 100 {
		t.Errorf("%d MB were allocated for %d kB", mb, len(want)>>10)
	}
	a.Finish()
	p.Add(&llm.PartStart{Index: 2, Part: &llm.TextPart{}}) // another response after it
	p.Add(&llm.PartDelta{Index: 2, Text: "x"})
	if got := p.Response().Parts[2].(*llm.TextPart).Text; got != "x" {
		t.Errorf("%q", got)
	}
}
