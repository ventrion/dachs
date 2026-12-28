package tokens

import (
	"strings"
	"testing"

	"github.com/ventrion/dachs/llm"
)

// The ranges are wide, because this is an estimate; they only catch blunders.
func TestText(t *testing.T) {
	for text, want := range map[string][2]int{
		"": {0, 0},
		"The quick brown fox jumps over the lazy dog, and then it takes a long nap.": {14, 24},
		"func main() { fmt.Println(\"hi\") }":                                        {8, 20},
		"3.14159265358979":                                                           {5, 12},
		"你好，世界。今天天气很好。":                                                              {8, 16},
		strings.Repeat("ab12", 50):                                                   {60, 160},
	} {
		if n := Text(text); n < want[0] || n > want[1] {
			t.Errorf("%q: %d tokens, want %v", text, n, want)
		}
	}
}

func TestMessage(t *testing.T) {
	file := &llm.File{MediaType: "image/png", Data: []byte("x")}
	letters := func(s string) int { return len(s) }
	req := func(p llm.RequestPart) llm.Message { return &llm.Request{Parts: []llm.RequestPart{p}} }
	resp := func(p llm.ResponsePart) llm.Message { return &llm.Response{Parts: []llm.ResponsePart{p}} }
	for i, c := range []struct {
		m    llm.Message
		want int
	}{
		{req(&llm.SystemPart{Text: "12345"}), 17},
		{req(&llm.UserPart{Content: []llm.Content{llm.Text("12345"), file}}), 1617},
		{req(&llm.ToolResultPart{Text: "12345", Files: []*llm.File{file}}), 1617},
		{req(&llm.ToolResultPart{Text: "12345", Stub: "1", Files: []*llm.File{file}}), 13},
		{req(&llm.RetryPart{Text: "12345"}), 17},
		{req(&llm.ContextPart{Text: "12345"}), 17},
		{resp(&llm.TextPart{Text: "12345"}), 9},
		{resp(&llm.ThinkingPart{Text: "12345"}), 9},
		{resp(&llm.ToolCallPart{Args: "12345"}), 17},
		{resp(&llm.ToolCallPart{Args: "12345", Stub: "1"}), 13},
		{resp(&llm.NativeCallPart{Args: "12345"}), 17},
		{resp(&llm.NativeResultPart{Result: "12345"}), 9},
		{resp(&llm.NativeResultPart{Result: 1}), 1604},
		{resp(&llm.FilePart{File: file}), 1604},
		{resp(&llm.SpeechPart{Transcript: "12345"}), 9},
		{resp(&llm.CompactionPart{Summary: "12345", Kept: []*llm.UserPart{{Content: []llm.Content{llm.Text("123")}}}}), 12},
	} {
		if n := Message(c.m, letters); n != c.want {
			t.Errorf("%d: %d, want %d", i, n, c.want)
		}
	}
}
