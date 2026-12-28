package httpx

import (
	"testing"

	"github.com/ventrion/dachs/llm"
)

func TestDescribe(t *testing.T) {
	for body, want := range map[string][2]string{
		`{"error":{"message":"a","code":"b"}}`:        {"a", "b"},
		`{"error":"a"}`:                               {"a", ""},
		`[{"message":"a","type":"b"}]`:                {"a", "b"},
		`{"detail":"a"}`:                              {"a", ""},
		`{"detail":{"message":"a","error_type":"b"}}`: {"a", "b"},
		`{"detail":[{"loc":["body","n",0],"msg":"a"},{"msg":"b"},{"x":1},"c"]}`: {"body.n.0: a; b", ""},
		`{"detail":[]}`: {"", ""},
		`plain`:         {"plain", ""},
		`<html>`:        {"", ""},
	} {
		e := &llm.APIError{Status: 400}
		if Describe(e, []byte(body)); e.Message != want[0] || e.Code != want[1] {
			t.Errorf("%s: %q, %q", body, e.Message, e.Code)
		}
	}
}
