package jsonx

import (
	"encoding/json/jsontext"
	"testing"
)

func TestComplete(t *testing.T) {
	for in, want := range map[string]string{
		``:                           ``,
		`{`:                          `{}`,
		`{"a`:                        `{}`,
		`{"a"`:                       `{}`,
		`{"a":`:                      `{}`,
		`{"a":1`:                     `{}`,
		`{"a":1,`:                    `{"a":1}`,
		`{"a":1,"b":tr`:              `{"a":1}`,
		`{"a":true`:                  `{"a":true}`,
		`{"a":"x`:                    `{"a":"x"}`,
		`{"a":"x\`:                   `{"a":"x"}`,
		`{"a":"x\u00`:                `{"a":"x"}`,
		`{"a":"x\ud83d\ude`:          `{"a":"x"}`,
		`{"a":"x\ud83d\ude00`:        `{"a":"x\ud83d\ude00"}`,
		`{"a":[1,2`:                  `{"a":[1]}`,
		`{"a":[{"b":"c"},{"b`:        `{"a":[{"b":"c"},{}]}`,
		`{"a":{"b":[]}`:              `{"a":{"b":[]}}`,
		`{"a":1} trailing`:           `{"a":1}`,
		`"abc`:                       `"abc"`,
		`["a","b`:                    `["a","b"]`,
		`{"a" : "b" , "c" : [ "d" ]`: `{"a" : "b" , "c" : [ "d" ]}`,
	} {
		if got := Complete(in); got != want {
			t.Errorf("Complete(%q) = %q, want %q", in, got, want)
		}
	}
}

func FuzzComplete(f *testing.F) {
	f.Add(`{"a":[1,-2.5e3,{"b":"\u00e9\ud83d\ude00 x\n"},null,true,[]],"c":{},"d":"é"}`)
	f.Add(`[[["a"]],"\\\""]`)
	f.Fuzz(func(t *testing.T, s string) {
		if !jsontext.Value(s).IsValid() {
			Complete(s) // must not panic
			return
		}
		for i := range len(s) + 1 {
			if got := Complete(s[:i]); got != "" && !jsontext.Value(got).IsValid() {
				t.Fatalf("Complete(%q) = %q, which is not valid", s[:i], got)
			}
		}
	})
}
