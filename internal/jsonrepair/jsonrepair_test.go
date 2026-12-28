package jsonrepair

import (
	"encoding/json/jsontext"
	"strings"
	"testing"
)

func TestRepair(t *testing.T) {
	for in, want := range map[string]string{
		`{"a": 1}`:                                      `{"a": 1}`,
		`{"a": 1,}`:                                     `{"a":1}`,
		`{"a": [1, 2,],}`:                               `{"a":[1,2]}`,
		`{'a': 'it\'s'}`:                                `{"a":"it's"}`,
		`{a: 1, b_c: "x"}`:                              `{"a":1,"b_c":"x"}`,
		`{"a": True, "b": None, "c": undefined}`:        `{"a":true,"b":null,"c":null}`,
		"```json\n{\"a\": 1,}\n```":                     `{"a":1}`,
		"Here you are:\n{\"a\": 1,}\nDone.":             `{"a":1}`,
		`{"a": 1 "b": 2}`:                               ``,
		"{\"a\": 1\n\"b\": 2}":                          `{"a":1,"b":2}`,
		`{"a": "x" "b": "y"}`:                           `{"a":"x","b":"y"}`,
		`{"a": {"b": [1, 2`:                             `{"a":{"b":[1,2]}}`,
		`{"a": [{"b": 1}, {"b": 2]}`:                    `{"a":[{"b":1},{"b":2}]}`,
		`{"a": "cut o`:                                  ``,
		`{"a": "he said "hi" to me"}`:                   `{"a":"he said \"hi\" to me"}`,
		`{"a": "say "yes", they said", "b": 1}`:         `{"a":"say \"yes\", they said","b":1}`,
		`{"a": "x", b: 1}`:                              `{"a":"x","b":1}`,
		`{"a": "x", True: 1}`:                           `{"a":"x","True":1}`,
		"{\"a\": \"two\nlines\t.\"}":                    `{"a":"two\nlines\t."}`,
		`{"re": "\d+\.\w", "dir": "C:\Users"}`:          `{"re":"\\d+\\.\\w","dir":"C:\\Users"}`,
		`{"a": "\u00e4\ud83d\ude00\n\"\\", }`:           `{"a":"ä😀\n\"\\"}`,
		`{"a": "\ud83dx", }`:                            `{"a":"�x"}`,
		`{"a": "\u12", }`:                               `{"a":"\\u12"}`,
		"{\n// one\n\"a\": 1, # two\n/* three */ b: 2}": `{"a":1,"b":2}`,
		`{"a": .5, "b": +3, "c": 4., "d": 1e3,}`:        `{"a":0.5,"b":3,"c":4,"d":1e3}`,
		`{"city": Oslo, "n": 1}`:                        `{"city":"Oslo","n":1}`,
		`[1 , 2 , , 3]`:                                 `[1,2,3]`,
		`{}}`:                                           `{}`,
		`{"a": 1]`:                                      ``,
		``:                                              ``,
		`hello`:                                         ``,
		`{"a"}`:                                         ``,
		`{:1}`:                                          ``,
		`{"a":}`:                                        ``,
		`{"a": x "y"}`:                                  ``,
		"{\"a\": `b`}":                                  `{"a":"b"}`,
		`{"a": 1, "a": 2,}`:                             ``, // which of them is meant?
		`{"a": 1 /* open`:                               `{"a":1}`,
		"{\"a\": 1 // one\n, \"b\": yes # two\n}":       `{"a":1,"b":"yes"}`,
		`{"a": "x" // open`:                             `{"a":"x"}`,
	} {
		got, ok := Repair(in)
		if ok != (want != "") || ok && got != want {
			t.Errorf("%s\n got %s (%v)\nwant %s", in, got, ok, want)
		}
	}
	if _, ok := Repair(strings.Repeat("[", 100_000)); ok {
		t.Error("too deep")
	}
}

func FuzzRepair(f *testing.F) {
	f.Add(`{"a": 'b', c: [1,,2}`)
	f.Add("{\"a\": \"x\\u12\\ud800\" // y\n}")
	f.Fuzz(func(t *testing.T, s string) {
		if out, ok := Repair(s); ok && !jsontext.Value(out).IsValid() {
			t.Errorf("%q: %q", s, out)
		}
	})
}
