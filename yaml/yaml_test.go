package yaml_test

import (
	"fmt"
	"strings"
	"testing"

	"github.com/ventrion/dachs/evals"
	"github.com/ventrion/dachs/spec"
	"github.com/ventrion/dachs/yaml"
)

func TestJSON(t *testing.T) {
	for in, want := range map[string]string{
		"":                                   `null`,
		"# nothing\n":                        `null`,
		"~":                                  `null`,
		"text":                               `"text"`,
		"z: 1\na: 2\nm: 3":                   `{"z":1,"a":2,"m":3}`,
		"[yes, no, true, False, on, null, ]": `["yes","no",true,false,"on",null]`,
		"[1, -2, +3, 0x1F, 0o17, 1_000, 12345678901234567890123]": `[1,-2,3,31,15,1000,12345678901234567890123]`,
		"[1.50, .5, 1e3, 1., 0.1234567890123456789]":              `[1.50,0.5,1e3,1,0.1234567890123456789]`,
		`["1", '2', !!str 3, 1.2.3]`:                              `["1","2","3","1.2.3"]`,
		"when: 2026-12-28\nat: 12:30:45":                          `{"when":"2026-12-28","at":"12:30:45"}`,
		"1: a\ntrue: b\n1.5: c\n~: d":                             `{"1":"a","true":"b","1.5":"c","~":"d"}`,
		"a: |\n  x\n  y\nb: >\n  x\n  y\n":                        `{"a":"x\ny\n","b":"x y\n"}`,
		"a: &x [1, {b: 2}]\nc: *x\nd: *x":                         `{"a":[1,{"b":2}],"c":[1,{"b":2}],"d":[1,{"b":2}]}`,
		"b: &b {x: 1, y: 2}\nc:\n  <<: *b\n  y: 3":                `{"b":{"x":1,"y":2},"c":{"y":3,"x":1}}`,
		"b: &b {x: 1}\nd: &d {x: 2, z: 3}\nc: {<<: [*b, *d]}":     `{"b":{"x":1},"d":{"x":2,"z":3},"c":{"x":1,"z":3}}`,
		"k: &k name\n*k : 1":                                      `{"k":"name","name":1}`,
		"a: \"\\u00e9 \\\"q\\\"\"":                                `{"a":"é \"q\""}`,
		"{}":                                                      `{}`,
		"- - 1\n  - 2\n- []":                                      `[[1,2],[]]`,
	} {
		if got, err := yaml.JSON([]byte(in)); err != nil || string(got) != want {
			t.Errorf("%q:\n got %s, %v\nwant %s", in, got, err, want)
		}
	}
}

func TestMistakes(t *testing.T) {
	bomb := "a0: &a0 [x, x, x, x, x, x, x, x, x, x]\n"
	for i := range 9 {
		bomb += fmt.Sprintf("a%d: &a%[1]d [%s]\n", i+1, strings.Repeat(fmt.Sprintf("*a%d, ", i), 10))
	}
	merges := "m0: &m0 {k: 1}\n"
	for i := range 9 {
		merges += fmt.Sprintf("m%d: &m%[1]d {<<: [%s]}\n", i+1, strings.Repeat(fmt.Sprintf("*m%d, ", i), 10))
	}
	for in, want := range map[string]string{
		"a: 1\nb: 2\na: 3":        `line 3: the key "a" is already in line 1`,
		"a: 1\n---\nb: 2":         "a second document",
		"a: 1\n---\n[":            "line",
		"a: [1":                   "line 1",
		"x: .inf":                 "line 1: JSON has no number for .inf",
		"x: .nan":                 "JSON has no number",
		"? [1, 2]\n: x":           "a key has to be a single value",
		"a: {<<: 1}":              "only a mapping",
		"a: &a\n  b: *a":          "contains itself",
		"a: &a [1, *a]":           "contains itself",
		"a: &a\n  <<: *a\n  b: 1": "too large",
		bomb:                      "too large",
		merges:                    "too large",
		"a: !!int x":              "whole number",
	} {
		if got, err := yaml.JSON([]byte(in)); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%.60q: %.60s, %v; want %s", in, got, err, want)
		}
	}
}

func TestFiles(t *testing.T) {
	data, err := yaml.JSON([]byte(`
# yaml-language-server: $schema=agent.schema.json
model: openai:gpt-5.2
instructions: |
  You help {{.Name}} plan trips.
settings: {max_tokens: 4000}
timeout: 1m30s
use:
  - thinking
  - tool_search: {max: 3}
`))
	if err != nil {
		t.Fatal(err)
	}
	s, err := spec.Parse(data)
	if err != nil || s.Model.Name != "openai:gpt-5.2" || len(s.Use) != 2 || s.Use[1].Name != "tool_search" || s.Settings.MaxTokens != 4000 {
		t.Errorf("%+v %v", s, err)
	}
	data, err = yaml.JSON([]byte(`
name: capitals
cases:
  - name: France
    input: What is the capital of France?
    want: Paris
evaluators:
  - contains: {want: true, fold: true}
  - max_duration: {limit: 5s}
`))
	if err != nil {
		t.Fatal(err)
	}
	set, err := evals.Parse[string, string](data, nil)
	if err != nil || len(set.Cases) != 1 || len(set.Evaluators) != 2 {
		t.Errorf("%+v %v", set, err)
	}
}

func FuzzJSON(f *testing.F) {
	f.Add("a: &a [1, 2]\nb: {<<: {c: *a}}")
	f.Add("- !!float 1\n- !!int 0b11\n- !!bool yes\n- !!binary eA==")
	f.Fuzz(func(t *testing.T, in string) {
		out, err := yaml.JSON([]byte(in))
		if err != nil {
			return
		}
		again, err := yaml.JSON(out)
		if err != nil {
			t.Fatalf("%q became %s, which is not YAML: %v", in, out, err)
		}
		_ = again
	})
}
