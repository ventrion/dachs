package decision

import (
	"errors"
	"reflect"
	"slices"
	"strings"
	"testing"

	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/jsonschema"
	"github.com/ventrion/dachs/llm"
)

// output is a prompt with a single output.
func output(schema string) *llm.Prompt {
	return &llm.Prompt{
		Messages: llm.History{llm.UserText("I was charged twice!")}, NeedsTool: true,
		Tools: []llm.ToolSpec{{Name: outputName, Description: stockPurpose, Parameters: jsonschema.MustParse(schema), Output: true}},
	}
}

// questions returns the questions of a request as JSON.
func questions(r *Request) map[string]string {
	list := map[string]string{}
	for _, q := range r.Questions {
		list[q.Name] = strings.TrimPrefix(reflect.TypeOf(q.Question).String(), "decision.") + string(jsonx.MustMarshal(q.Question))
	}
	return list
}

func TestFields(t *testing.T) {
	for _, test := range []struct {
		name    string
		schema  string
		answers map[string]Answer
		want    string   // the arguments
		asked   []string // the names of the questions
	}{
		{"boolean", `{"type":"object","properties":{"a":{"type":"boolean"},"b":{"type":"boolean"}},"required":["a","b"]}`,
			map[string]Answer{"a": yes(0.5), "b": yes(0.49)}, `{"a":true,"b":false}`, []string{"a", "b"}},
		{"enum", `{"type":"object","properties":{"a":{"enum":["x","y"]},"b":{"enum":[1,2.5]},"c":{"type":["string","null"],"enum":["x",null]}},"required":["a","b","c"]}`,
			map[string]Answer{"a": chosen("y", 0.9), "b": chosen("2.5", 0.9), "c": chosen("none", 0.9)}, `{"a":"y","b":2.5,"c":null}`, []string{"a", "b", "c"}},
		{"numbers and texts", `{"type":"object","properties":{"a":{"enum":["1",1,"none",null]}},"required":["a"]}`,
			map[string]Answer{"a": chosen("1 (number)", 0.9)}, `{"a":1}`, []string{"a"}},
		{"none is an option", `{"type":"object","properties":{"a":{"anyOf":[{"enum":["x","none"]},{"type":"null"}]}},"required":["a"]}`,
			map[string]Answer{"a": chosen("none", 0.9)}, `{"a":"none"}`, []string{"a"}},
		{"none", `{"type":"object","properties":{"a":{"anyOf":[{"enum":["x","none"]},{"type":"null"}]}},"required":["a"]}`,
			map[string]Answer{"a": chosen("none_", 0.9)}, `{"a":null}`, []string{"a"}},
		{"optional", `{"type":"object","properties":{"a":{"enum":["x","y"]},"b":{"enum":["x","y"],"default":"y"},"c":{"enum":["x","y",null],"default":"y"},"d":{"type":"boolean"}}}`,
			map[string]Answer{"a": chosen("none", 0.9), "b": chosen("x", 0.9), "c": chosen("none", 0.9), "d": yes(0.1)}, `{"b":"x","d":false}`, []string{"a", "b", "c", "d"}},
		{"descriptions", `{"type":"object","properties":{"a":{"oneOf":[{"const":"x","description":"An x"},{"enum":["y"],"title":"A y"},{"type":"null"}]}},"required":["a"]}`,
			map[string]Answer{"a": chosen("y", 0.9)}, `{"a":"y"}`, []string{"a"}},
		{"described boolean", `{"type":"object","properties":{"a":{"type":"boolean","oneOf":[{"const":false,"description":"no"},{"const":true,"description":"yes"}]}},"required":["a"]}`,
			map[string]Answer{"a": yes(0.9)}, `{"a":true}`, []string{"a"}},
		{"probability", `{"type":"object","properties":{"a":{"type":"number","minimum":0,"maximum":100}},"required":["a"]}`,
			map[string]Answer{"a": yes(0.25)}, `{"a":25}`, []string{"a"}},
		{"rubric", `{"type":"object","properties":{"a":{"oneOf":[{"const":3,"description":"high"},{"const":1,"description":"low"},{"const":2,"description":"middle"}]}},"required":["a"]}`,
			map[string]Answer{"a": level(1.5, 0, 0.5, 0.5)}, `{"a":3}`, []string{"a"}},
		{"gaps are no rubric", `{"type":"object","properties":{"a":{"oneOf":[{"const":1,"description":"low"},{"const":3,"description":"high"}]}},"required":["a"]}`,
			map[string]Answer{"a": chosen("3", 0.9)}, `{"a":3}`, []string{"a"}},
		{"long rubric", `{"type":"object","properties":{"a":{"oneOf":[{"const":1,"description":"a"},{"const":2,"description":"b"},{"const":3,"description":"c"},{"const":4,"description":"d"}]}},"required":["a"]}`,
			map[string]Answer{"a": chosen("4", 0.9)}, `{"a":4}`, []string{"a"}},
		{"list", `{"type":"object","properties":{"a":{"type":"array","items":{"enum":["x","y","z"]}},"b":{"type":"array","items":{"enum":[1,2]}}},"required":["a","b"]}`,
			map[string]Answer{"a.x": yes(0.9), "a.z": yes(0.6)}, `{"a":["x","z"],"b":[]}`, []string{"a.x", "a.y", "a.z", "b.1", "b.2"}},
		{"map", `{"type":"object","properties":{"a":{"type":"object","propertyNames":{"enum":["x","y"]},"additionalProperties":{"type":"boolean"}}},"required":["a"]}`,
			map[string]Answer{"a.y": yes(0.9)}, `{"a":{"x":false,"y":true}}`, []string{"a.x", "a.y"}},
		{"only a map", `{"type":"object","propertyNames":{"enum":["x","y"]},"additionalProperties":{"type":"boolean"}}`,
			map[string]Answer{"y": yes(0.9)}, `{"x":false,"y":true}`, []string{"x", "y"}},
		{"nested", `{"type":"object","properties":{"a":{"$ref":"#/$defs/A"},"a.b":{"type":"boolean"}},"required":["a","a.b"],"$defs":{"A":{"type":"object","properties":{"b":{"type":"boolean"}},"required":["b"]}}}`,
			map[string]Answer{"a.b": yes(0.9), "a.b_": yes(0.1)}, `{"a":{"b":true},"a.b":false}`, []string{"a.b", "a.b_"}},
		{"constants", `{"type":"object","properties":{"a":{"const":"x"},"b":{"enum":[7]},"c":{"type":"boolean"},"d":{"type":"object","additionalProperties":false},"e":{"const":"x"},"f":{"anyOf":[{"const":"x"},{"type":"null"}]}},"required":["a","b","c","d","f"]}`,
			map[string]Answer{"f": chosen("x", 0.9)}, `{"a":"x","b":7,"c":false,"d":{},"e":"x","f":"x"}`, []string{"c", "f"}},
		{"left out", `{"type":"object","properties":{
			"a":{"type":"boolean"},
			"b":{"type":"string"},
			"c":{"type":"object","properties":{"x":{"type":"boolean"},"y":{"type":"string"}},"required":["x","y"]},
			"d":{"type":"object","properties":{"x":{"type":"string"}}},
			"e":{"type":"string","default":"en"},
			"f":{"type":"array","items":{"type":"string"}},
			"c.x":{"type":"boolean"}},"required":["a","e"]}`,
			nil, `{"a":false,"c.x":false}`, []string{"a", "c.x"}},
		{"wrapped once more", `{"type":"object","properties":{"a":{"description":"Which?","allOf":[{"title":"A","enum":["x","y"]}]}},"required":["a"]}`,
			nil, `{"a":"x"}`, []string{"a"}},
	} {
		t.Run(test.name, func(t *testing.T) {
			d := &script{answers: test.answers}
			m := &Model{Decider: d, Limits: Limits{Levels: 3}}
			r, err := m.Generate(t.Context(), output(test.schema))
			if err != nil {
				t.Fatal(err)
			}
			if got := r.Parts[0].(*llm.ToolCallPart).Args; got != test.want {
				t.Errorf("got  %s\nwant %s", got, test.want)
			}
			var asked []string
			for _, q := range d.requests[0].Questions {
				asked = append(asked, q.Name)
			}
			if !slices.Equal(asked, test.asked) {
				t.Errorf("asked %q, want %q", asked, test.asked)
			}
		})
	}
}

func TestFieldsThatCannotBeAsked(t *testing.T) {
	for name, test := range map[string]struct{ schema, want string }{
		"text":            {`{"type":"string"}`, "a: a decision model cannot make up a value of type string"},
		"anything":        {`{}`, "of type any"},
		"integer":         {`{"type":"integer","minimum":0,"maximum":5}`, "of type integer"},
		"no maximum":      {`{"type":"number","minimum":0}`, "of type number"},
		"steps":           {`{"type":"number","minimum":0,"maximum":1,"multipleOf":0.1}`, "of type number"},
		"null boolean":    {`{"type":["boolean","null"]}`, "only a choice can be null"},
		"list of text":    {`{"type":"array","items":{"type":"string"}}`, "if its items are an enum"},
		"list of objects": {`{"type":"array","items":{"enum":[{"x":1}]}}`, "texts or numbers"},
		"mixed":           {`{"enum":[true,"x"]}`, "texts or numbers"},
		"empty text":      {`{"enum":["","x"]}`, "empty text"},
		"many options":    {`{"enum":["1","2","3","4","5"]}`, "at most 4"},
		"free names":      {`{"type":"object","propertyNames":{"type":"string"},"additionalProperties":{"type":"boolean"}}`, "if its names are an enum"},
		"map to text":     {`{"type":"object","propertyNames":{"enum":["x"]},"additionalProperties":{"type":"string"}}`, "of type object"},
		"nested":          {`{"type":"object","properties":{"b":{"type":"string"}},"required":["b"]}`, "a.b: "},
		"union":           {`{"anyOf":[{"type":"string"},{"type":"integer"}]}`, "of type any"},
		"many questions":  {`{"type":"array","items":{"enum":["1","2","3"]}}`, "it takes 3 questions"},
	} {
		t.Run(name, func(t *testing.T) {
			d := &script{}
			m := &Model{Decider: d, Limits: Limits{Options: 4, Questions: 2}}
			_, err := m.Generate(t.Context(), output(`{"type":"object","properties":{"a":`+test.schema+`},"required":["a"]}`))
			if !errors.Is(err, llm.ErrUnsupported) || !strings.Contains(err.Error(), test.want) {
				t.Errorf("got %v, want %q", err, test.want)
			}
			if len(d.requests) > 0 {
				t.Error("a request was made")
			}
		})
	}
}

func TestQuestions(t *testing.T) {
	d := &script{}
	p := output(`{"type":"object","properties":{
		"urgent":{"type":"boolean","description":"Is it urgent?","oneOf":[{"const":true,"description":"Within the hour"},{"const":false,"description":""}]},
		"team":{"type":["string","null"],"oneOf":[{"const":"billing","description":"Money"},{"const":"sales"},{"type":"null","description":"Nobody"}]},
		"customer":{"type":"object","description":"About the customer.","properties":{
			"mood":{"type":"object","description":"How they feel.","properties":{"anger":{"oneOf":[{"const":0,"description":"calm"},{"const":1,"description":"angry"}]}},"required":["anger"]}
		},"required":["mood"]},
		"areas":{"type":"array","description":"What is it about?","items":{"oneOf":[{"const":"bug","description":"Broken"},{"const":"other"}]}}
	},"required":["urgent","team","customer","areas"]}`)
	p.Tools[0].Description = "Triage a ticket."
	p.Instructions = []llm.Instruction{{Text: "You sort mail."}}
	if _, err := (&Model{Decider: d}).Generate(t.Context(), p); err != nil {
		t.Fatal(err)
	}
	const shared = `"Context":[{"Name":"background","Text":"You sort mail."},{"Name":"goal","Text":"Triage a ticket."},`
	want := map[string]string{
		"urgent":              `YesNo{"Text":"Is it urgent?","Yes":"Within the hour","No":"",` + shared + `{"Name":"field","Text":"urgent"}]}`,
		"team":                `Choice{"Text":"","Options":[{"Name":"billing","Description":"Money"},{"Name":"sales","Description":""},{"Name":"none","Description":"Nobody"}],` + shared + `{"Name":"field","Text":"team"}]}`,
		"customer.mood.anger": `Score{"Text":"","Levels":["calm","angry"],` + shared + `{"Name":"context","Text":"customer: About the customer.\ncustomer.mood: How they feel."},{"Name":"field","Text":"customer.mood.anger"}]}`,
		"areas.bug":           `YesNo{"Text":"What is it about?","Yes":"","No":"",` + shared + `{"Name":"field","Text":"areas"},{"Name":"option","Text":"bug: Broken"}]}`,
		"areas.other":         `YesNo{"Text":"What is it about?","Yes":"","No":"",` + shared + `{"Name":"field","Text":"areas"},{"Name":"option","Text":"other"}]}`,
	}
	for name, got := range questions(d.requests[0]) {
		if got != want[name] {
			t.Errorf("%s:\ngot  %s\nwant %s", name, got, want[name])
		}
	}
	if n := len(d.requests[0].Questions); n != len(want) {
		t.Errorf("asked %d questions", n)
	}
}

func TestInstructionsAreTheQuestion(t *testing.T) {
	const bare = `{"type":"object","properties":{"result":{"type":"boolean"}},"required":["result"]}`
	d := &script{answers: map[string]Answer{"result": yes(0.75)}}
	p := output(bare)
	p.Instructions = []llm.Instruction{{Text: "Is this a complaint?"}}
	r, err := (&Model{Decider: d}).Generate(t.Context(), p)
	if err != nil {
		t.Fatal(err)
	}
	if got, want := questions(d.requests[0])["result"], `YesNo{"Text":"Is this a complaint?","Yes":"","No":"","Context":[]}`; got != want {
		t.Errorf("got  %s\nwant %s", got, want)
	}
	if !reflect.DeepEqual(r.Certainty, &llm.Certainty{Fields: map[string]map[string]float64{"result": {"true": 0.75, "false": 0.25}}}) {
		t.Errorf("got %+v", r.Certainty)
	}

	for _, schema := range []string{
		bare,
		`{"type":"object","properties":{"result":{"enum":[true,false]}},"required":["result"]}`,
		`{"type":"object","properties":{"result":{"type":"number","minimum":0,"maximum":1}},"required":["result"]}`,
	} {
		if _, err := (&Model{Decider: d}).Generate(t.Context(), output(schema)); !errors.Is(err, llm.ErrUnsupported) || !strings.Contains(err.Error(), "nothing to ask") {
			t.Errorf("%s without instructions: %v", schema, err)
		}
	}
}

func TestCertainty(t *testing.T) {
	d := &script{answers: map[string]Answer{
		"team": chosen("sales", 0.75), "level": level(1, 0.25, 0.5, 0.25), "areas.bug": yes(0.75), "share": yes(0.25),
	}}
	r, err := (&Model{Decider: d}).Generate(t.Context(), output(`{"type":"object","properties":{
		"team":{"enum":["sales","billing"]},
		"level":{"oneOf":[{"const":1,"description":"a"},{"const":2,"description":"b"},{"const":3,"description":"c"}]},
		"areas":{"type":"array","items":{"enum":["bug"]}},
		"share":{"type":"number","minimum":0,"maximum":10}
	},"required":["team","level","areas","share"]}`))
	if err != nil {
		t.Fatal(err)
	}
	want := map[string]map[string]float64{
		"team": {"sales": 0.75, "billing": 0.25}, "level": {"1": 0.25, "2": 0.5, "3": 0.25},
		"areas.bug": {"true": 0.75, "false": 0.25}, "share": {"true": 0.25, "false": 0.75},
	}
	if !reflect.DeepEqual(r.Certainty.Fields, want) || r.Certainty.Tools != nil {
		t.Errorf("got %+v", r.Certainty)
	}
	if got := r.Parts[0].(*llm.ToolCallPart).Args; got != `{"areas":["bug"],"level":2,"share":2.5,"team":"sales"}` {
		t.Errorf("got %s", got)
	}
}
