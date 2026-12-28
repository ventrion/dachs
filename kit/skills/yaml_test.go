package skills

import (
	"errors"
	"reflect"
	"strings"
	"testing"
)

func TestFrontMatter(t *testing.T) {
	known := []string{"a", "b", "c-d"}
	for _, c := range []struct {
		name, in string
		want     map[string]any
		err      string
	}{
		{name: "plain", in: "a: Fills in forms # quickly\nb: x:y#z", want: map[string]any{"a": "Fills in forms", "b": "x:y#z"}},
		{name: "keys", in: "A: 1\nC_d: 2", want: map[string]any{"a": "1", "c-d": "2"}},
		{name: "empty", in: "a:\n\n# comment\nb: # nothing", want: map[string]any{"a": "", "b": ""}},
		{name: "several lines", in: "a: one\n  two\n\n  three\nb:\n  four\n  five", want: map[string]any{"a": "one two\nthree", "b": "four five"}},
		{name: "literal", in: "a: |\n  one: 1\n    # two\n\n  three\nb: |-\n  x", want: map[string]any{"a": "one: 1\n  # two\n\nthree", "b": "x"}},
		{name: "folded", in: "a: >- # comment\n  one\n  two\n\n  three\n   - four\n  five", want: map[string]any{"a": "one two\nthree\n - four\nfive"}},
		{name: "double quotes", in: `a: "x: \"y\" \\ \/ \u00e4\n" # comment` + "\nb: \"one\n  two\n\n  three\"", want: map[string]any{"a": "x: \"y\" \\ / ä\n", "b": "one two\nthree"}},
		{name: "single quotes", in: `a: 'it''s: \n'`, want: map[string]any{"a": `it's: \n`}},
		{name: "list", in: "a:\n  - one\n  # comment\n  - 'two: 2'\n  -\nb:\n- three", want: map[string]any{"a": []string{"one", "two: 2"}, "b": []string{"three"}}},
		{name: "list in brackets", in: "a: [one, \"two, 2\",\n  three ] # comment\nb: []", want: map[string]any{"a": []string{"one", "two, 2", "three"}, "b": []string{}}},
		{name: "mapping", in: "a:\n  author: Ann\n\n  version: \"1.0\"\n  key:", want: map[string]any{"a": map[string]string{"author": "Ann", "version": "1.0", "key": ""}}},
		{name: "unknown keys", in: "hooks:\n  x:\n    - {y: &z}\nother: *z\na: 1", want: map[string]any{"a": "1"}},

		{name: "colon", in: "b: 1\na: Use it: often", err: "line 3: put quotes around the value, because it contains a colon"},
		{name: "colon in the next line", in: "a: one\n  two: three", err: "line 3: put quotes"},
		{name: "anchor", in: "a: &x 1", err: `line 2: put quotes around a value that begins with "&"`},
		{name: "braces", in: "a: {b: c}", err: "line 2: put quotes"},
		{name: "pipe", in: "a: |x", err: `line 2: put quotes around a value that begins with "|"`},
		{name: "twice", in: "a: 1\na: 2", err: "line 3: a is given twice, first in line 2"},
		{name: "not a key", in: "a: 1\nhello", err: "line 3: expected a key and a value"},
		{name: "no space", in: "a:1", err: "line 2: expected a key and a value"},
		{name: "indented", in: "  a: 1", err: "line 2: expected a key"},
		{name: "tab", in: "a:\n\t- x", err: "line 3: indent with spaces instead of tabs"},
		{name: "unclosed quote", in: "a: \"x", err: `line 2: the closing " is missing`},
		{name: "after the quote", in: "a: \"x\" y", err: "line 2: unexpected text after the value: y"},
		{name: "escape", in: `a: "C:\dir"`, err: `line 2: unknown escape`},
		{name: "unclosed list", in: "a: [x, y", err: "line 2: the list needs a ]"},
		{name: "list without comma", in: `a: ["x" "y"]`, err: "line 2: the list needs a ]"},
		{name: "nothing after a comma", in: `a: ["x",`, err: "line 2: the list needs a ]"},
		{name: "quote in a list", in: `a: ["x]`, err: "line 2: the closing"},
		{name: "wrong item", in: "a:\n  - x\n  y", err: "line 4: expected another item"},
		{name: "wrong text in an item", in: "a:\n  - x: y", err: "line 3: put quotes"},
		{name: "levels", in: "a:\n  b: 1\n    c: 2", err: "line 4: only texts are possible"},
		{name: "no key in a mapping", in: "a:\n  b: 1\n  c", err: "line 4: expected a key and a value"},
		{name: "wrong value in a mapping", in: "a:\n  b: [1]", err: "line 3: put quotes"},
		{name: "key twice in a mapping", in: "a:\n  b: 1\n  b: 2", err: "line 4: b is given twice"},
		{name: "less indented", in: "a: |\n    x\n  y", err: "line 4: indent this line"},
	} {
		in := "\ufeff---\n" + c.in + "\n---\n\nText\n---\nmore\n"
		for _, in := range []string{in, strings.ReplaceAll(in, "\n", "\r\n")} {
			fields, text, errs := frontMatter([]byte(in), known)
			if c.err != "" {
				if err := errors.Join(errs...); err == nil || !strings.Contains(err.Error(), c.err) {
					t.Errorf("%s: %v", c.name, err)
				}
				continue
			}
			got := map[string]any{}
			for k, f := range fields {
				got[k] = f.value
			}
			if len(errs) > 0 || !reflect.DeepEqual(got, c.want) || text != "Text\n---\nmore" {
				t.Errorf("%s: %q, %q, %v", c.name, got, text, errs)
			}
		}
	}
	for _, in := range []string{"", "name: x", "---\nname: x", "\n---\n---"} {
		if _, _, errs := frontMatter([]byte(in), known); len(errs) != 1 {
			t.Errorf("%q: %v", in, errs)
		}
	}
}

func FuzzFrontMatter(f *testing.F) {
	f.Add("a: \"x\\u00e4\n b\"\nb: [x, 'y']\nc-d:\n  - z")
	f.Add("a: >\n  x\n\n   y\nb:\n k: v")
	f.Fuzz(func(t *testing.T, in string) {
		frontMatter([]byte("---\n"+in+"\n---\n"), []string{"a", "b", "c-d"})
	})
}
