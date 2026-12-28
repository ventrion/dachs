package codemode_test

import (
	"context"
	"encoding/json/jsontext"
	"fmt"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/jsonschema"
	"github.com/ventrion/dachs/kit/codemode"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
)

// Programs that try to use up the memory or to take forever, each in a way of
// its own. All of them have to end because of the steps they take. Without the
// guards most would need gigabytes or hours.
func TestHostilePrograms(t *testing.T) {
	const (
		twins  = "x = [1]\nfor i in range(60):\n  x = [x, x]\n" // a small value that is huge when written down
		pairs  = "x = (1,)\nfor i in range(60):\n  x = (x, x)\n"
		number = "x = 3\nfor i in range(14):\n  x = x * x\n"
		same   = "d = {i * 4294967296: 1 for i in range(300)}\n" // all keys have the same hash
	)
	zeros := strings.Repeat("0,", 30000)
	for name, code := range map[string]string{
		"loop":                 "while True:\n  pass",
		"long errors":          "x = 'a' * 100000\nl = []\nwhile True:\n  l.append(attempt(lambda: getattr('', x)))",
		"long key errors":      "x = 'a' * 100000\nl = []\nwhile True:\n  l.append(attempt(lambda: {}[x]))",
		"cleared dict":         "d = {i: i for i in range(8000)}\nwhile True:\n  d.clear()\n  d[1] = 1",
		"cleared set":          "d = set(range(8000))\nwhile True:\n  d.clear()\n  d.add(1)",
		"minus":                "x = 1\nfor i in range(80):\n  x = x << 400\nwhile True:\n  -x",
		"not":                  "x = 1\nfor i in range(80):\n  x = x << 400\nwhile True:\n  ~x",
		"count characters":     "x = 'a' * 2000000\nwhile True:\n  attempt(lambda: ord(x))",
		"read fraction":        "x = '0' * 2000000\nwhile True:\n  float(x)",
		"refused, but looked":  "x = '1' * 2000000\ny = list(range(8000))\nwhile True:\n  attempt(lambda: int(x, y))",
		"loop in attempt":      "def f():\n  while True:\n    pass\nwhile True:\n  attempt(f)",
		"loop in parallel":     "def f(x):\n  while True:\n    pass\nparallel(f, [1, 2])",
		"loop in key":          "def f(x):\n  while True:\n    pass\nsorted([1, 2], key=f)",
		"parallel in a loop":   "while True:\n  parallel(lambda x: 1, range(1000))",
		"string doubles":       "x = 'a'\nwhile True:\n  x += x",
		"string times number":  "'a' * 10000000000",
		"number times list":    "1000000000 * [0]",
		"list doubles":         "x = [1]\nwhile True:\n  x += x",
		"list extends":         "x = [1]\nwhile True:\n  x.extend(x)",
		"element doubles":      "d = {'x': 'a'}\nwhile True:\n  d['x'] += d['x']",
		"list of range":        "list(range(1000000000000))",
		"set of range":         "set(range(1000000000000))",
		"sum of range":         "sum(range(1000000000000))",
		"arguments from range": "max(*range(1000000000000))",
		"comprehension":        "[i for i in range(1000000000000)]",
		"many dicts":           "l = []\nwhile True:\n  l.append({})",
		"large literal":        "while True:\n  [" + zeros + "]",
		"large literal in f":   "f = lambda: [" + zeros + "]\nwhile True:\n  f()",
		"large condition":      "[0 for i in range(1000000000) if [" + zeros + "] == 1]",
		"join":                 "('a' * 100000).join(['', ''] * 10000)",
		"replace":              "x = 'a' * 100000\nx.replace('a', x)",
		"replace nothing":      "x = 'a' * 100000\nx.replace('', x)",
		"format":               "('{0}' * 10000).format('a' * 100000)",
		"percent":              "('%(a)s' * 10000) % {'a': 'a' * 100000}",
		"write":                twins + "str(x)",
		"write with percent":   twins + "'%s' % x",
		"write with format":    twins + "'{}'.format(x)",
		"write as JSON":        twins + "json.dumps(x)",
		"print":                twins + "print(x)",
		"fail":                 twins + "fail(x)",
		"result":               twins + "x",
		"argument":             twins + "anything(v=x)",
		"compare":              twins + "y = [1]\nfor i in range(60):\n  y = [y, y]\nx == y",
		"sort":                 twins + "sorted([x, x])",
		"find":                 twins + "y = [1]\nfor i in range(60):\n  y = [y, y]\nx in [y]",
		"key":                  pairs + "{x: 1}",
		"key in comprehension": pairs + "{k: 1 for k in [x]}",
		"key of set":           pairs + "set([x])",
		"key to look for":      pairs + "x in {1: 2}",
		"key to get":           pairs + "{}.get(x)",
		"key to assign":        pairs + "d = {}\nd[x] = 1",
		"deep nesting":         "x = []\nfor i in range(30000):\n  x = [x]\nstr(x)",
		"circle":               "x = []\nx.append(x)\nstr(x)",
		"number as text":       number + "while True:\n  str(x)",
		"number formatted":     number + "while True:\n  '%d' % x",
		"number divided":       number + "y = x // 7\nwhile True:\n  x // y",
		"large float":          "while True:\n  '%f' % 1e308",
		"text as number":       "x = '9' * 8000\nwhile True:\n  int(x)",
		"JSON":                 "x = '[' + '{},' * 10000 + '1]'\nwhile True:\n  json.loads(x)",
		"insert in front":      "x = [0] * 100000\nwhile True:\n  x.insert(0, 0)",
		"same hash":            "d = {}\nfor i in range(1000000000):\n  d[i * 4294967296] = 1",
		"same hash of floats":  "d = {}\nx = 0.0\nwhile True:\n  x += 0.0000001\n  d[x] = 1",
		"same hash of lambdas": "d = {}\nwhile True:\n  d[lambda: 1] = 1",
		"same hash again":      same + "while True:\n  299 * 4294967296 in d",
		"same hash copied":     same + "while True:\n  dict(d)",
		"same hash joined":     same + "while True:\n  d | d",
		"same hash compared":   same + "e = dict(d)\nwhile True:\n  d == e",
		"arguments by name":    "d = {'a%d' % i: 0 for i in range(1000)}\ndef f(**k):\n  pass\nwhile True:\n  f(**d)",
	} {
		t.Run(name, func(t *testing.T) {
			var before, after runtime.MemStats
			runtime.ReadMemStats(&before)
			got := try(t, code, codemode.Config{Steps: 200_000}, agent.Tools(anything))
			runtime.ReadMemStats(&after)
			if got.Outcome != llm.Retried || !strings.Contains(got.Text, "more than the 200000 steps") || len(got.Text) > 2000 {
				t.Errorf("%s: %.2000s", got.Outcome, got.Text)
			}
			if mb := (after.TotalAlloc - before.TotalAlloc) >> 20; mb > 200 {
				t.Errorf("it has used %d MB", mb)
			}
		})
	}
}

func TestHostileSource(t *testing.T) {
	lines := func(line string) string {
		var b strings.Builder
		for i := range 600 {
			b.WriteString(strings.Repeat(" ", i) + line + "\n")
		}
		return b.String() + strings.Repeat(" ", 600) + "1"
	}
	for name, c := range map[string]struct{ code, want string }{
		"brackets":      {strings.Repeat("(", 100000) + "1" + strings.Repeat(")", 100000), "more than 500 brackets"},
		"signs":         {strings.Repeat("- ", 100000) + "1", "more than 500 brackets or signs"},
		"not":           {strings.Repeat("not ", 60000) + "1", "nest"},
		"calls":         {"len" + strings.Repeat("()", 100000), "more than 2000 parts"},
		"sum":           {strings.Repeat("1+", 100000) + "1", "more than 2000 parts"},
		"long":          {strings.Repeat("x = 1\n", 100000), "The program is too long"},
		"recursion":     {"def f(n):\n  return f(n + 1)\nf(0)", "use a loop instead of recursion"},
		"recursion key": {"def f(n):\n  return sorted([1, 2], key=f)\nf(0)", "use a loop instead of recursion"},
		"tasks":         {"def f(n):\n  return parallel(f, [1, 2])\nf(0)", "more than 1000 things at the same time"},
		"huge number":   {"x = 3\nwhile True:\n  x = x * x", "the number is too large"},
		"huge shift":    {"x = 1\nwhile True:\n  x = x << 500", "the number is too large"},
		"huge text":     {"int('9' * 100000)", "the number is too large"},
		"deep JSON":     {"json.loads('[' * 100000)", "nested more than 200 levels"},
		"inner blocks":  {lines("for i in [1]:"), ""},
	} {
		t.Run(name, func(t *testing.T) {
			if got := try(t, c.code, codemode.Config{}, agent.Tools(anything)); !strings.Contains(got.Text, c.want) || len(got.Text) > 2000 {
				t.Errorf("%s: %.2000s", got.Outcome, got.Text)
			}
		})
	}
}

// What was a large dict once does not have to be cleared as one again and again.
// Without the guard this takes minutes.
func TestClearedTables(t *testing.T) {
	for _, code := range []string{
		"d = {i: i for i in range(50000)}\nwhile True:\n  d.clear()\n  d[1] = 1",
		"d = set(range(50000))\nwhile True:\n  d.clear()\n  d.add(1)",
	} {
		if got := try(t, code, codemode.Config{}, agent.Tools(anything), agent.Timeout(20*time.Second)); !strings.Contains(got.Text, "steps of work") {
			t.Error(got.Text)
		}
	}
}

// Looking for functions takes time as well.
func TestHostileHelp(t *testing.T) {
	var tools tool.List
	wide := jsonschema.Object()
	for i := range 2000 {
		wide.Properties = append(wide.Properties, jsonschema.Prop(fmt.Sprintf("parameter_%d", i), jsonschema.String("")))
	}
	for i := range 100 {
		tools = append(tools, tool.New(fmt.Sprint("find_", i), strings.Repeat("Finds an order of a customer. ", 40), func(context.Context, struct{}) (int, error) { return 0, nil }))
	}
	tools = append(tools, tool.Raw("wide", "", wide, func(context.Context, jsontext.Value) (any, error) { return nil, nil }))
	for _, code := range []string{
		"while True:\n  help()",
		"while True:\n  help('order')",
		"q = ' '.join(['order%d' % i for i in range(1000)])\nwhile True:\n  help(q)",
		"q = ' o' * 100000\nwhile True:\n  help(q)",
		"while True:\n  help(wide)",
		"l = []\nwhile True:\n  l.append(attempt(wide, nope=1))",
	} {
		var before, after runtime.MemStats
		runtime.ReadMemStats(&before)
		got := try(t, code, codemode.Config{Steps: 200_000}, agent.Tools(tools))
		runtime.ReadMemStats(&after)
		if mb := (after.TotalAlloc - before.TotalAlloc) >> 20; mb > 100 || !strings.Contains(got.Text, "more than the 200000 steps") {
			t.Errorf("%s: %d MB, %s", code, mb, got.Text)
		}
	}
}

// Error messages are no way around the limit for output.
func TestLongMessages(t *testing.T) {
	name := "q" + strings.Repeat("0", 50_000)
	for _, code := range []string{
		"fail('a' * 5000000)",
		"print('a' * 5000000)\nfail('a' * 5000000)",
		"{}['a' * 5000000]",
		"getattr('', 'a' * 5000000)",
		"anything(**{'a' * 5000000: 1})",
		name,
		name + " +",
		"def " + name + "():\n  fail('x')\n" + name + "()",
		name + " = lambda: 1\n" + name + "2 = {1: " + name + "}",
		"'a' * 5000000",
	} {
		got := try(t, code, codemode.Config{Output: 1000, Keep: 1000}, agent.Tools(anything))
		if len(got.Text) > 6000 {
			t.Errorf("%.40s: %d bytes", code, len(got.Text))
		}
	}
}

// Operations have a price that fits what they do, even if they look the same.
func TestPrices(t *testing.T) {
	const loop = "\nfor i in range(400):\n  "
	for name, c := range map[string]struct{ cheap, dear string }{
		"dicts":              {"l = []" + loop + "l.append(i)", "l = []" + loop + "l.append([" + strings.Repeat("{}, ", 60) + "])"},
		"digits":             {"x = 7" + loop + "str(x)", "x = 1\nfor i in range(80):\n  x = x << 400" + loop + "str(x)"},
		"large floats":       {"x = [1.5] * 20" + loop + "'%s' % x", "x = [1e300] * 20" + loop + "'%s' % x"},
		"copies":             {"d = {i: 1 for i in range(100)}" + loop + "dict(d)", "d = {i / 1000: 1 for i in range(100)}" + loop + "dict(d)"},
		"unions":             {"d = set(range(50))" + loop + "d | d", "d = set([i / 1000 for i in range(50)])" + loop + "d | d"},
		"arguments":          {"def f(*a):\n  pass\nl = [0] * 10" + loop + "f(*l)", "def f(*a):\n  pass\nl = [0] * 4000" + loop + "f(*l)"},
		"large code":         {"f = lambda: 1" + loop + "f()", "f = lambda: 1 if True else (" + strings.Repeat("1 or ", 1900) + "1)" + loop + "f(); f(); f()"},
		"errors":             {"x = 'a' * 10" + loop + "attempt(lambda: getattr('', x))", "x = 'a' * 20000" + loop + "attempt(lambda: getattr('', x))"},
		"characters":         {"x = 'a' * 10" + loop + "attempt(lambda: ord(x))", "x = 'a' * 100000" + loop + "attempt(lambda: ord(x))"},
		"keys of min":        {"x = [1] * 200" + loop + "min(range(10), key=lambda i: 1)", "x = [1] * 200" + loop + "min(range(10), key=lambda i: x)"},
		"keys of sorted":     {"x = [1] * 6" + loop + "min(range(20), key=lambda i: x)", "x = [1] * 6" + loop + "sorted(range(20), key=lambda i: x)"},
		"fractions in":       {"x = list(range(100))" + loop + "7 in x", "x = list(range(100))" + loop + "5e-324 in x"},
		"fractions min":      {"x = list(range(100))" + loop + "min(x)", "x = [5e-324] + list(range(100))" + loop + "min(x)"},
		"fractions index":    {"x = list(range(100))" + loop + "x.index(99)", "x = [5e-324] + list(range(100))" + loop + "x.index(99)"},
		"dicts in lists":     {"d = {i: 1 for i in range(50)}\nx = [d]" + loop + "x.index(d)", "d = {i / 1000: 1 for i in range(50)}\nx = [d]" + loop + "x.index(d)"},
		"equal keys are one": {"d = {}" + loop + "d[0.5] = i\n  d[0.25] = i\n  d[0.125] = i", "d = {}" + loop + "d[i / 1000] = i\n  d[0.5 + i / 1000] = i\n  d[0.25 + i / 5000] = i"},
	} {
		t.Run(name, func(t *testing.T) {
			conf := codemode.Config{Steps: 200_000}
			if got := try(t, c.cheap+"\n'done'", conf, agent.Tools(anything)); got.Text != "done" {
				t.Error(got.Text)
			}
			if got := try(t, c.dear+"\n'done'", conf, agent.Tools(anything)); !strings.Contains(got.Text, "more than the 200000 steps") {
				t.Error(got.Text)
			}
		})
	}
}
