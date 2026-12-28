package codemode_test

import (
	"context"
	"encoding/json/v2"
	"fmt"
	"strings"
	"sync"
	"testing"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/kit/codemode"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
)

// shop has the tools that the tests use.
type shop struct {
	mu  sync.Mutex
	log []string
}

func (s *shop) did(format string, args ...any) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.log = append(s.log, fmt.Sprintf(format, args...))
}

func (s *shop) all() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return strings.Join(s.log, " ")
}

type order struct {
	ID    int     `json:"id"`
	Total float64 `json:"total"`
	Note  string  `json:"note,omitzero"`
}

type orderArgs struct {
	ID int `json:"id" description:"The number of the order"`
}

func (s *shop) order(_ context.Context, in orderArgs) (order, error) {
	s.did("order(%d)", in.ID)
	if in.ID >= 900 {
		return order{}, llm.Failf("There is no order %d.", in.ID)
	}
	return order{ID: in.ID, Total: float64(in.ID) * 1.5}, nil
}

type listArgs struct {
	Customer string  `json:"customer"`
	Limit    int     `json:"limit,omitzero" default:"3"`
	Status   *string `json:"status,omitzero" enum:"open,closed"`
}

func (s *shop) list(_ context.Context, in listArgs) ([]int, error) {
	s.did("list(%s,%d)", in.Customer, in.Limit)
	var ids []int
	for i := range in.Limit {
		ids = append(ids, i+1)
	}
	return ids, nil
}

func (s *shop) refund(_ context.Context, in orderArgs) (string, error) {
	s.did("refund(%d)", in.ID)
	return fmt.Sprintf("refunded %d", in.ID), nil
}

func (s *shop) tools(refund ...tool.Option) tool.Set {
	return tool.Join(
		tool.New("order", "Returns an order.", s.order),
		tool.New("list-orders", "Lists the orders of a customer.\nNewest first.", s.list),
		tool.New("refund", "Pays an order back.", s.refund, refund...),
	)
}

func quote(v any) string {
	b, err := json.Marshal(v)
	if err != nil {
		panic(err)
	}
	return string(b)
}

func program(code string) agenttest.Step {
	return agenttest.Call("run_code", quote(map[string]string{"code": code}))
}

// answers returns what the model was told about its calls, in order.
func answers(h llm.History) (list []*llm.ToolResultPart) {
	for _, m := range h {
		if r, ok := m.(*llm.Request); ok {
			for _, p := range r.Parts {
				if res, ok := p.(*llm.ToolResultPart); ok {
					list = append(list, res)
				}
			}
		}
	}
	return list
}

// try runs a program in an agent and returns what the model gets to read.
func try(t *testing.T, code string, c codemode.Config, opts ...agent.Option) *llm.ToolResultPart {
	t.Helper()
	m := agenttest.Script(program(code), agenttest.Text("ok"))
	a, err := agent.New[string](m, append(opts, codemode.Tools(c))...)
	if err != nil {
		t.Fatal(err)
	}
	res, err := a.Run(t.Context(), "Go.")
	if err != nil {
		t.Fatalf("%s\n%v", code, err)
	}
	return answers(res.Messages())[0]
}

func TestPrograms(t *testing.T) {
	for _, c := range []struct{ name, code, want string }{
		{"value of the last line", "1 + 2", "3"},
		{"text", `"a" + "b"`, "ab"},
		{"data", `{"a": [1, 2.5, None, True, (1, "x")], 2: set([1])}`, `{"a":[1,2.5,null,true,[1,"x"]],"2":[1]}`},
		{"several values", "1, 2", "[1,2]"},
		{"variable result", "result = 5\nx = 6", "5"},
		{"the last line counts more", "result = 5\n7", "7"},
		{"clear", "d = {1: 2}\ne = d\nd.clear()\nd[3] = 4\ns = set([1])\ns.clear()\ns.add(5)\n[e, s, -3, -len(d), ~1]", `[{"3":4},[5],-3,-1,-2]`},
		{"clear while in use", "d = {1: 2}\ndef f():\n  for k in d:\n    d.clear()\nattempt(f)[1]", "cannot delete from hash table during iteration"},
		{"long error", "len(attempt(fail, 'a' * 20000)[1]) < 10100", "true"},
		{"print", "print('a', 1, [2])\nprint('b', end='')\nprint('c', 'd', sep='-')", "a 1 [2]\nbc-d"},
		{"print and value", "print('a')\n1", "a\nResult: 1"},
		{"nothing", "x = 1", "The program is done. It has printed nothing, and its last line has no value."},
		{"no value", "None", "The program is done. It has printed nothing, and its last line has no value."},
		{"a function is not data", "[len]", "[<built-in function len>]"},
		{"call", "order(id=3)", `{"id":3,"total":4.5}`},
		{"call without name", "order(3)['total']", "4.5"},
		{"default", "list_orders('c')", "[1,2,3]"},
		{"None leaves out", "list_orders('c', limit=1, status=None)", "[1]"},
		{"dict as arguments", `list_orders(**{"customer": "c", "limit": 2})`, "[1,2]"},
		{"whole float for an int", "order(id=6/2)['id']", "3"},
		{"while and reassignment", "x = 0\nwhile x < 5:\n  x += 1\nx", "5"},
		{"recursion", "def f(n):\n  return 1 if n < 2 else n * f(n - 1)\nf(20)", "2432902008176640000"},
		{"big number", "x = 2\nfor i in range(6):\n  x *= x\nx", "18446744073709551616"},
		{"loop with calls", "t = 0\nfor i in list_orders('c'):\n  t += order(id=i)['total']\nt", "9"},
		{"parallel", "parallel(lambda i: order(id=i)['total'], [2, 1])", "[3,1.5]"},
		{"parallel functions", "parallel([lambda: order(id=1)['id'], lambda: list_orders('c', limit=1)])", "[1,[1]]"},
		{"lambdas keep their variables", "parallel([lambda: order(id=i)['id'] for i in [1, 2] if i])", "[1,2]"},
		{"lambdas in nested loops", "[f() for f in [lambda: (a, b, c) for a in [1, 2] for (b, c) in [(3, 4)]]]", "[[1,3,4],[2,3,4]]"},
		{"parallel in parallel", "parallel(lambda n: sum(parallel(lambda i: order(id=i)['id'], range(n))), [1, 3])", "[0,3]"},
		{"parallel without calls", "parallel(lambda x: x * 2, range(3))", "[0,2,4]"},
		{"nothing to do", "parallel(order, [])", "[]"},
		{"attempt", "v, err = attempt(order, id=901)\n[v, err]", `[null,"order: There is no order 901."]`},
		{"attempt that succeeds", "v, err = attempt(order, 2)\n[v['id'], err]", "[2,null]"},
		{"attempt of a function", "def f(d):\n  return d['x']\nattempt(f, {})[1]", `key "x" not in dict`},
		{"attempt in parallel", "[e for v, e in parallel(lambda i: attempt(order, id=i), [1, 901]) if e]", `["order: There is no order 901."]`},
		{"sum and round", "[sum([1, 2.5]), sum([[1], [2]], []), round(2.675, 2), round(2.5), round(3), round(1234.5, -2)]", "[3.5,[1,2],2.67,2,3,1200]"},
		{"json", `x = json.loads('{"a": [1, 2]}')` + "\n[x['a'], json.dumps(x), json.loads(x)]", `[[1,2],"{\"a\":[1,2]}",{"a":[1,2]}]`},
		{"math", "[math.sqrt(16), math.pi > 3]", "[4,true]"},
		{"sorted", "sorted([1, 3, 2], key=lambda x: -x)", "[3,2,1]"},
		{"max with key", "max(['a', 'ccc', 'bb'], key=len)", "ccc"},
		{"change in place", "a = [1]\nb = a\nb += [2]\nb += a\nd = {'x': 1}\nd['x'] += 1\nd['l'] = a\nd['l'] += [3]\nd['l'][-1] *= 2\ne = d\ne |= {'y': 3}\n[a, d]", `[[1,2,1,2,6],{"x":2,"l":[1,2,1,2,6],"y":3}]`},
		{"assignment to several", "a, (b, c) = 1, [2, 3]\nd = {}\nd['k'], x = 5, 6\n[a, b, c, d, x]", `[1,2,3,{"k":5},6]`},
		{"operators", "[7 // 2, 7 % 3, 6 / 4, 1 | 2, 3 & 1, 3 ^ 1, 1 << 4, 16 >> 2, -5, not 1, 'a' in 'abc', 2 not in [1], 1 <= 2, 'x' if 1 else 'y', 1 in range(3), {'a': 1} | {'b': 2}]",
			`[3,1,1.5,3,1,2,16,4,-5,false,true,true,true,"x",true,{"a":1,"b":2}]`},
		{"slices", "x = [1, 2, 3, 4]\n[x[1:], x[:2], x[::2], 'hello'[1:3], x[-1]]", `[[2,3,4],[1,2],[1,3],"el",4]`},
		{"strings", `["%s-%d" % ("a", 5), "{} {x}".format(1, x=2), "a,b".split(","), "-".join(["a", "b"]), "aXa".replace("a", "bb"), "Ab".upper()]`, `["a-5","1 2",["a","b"],"a-b","bbXbb","AB"]`},
		{"comprehensions", "[{k: v for k, v in [('a', 1), ('b', 2)] if v > 1}, [x * y for x in [1, 2] for y in [3, 4] if x != y]]", `[{"b":2},[3,4,6,8]]`},
		{"half a character", `"é"[:1]`, "\uFFFD"},
		{"parameters", "def f(a, b=2, *args, **kw):\n  return [a, b, args, kw]\nf(1, 3, 4, c=5)", `[1,3,[4],{"c":5}]`},
		{"help for a function", "help(order)", "order(id: int) -> {id: int, total: float, note?: str}\n    Returns an order.\n    id: The number of the order\n"},
		{"help for words", "help('newest customer')", "list_orders(customer: str, limit: int = 3, status: \"open\" | \"closed\" = None) -> list[int]\n    Lists the orders of a customer.\n    Newest first.\n"},
		{"help", "help()", "order(id: int) -> {id: int, total: float, note?: str}\nlist_orders(customer: str, limit: int = 3, status: \"open\" | \"closed\" = None) -> list[int]\nrefund(id: int) -> str\n"},
		{"no help", "help('zebra')", "No function matches. help() lists all of them."},
	} {
		t.Run(c.name, func(t *testing.T) {
			s := &shop{}
			got := try(t, c.code, codemode.Config{}, agent.Tools(s.tools()))
			if got.Text != c.want || got.Outcome != llm.Succeeded {
				t.Errorf("%s:\n%s\nwant\n%s", got.Outcome, got.Text, c.want)
			}
		})
	}
}
