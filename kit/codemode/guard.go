package codemode

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/bits"
	"slices"
	"strings"

	"go.starlark.net/starlark"
	"go.starlark.net/syntax"
)

// The interpreter counts loops and calls, but not what they do: a single
// multiplication can fill the memory, a single comparison can take hours. So
// before a program is compiled, every operation of that kind is replaced by a
// call of one of the functions below. They look at the operands, and let the
// program pay for what is about to happen before it does.
//
// One step stands for a simple operation, for 64 bytes, or for four references
// to values. Whether a program gets through depends on nothing but the program
// and its data, so that it ends the same way when it is repeated.

const (
	maxDepth   = 250     // of calls
	maxIntBits = 1 << 15 // about 10,000 digits
	perTick    = 100     // steps between two looks at the context
)

// meter knows what a program may still do.
type meter struct {
	ctx  context.Context
	left int
	max  int
	// dead is why the program must not go on. No program can handle it.
	dead error

	keys  map[uint32][]starlark.Value // of dicts and sets, by hash; see key
	crowd int                         // the most that share one
}

// stopped is the reason a program was ended for that has to do with itself.
type stopped struct{ reason string }

func (e *stopped) Error() string { return e.reason }

func (m *meter) stop(format string, args ...any) error {
	if m.dead == nil {
		m.dead = &stopped{fmt.Sprintf(format, args...)}
	}
	return m.dead
}

func (m *meter) pay(steps int) error {
	if m.dead != nil {
		return m.dead
	}
	if steps > m.left || steps < 0 {
		m.left = 0
		return m.stop("It takes more than the %d steps of work a program may do. Work with less data, or in several programs.", m.max)
	}
	m.left -= steps
	return nil
}

// tick is called by the interpreter from time to time.
func (m *meter) tick(t *starlark.Thread) {
	if m.dead == nil && m.ctx.Err() != nil {
		m.dead = context.Cause(m.ctx)
	}
	if err := m.pay(perTick); err != nil {
		t.Cancel(err.Error())
		return
	}
	m.wind(t)
}

const stepCost = 10 // of a loop or a call, for the interpreter

func (m *meter) wind(t *starlark.Thread) { t.SetMaxExecutionSteps(t.Steps + perTick*stepCost) }

func intBits(i starlark.Int) int { return i.BigInt().BitLen() }

// flat returns what it takes to go through the elements of v once, without
// looking into them. It gives up above limit.
func flat(v starlark.Value, limit int) int {
	switch v := v.(type) {
	case starlark.String:
		return len(v) / 64
	case starlark.Bytes:
		return len(v) / 16 // their conversion to text is slow
	case starlark.Int:
		if _, small := v.Int64(); small {
			return 0
		}
		n := intBits(v) / 512
		return n + n*n/2 // because of the decimal digits, which take the square of the length
	case starlark.Float:
		if a := math.Abs(float64(v)); a > 1<<53 || a < 1e-20 && a > 0 {
			return 40 // it can have hundreds of digits, one as expensive as the other
		}
		return 0
	case starlark.Sequence:
		return v.Len() / 4
	case starlark.Iterable:
		n := 0
		it := v.Iterate()
		defer it.Done()
		for x := starlark.Value(nil); n <= limit && it.Next(&x); {
			n++
		}
		return n
	}
	return 0
}

// deep returns what it takes to look at everything v consists of, as a
// comparison or the conversion to text does. What is contained twice counts
// twice. It gives up above limit, and for values that are nested too deeply,
// since the conversion to text looks at all outer values for each inner one.
func deep(limit int, values ...starlark.Value) int {
	n := 0
	for level := 0; len(values) > 0; level++ {
		if level > maxNesting {
			return limit + 1
		}
		var inside []starlark.Value
		for _, v := range values {
			n++
			switch v := v.(type) {
			case *starlark.List, starlark.Tuple, *starlark.Set:
				if n += v.(starlark.Sequence).Len() / 4; n <= limit {
					inside = slices.AppendSeq(inside, starlark.Elements(v.(starlark.Iterable)))
				}
			case *starlark.Dict:
				if n += v.Len() / 4; n <= limit {
					for k, x := range v.Entries() {
						inside = append(inside, k, x)
					}
				}
			default:
				n += flat(v, limit)
			}
			if n+len(inside) > limit {
				return limit + 1
			}
		}
		values = inside
	}
	return n
}

// lesser returns what it takes to look at the smaller one of two values, which
// is as far as a comparison gets.
func lesser(x, y starlark.Value, limit int) int {
	for n := 16; ; n *= 4 {
		if a := deep(n, x); a <= n {
			return a
		}
		if b := deep(n, y); b <= n {
			return b
		}
		if n > limit {
			return n
		}
	}
}

// compared returns what it takes to compare n values among each other, beyond
// looking at them: an int and a float are compared as exact fractions, which can
// have a thousand digits. The values are given, or lists of them.
func compared(n int, values ...starlark.Value) int {
	worst := 0
	look := func(v starlark.Value) {
		if f, ok := v.(starlark.Float); ok {
			worst = max(worst, 1+flat(f, 0)/8)
		}
	}
	for _, v := range values {
		look(v)
		switch v := v.(type) {
		case *starlark.List, starlark.Tuple, *starlark.Set, *starlark.Dict:
			for x := range starlark.Elements(v.(starlark.Iterable)) {
				look(x)
			}
		}
	}
	return mul(n, worst)
}

// key lets the program pay for using k as a key of a dict or set. The
// interpreter goes through all keys with the same hash. Most hashes are easy to
// guess: all fractions between 1 and 2 have the same one. So the meter remembers
// what keys there are, and an operation costs as much as there are others.
func (m *meter) key(k starlark.Value) error {
	size := deep(m.left, k)
	if err := m.pay(add(size, 3)); err != nil { // an entry takes much space
		return err
	}
	switch k := k.(type) {
	case starlark.NoneType, starlark.Bool:
		return nil
	case starlark.Int:
		if i, ok := k.Int64(); ok && int64(int32(i)) == i {
			return nil // each has a hash of its own
		}
	case starlark.String:
		if len(k) >= 12 {
			return nil // the hash of long strings cannot be guessed
		}
	}
	hash, err := k.Hash()
	if err != nil {
		return nil // whoever uses the key will find out
	}
	same := m.keys[hash]
	if err := m.pay(over(mul(len(same), size), 2)); err != nil {
		return err
	}
	for _, other := range same {
		if eq, _ := starlark.Equal(k, other); eq {
			return nil
		}
	}
	if m.keys == nil {
		m.keys = map[uint32][]starlark.Value{}
	}
	m.keys[hash] = append(same, k)
	m.crowd = max(m.crowd, len(same))
	return nil
}

// crowded is the price of an operation that looks up many keys that are known.
func (m *meter) crowded(price int) int { return mul(price, 1+m.crowd/2) }

func add(a, b int) int {
	if sum, carry := bits.Add(uint(a), uint(b), 0); carry == 0 && int(sum) >= 0 {
		return int(sum)
	}
	return -1 // more than anybody can pay
}

func mul(a, b int) int {
	if hi, lo := bits.Mul(uint(a), uint(b)); hi == 0 && int(lo) >= 0 {
		return int(lo)
	}
	return -1
}

// over divides a size, which can be more than anybody can pay.
func over(size, by int) int {
	if size < 0 {
		return -1
	}
	return size / by
}

// made lets the program pay for the space of a value that was just made. Its
// elements have been paid for, unless they are tuples that were made with it.
func (m *meter) made(v starlark.Value) error {
	switch v := v.(type) {
	case *starlark.Dict:
		return m.pay(10 + 2*v.Len()) // even an empty one takes 500 bytes
	case *starlark.Set:
		return m.pay(10 + 2*v.Len())
	case *starlark.List:
		if n := v.Len(); n > 0 {
			switch v.Index(0).(type) {
			case starlark.Int, starlark.Float, starlark.Bool, starlark.NoneType:
				return m.pay(1 + n/4)
			case starlark.Tuple:
				return m.pay(1 + 2*n)
			}
			return m.pay(1 + n)
		}
		return m.pay(1)
	case starlark.Tuple:
		return m.pay(1 + len(v))
	case *starlark.Function:
		return m.pay(3)
	}
	if v.Type() == "range" { // which has no elements of its own
		return nil
	}
	return m.pay(flat(v, m.left))
}

// binary does what the operator op does.
func (m *meter) binary(op syntax.Token, x, y starlark.Value) (starlark.Value, error) {
	if op == syntax.IN || op == syntax.NOT_IN {
		switch y.(type) {
		case *starlark.Dict, *starlark.Set:
			if err := m.key(x); err != nil {
				return nil, err
			}
			v, err := starlark.Binary(op, x, y)
			return v, err
		}
	}
	if err := m.pay(m.priceOf(op, x, y)); err != nil {
		return nil, err
	}
	switch op {
	case syntax.EQL, syntax.NEQ, syntax.LT, syntax.LE, syntax.GT, syntax.GE:
		is, err := starlark.Compare(op, x, y)
		return starlark.Bool(is), err
	}
	v, err := starlark.Binary(op, x, y)
	if err != nil {
		return nil, err
	}
	if i, ok := v.(starlark.Int); ok {
		if _, small := i.Int64(); !small && intBits(i) > maxIntBits {
			return nil, fmt.Errorf("the number is too large")
		}
	}
	return v, nil
}

func (m *meter) priceOf(op syntax.Token, x, y starlark.Value) int {
	xi, xInt := x.(starlark.Int)
	yi, yInt := y.(starlark.Int)
	if xInt && yInt {
		_, small := xi.Int64()
		if _, also := yi.Int64(); small && also {
			return 0
		}
		a, b := intBits(xi)/512, intBits(yi)/512
		return 1 + a + b + a*b/4
	}
	switch op {
	case syntax.EQL, syntax.NEQ, syntax.LT, syntax.LE, syntax.GT, syntax.GE:
		price := lesser(x, y, m.left)
		if _, ok := x.(starlark.Iterable); ok { // there may be dicts in it, or fractions
			price = m.crowded(mul(price, 2))
		}
		return price
	case syntax.IN, syntax.NOT_IN:
		switch y.(type) {
		case *starlark.List, starlark.Tuple:
			price := add(flat(y, m.left), flat(x, m.left))
			switch x.(type) {
			case starlark.String, starlark.Bytes, starlark.Bool, starlark.NoneType:
				return price
			case starlark.Int, starlark.Float:
				return add(price, compared(y.(starlark.Sequence).Len(), x, y))
			}
			return m.crowded(deep(m.left, x, y))
		}
		if y.Type() == "range" {
			return 0
		}
		return add(flat(x, m.left), flat(y, m.left))
	case syntax.STAR:
		if xInt {
			x, yi = y, xi
		}
		n, ok := yi.Int64()
		if _, isNumber := x.(starlark.Float); isNumber || !xInt && !yInt || n <= 0 && ok {
			return 0
		}
		if !ok || n > int64(m.max)*64 {
			return -1
		}
		switch x := x.(type) {
		case starlark.String:
			return over(mul(len(x), int(n)), 64)
		case starlark.Bytes:
			return over(mul(len(x), int(n)), 64)
		case starlark.Sequence:
			return over(mul(x.Len(), int(n)), 4)
		}
		return 0
	case syntax.PERCENT:
		if format, ok := x.(starlark.String); ok {
			return add(flat(x, m.left), mul(deep(m.left, y), 1+strings.Count(string(format), "%(")))
		}
	case syntax.PIPE, syntax.AMP, syntax.CIRCUMFLEX, syntax.MINUS:
		return m.crowded(2 * deep(m.left, x, y)) // sets and dicts
	}
	return add(flat(x, m.left), flat(y, m.left))
}

// freeOf has the functions that take the same time whatever they are given.
var freeOf = names(`len type bool range chr abs
	list.append list.clear dict.popitem dict.clear set.pop set.clear`)

// keyOf has those that use their first argument as a key.
var keyOf = names(`dict.get dict.pop dict.setdefault set.add set.discard set.remove`)

// keysOf has those that use the elements of their arguments as keys.
var keysOf = names(`set set.union set.update set.intersection set.difference
	set.symmetric_difference set.issubset set.issuperset dict dict.update`)

// flatOf has those that go through a list, but not into its elements.
var flatOf = names(`list tuple enumerate zip reversed any all
	ord float hasattr getattr
	list.extend list.insert list.pop
	dict.keys dict.values dict.items`)

func names(list string) map[string]bool {
	set := map[string]bool{}
	for name := range strings.FieldsSeq(list) {
		set[name] = true
	}
	return set
}

// call calls a function the way a program does.
func (m *meter) call(t *starlark.Thread, fn starlark.Value, args starlark.Tuple, kwargs []starlark.Tuple) (starlark.Value, error) {
	b, ok := fn.(*starlark.Builtin)
	if !ok {
		if t.CallStackDepth() > 2*maxDepth { // each call goes through this function
			return nil, fmt.Errorf("more than %d functions are waiting for each other; use a loop instead of recursion", maxDepth)
		}
		price := len(args)/2 + m.crowded(2*len(kwargs))
		if f, ok := fn.(*starlark.Function); ok {
			price += len(kwargs) * f.NumParams() / 16 // each is looked for in the list
		}
		if err := m.pay(price); err != nil {
			return nil, err
		}
		return starlark.Call(t, fn, args, kwargs)
	}
	price, err := m.priceOfCall(b, args, kwargs)
	if err := m.pay(price); err != nil {
		return nil, err
	}
	if err != nil {
		return nil, err
	}
	if b.Receiver() == nil {
		switch b.Name() {
		case "sorted", "min", "max": // they call another function, and compare what it returns
			times := rounds(b.Name(), args)
			for i, kv := range kwargs {
				if kv[0] == starlark.String("key") && kv[1] != starlark.None {
					key := kv[1]
					kwargs[i] = starlark.Tuple{kv[0], starlark.NewBuiltin("key", func(t *starlark.Thread, _ *starlark.Builtin, args starlark.Tuple, kwargs []starlark.Tuple) (starlark.Value, error) {
						v, err := m.call(t, key, args, kwargs)
						if err != nil {
							return nil, err
						}
						return v, m.pay(mul(times, m.crowded(add(deep(m.left, v), compared(1, v)))))
					})}
				}
			}
		}
	}
	if b.Name() == "clear" && len(args)+len(kwargs) == 0 {
		// A table never becomes smaller, and to clear one takes as long as it is
		// large, even if there is nothing in it. A new one takes its place.
		switch v := b.Receiver().(type) {
		case *starlark.Dict:
			if _, _, err := v.Delete(starlark.None); err != nil {
				return nil, err // it is in use
			}
			*v = starlark.Dict{}
			return starlark.None, nil
		case *starlark.Set:
			if _, err := v.Delete(starlark.None); err != nil {
				return nil, err
			}
			*v = starlark.Set{}
			return starlark.None, nil
		}
	}
	v, err := starlark.Call(t, b, args, kwargs)
	if err != nil {
		return nil, err
	}
	return v, m.made(v)
}

// rounds is how often sorted, min or max look at each value, more or less.
func rounds(name string, args starlark.Tuple) int {
	if name != "sorted" || len(args) == 0 {
		return 1
	}
	return 1 + bits.Len(uint(max(starlark.Len(args[0]), 0)))/2
}

// parsing is the price of reading a number with n digits.
func parsing(n int) int { return n / 64 * (n / 64) / 8 }

func (m *meter) priceOfCall(b *starlark.Builtin, args starlark.Tuple, kwargs []starlark.Tuple) (int, error) {
	name, recv := b.Name(), b.Receiver()
	if recv != nil {
		name = recv.Type() + "." + name
	}
	price := 1 + (len(args)+len(kwargs))/4
	each := func(cost func(v starlark.Value) int) {
		for _, a := range args {
			price = add(price, cost(a))
		}
		for _, kv := range kwargs {
			price = add(price, cost(kv[1]))
		}
	}
	shallow := func(v starlark.Value) int { return flat(v, m.left) }
	whole := func(v starlark.Value) int { return deep(m.left, v) }

	switch {
	case freeOf[name]:
		return price, nil
	case keyOf[name]:
		if len(args) > 0 {
			return price, m.key(args[0])
		}
		return price, nil
	case keysOf[name]:
		for _, kv := range kwargs {
			if err := m.key(kv[0]); err != nil {
				return 0, err
			}
		}
		for _, a := range args {
			if err := m.keysIn(a, strings.HasPrefix(name, "dict")); err != nil {
				return 0, err
			}
		}
		each(whole)
		if recv != nil {
			price = add(price, whole(recv))
		}
		return m.crowded(price), nil
	case name == "list.pop" && len(args) == 0:
		return price, nil
	case flatOf[name]:
		if recv != nil {
			price = add(price, shallow(recv))
		}
		each(shallow)
		return price, nil
	}
	each(whole)
	if recv == nil {
		switch name {
		case "int":
			if len(args) > 0 {
				if s, ok := args[0].(starlark.String); ok {
					if len(s) > maxIntBits/4 {
						return price, errors.New("int: the number is too large")
					}
					price += parsing(len(s))
				}
			}
		case "sorted", "min", "max":
			n := len(args)
			if n == 1 {
				n = max(starlark.Len(args[0]), 0)
			}
			price = mul(rounds(name, args), m.crowded(add(price, compared(n, args...))))
		}
		return price, nil
	}
	price = add(price, deep(m.left, recv))

	// Those whose result can be much larger than what they are given.
	s, _ := recv.(starlark.String)
	switch name {
	case "string.join":
		if len(args) == 1 {
			price = add(price, over(mul(len(s), add(mul(4, flat(args[0], m.left)), 4)), 64))
		}
	case "string.format":
		price = mul(price, 1+strings.Count(string(s), "{"))
	case "string.replace":
		if len(args) >= 2 {
			from, _ := args[0].(starlark.String)
			to, _ := args[1].(starlark.String)
			price = add(price, over(mul(strings.Count(string(s), string(from)), 16+len(to)), 64))
		}
	case "list.index", "list.remove":
		price = m.crowded(add(price, compared(starlark.Len(recv), slices.Concat(starlark.Tuple{recv}, args)...)))
	}
	return price, nil
}

// keysIn pays for the use of all elements of v as keys, or of the first parts of
// them if they are pairs.
func (m *meter) keysIn(v starlark.Value, pairs bool) error {
	switch v.(type) {
	case *starlark.Dict, *starlark.Set:
		return nil // they are known
	}
	list, ok := v.(starlark.Iterable)
	if !ok {
		return nil
	}
	for k := range starlark.Elements(list) {
		if pair, ok := k.(starlark.Indexable); ok && pairs && pair.Len() > 0 {
			k = pair.Index(0)
		}
		if err := m.key(k); err != nil {
			return err
		}
	}
	return nil
}

// assign does x += y for a variable, and returns its new value.
func (m *meter) assign(op syntax.Token, x, y starlark.Value) (starlark.Value, error) {
	if d, ok := x.(*starlark.Dict); ok && op == syntax.PIPE {
		if more, ok := y.(*starlark.Dict); ok {
			if err := m.pay(m.crowded(3 * deep(m.left, more))); err != nil {
				return nil, err
			}
			for _, kv := range more.Items() { // which may be d
				if err := d.SetKey(kv[0], kv[1]); err != nil {
					return nil, err
				}
			}
			return d, nil
		}
	}
	list, isList := x.(*starlark.List)
	more, ok := y.(starlark.Iterable)
	if op != syntax.PLUS || !isList || !ok {
		return m.binary(op, x, y)
	}
	if err := m.pay(2 * flat(more, m.left)); err != nil {
		return nil, err
	}
	var elems []starlark.Value // first, because y may be x
	it := more.Iterate()
	for v := starlark.Value(nil); it.Next(&v); {
		elems = append(elems, v)
	}
	it.Done()
	for _, v := range elems {
		if err := list.Append(v); err != nil {
			return nil, err
		}
	}
	return list, nil
}

// assignAt does x[key] += y.
func (m *meter) assignAt(op syntax.Token, x, key, y starlark.Value) error {
	if err := m.key(key); err != nil {
		return err
	}
	var old starlark.Value
	at := 0
	switch x := x.(type) {
	case *starlark.Dict:
		v, found, err := x.Get(key)
		if err != nil {
			return err
		}
		if !found {
			return fmt.Errorf("key %v not in dict", key)
		}
		old = v
	case *starlark.List:
		var err error
		if at, err = starlark.AsInt32(key); err != nil {
			return fmt.Errorf("list index: %w", err)
		}
		if at < 0 {
			at += x.Len()
		}
		if at < 0 || at >= x.Len() {
			return fmt.Errorf("index %v out of range: the list has %d elements", key, x.Len())
		}
		old = x.Index(at)
	default:
		return fmt.Errorf("%s value does not support item assignment", x.Type())
	}
	v, err := m.assign(op, old, y)
	if err != nil {
		return err
	}
	if d, ok := x.(*starlark.Dict); ok {
		return d.SetKey(key, v)
	}
	return x.(*starlark.List).SetIndex(at, v)
}

// The names of the guards. No program can use them, because names in programs
// have no dollar sign.
const (
	guardCall   = "$guard: call"    // f, arguments…
	guardOp     = "$guard: op "     // and the operator: x, y
	guardAssign = "$guard: assign " // and the operator: x, y
	guardAt     = "$guard: at "     // and the operator: x, key, y
	guardKey    = "$guard: key"     // key
	guardMade   = "$guard: made"    // result
	guardRead   = "$guard: read"    // what is to be read once
	guardSize   = "$guard: size"    // steps, result
	resultName  = "$guard: result"  // the variable with the value of the last line
)

var operators = []syntax.Token{
	syntax.PLUS, syntax.MINUS, syntax.STAR, syntax.SLASH, syntax.SLASHSLASH, syntax.PERCENT,
	syntax.PIPE, syntax.AMP, syntax.CIRCUMFLEX, syntax.LTLT, syntax.GTGT,
	syntax.EQL, syntax.NEQ, syntax.LT, syntax.LE, syntax.GT, syntax.GE, syntax.IN, syntax.NOT_IN,
}

// guards returns the functions that rewritten programs use.
func (m *meter) guards() starlark.StringDict {
	env := starlark.StringDict{}
	add := func(name string, fn func(t *starlark.Thread, args starlark.Tuple, kwargs []starlark.Tuple) (starlark.Value, error)) {
		env[name] = starlark.NewBuiltin(name, func(t *starlark.Thread, _ *starlark.Builtin, args starlark.Tuple, kwargs []starlark.Tuple) (starlark.Value, error) {
			return fn(t, args, kwargs)
		})
	}
	add(guardCall, func(t *starlark.Thread, args starlark.Tuple, kwargs []starlark.Tuple) (starlark.Value, error) {
		return m.call(t, args[0], args[1:], kwargs)
	})
	for _, op := range operators {
		add(guardOp+op.String(), func(_ *starlark.Thread, args starlark.Tuple, _ []starlark.Tuple) (starlark.Value, error) {
			return m.binary(op, args[0], args[1])
		})
		add(guardAssign+op.String(), func(_ *starlark.Thread, args starlark.Tuple, _ []starlark.Tuple) (starlark.Value, error) {
			return m.assign(op, args[0], args[1])
		})
		add(guardAt+op.String(), func(_ *starlark.Thread, args starlark.Tuple, _ []starlark.Tuple) (starlark.Value, error) {
			return starlark.None, m.assignAt(op, args[0], args[1], args[2])
		})
	}
	add(guardKey, func(_ *starlark.Thread, args starlark.Tuple, _ []starlark.Tuple) (starlark.Value, error) {
		return args[0], m.key(args[0])
	})
	add(guardMade, func(_ *starlark.Thread, args starlark.Tuple, _ []starlark.Tuple) (starlark.Value, error) {
		return args[0], m.made(args[0])
	})
	add(guardRead, func(_ *starlark.Thread, args starlark.Tuple, _ []starlark.Tuple) (starlark.Value, error) {
		return args[0], m.pay(2 + 2*flat(args[0], m.left))
	})
	add(guardSize, func(_ *starlark.Thread, args starlark.Tuple, _ []starlark.Tuple) (starlark.Value, error) {
		n, _ := starlark.AsInt32(args[0])
		return args[1], m.pay(n)
	})
	return env
}

// rewrite puts guards into a program. If the program ends with an expression,
// its value is assigned to resultName.
func rewrite(f *syntax.File) {
	body(f.Stmts)
	if n := len(f.Stmts); n > 0 {
		if last, ok := f.Stmts[n-1].(*syntax.ExprStmt); ok {
			pos, _ := last.Span()
			f.Stmts[n-1] = &syntax.AssignStmt{OpPos: pos, Op: syntax.EQ, LHS: ident(pos, resultName), RHS: last.X}
		}
	}
}

func ident(pos syntax.Position, name string) *syntax.Ident {
	return &syntax.Ident{NamePos: pos, Name: name}
}

func guard(pos syntax.Position, name string, args ...syntax.Expr) syntax.Expr {
	return &syntax.CallExpr{Fn: ident(pos, name), Lparen: pos, Args: args, Rparen: pos}
}

// free is the size up to which code belongs to the loop or function around it.
const free = 64

// sizeOf counts the parts of code that is run each time a loop goes round or a
// function is called, beyond those that are free.
func sizeOf(nodes ...syntax.Node) int {
	n := 0
	for _, node := range nodes {
		syntax.Walk(node, func(node syntax.Node) bool {
			if node != nil {
				n++
			}
			return true
		})
	}
	return max(n-free, 0) / 8
}

func number(pos syntax.Position, n int) syntax.Expr {
	return &syntax.Literal{Token: syntax.INT, TokenPos: pos, Raw: fmt.Sprint(n), Value: int64(n)}
}

// weighed is e, rewritten and paid for according to its size.
func weighed(e syntax.Expr) syntax.Expr {
	pos, _ := e.Span()
	n := sizeOf(e)
	e = expr(e)
	if n == 0 {
		return e
	}
	return guard(pos, guardSize, number(pos, n), e)
}

// weighedBody is the same for the body of a loop or function.
func weighedBody(list []syntax.Stmt, more ...syntax.Node) []syntax.Stmt {
	pos, _ := list[0].Span()
	for _, s := range list {
		more = append(more, s)
	}
	n := sizeOf(more...)
	body(list)
	if n == 0 {
		return list
	}
	return append([]syntax.Stmt{&syntax.ExprStmt{X: guard(pos, guardSize, number(pos, n), ident(pos, "None"))}}, list...)
}

func body(list []syntax.Stmt) {
	for i, s := range list {
		list[i] = stmt(s)
	}
}

// made pays for a value that an expression makes, after it is made.
func made(pos syntax.Position, e syntax.Expr) syntax.Expr { return guard(pos, guardMade, e) }

func stmt(s syntax.Stmt) syntax.Stmt {
	switch s := s.(type) {
	case *syntax.AssignStmt:
		s.RHS = expr(s.RHS)
		if s.Op == syntax.EQ {
			s.LHS = target(s.LHS)
			return s
		}
		op := s.Op - syntax.PLUS_EQ + syntax.PLUS
		lhs := s.LHS
		for p, ok := lhs.(*syntax.ParenExpr); ok; p, ok = lhs.(*syntax.ParenExpr) {
			lhs = p.X
		}
		switch x := lhs.(type) {
		case *syntax.Ident:
			s.Op, s.LHS = syntax.EQ, x
			s.RHS = guard(s.OpPos, guardAssign+op.String(), ident(x.NamePos, x.Name), s.RHS)
		case *syntax.IndexExpr:
			return &syntax.ExprStmt{X: guard(s.OpPos, guardAt+op.String(), expr(x.X), expr(x.Y), s.RHS)}
		}
	case *syntax.DefStmt:
		for i, p := range s.Params {
			s.Params[i] = param(p)
		}
		s.Body = weighedBody(s.Body)
		// Nobody but its own code can use the name of a function before it is made.
		return &syntax.IfStmt{If: s.Def, Cond: guard(s.Def, guardSize, number(s.Def, 3), ident(s.Def, "True")), True: []syntax.Stmt{s}}
	case *syntax.ExprStmt:
		s.X = expr(s.X)
	case *syntax.ForStmt:
		s.Vars, s.X = target(s.Vars), expr(s.X)
		s.Body = weighedBody(s.Body)
	case *syntax.WhileStmt:
		s.Body = weighedBody(s.Body, s.Cond)
		s.Cond = expr(s.Cond)
	case *syntax.IfStmt:
		s.Cond = expr(s.Cond)
		body(s.True)
		body(s.False)
	case *syntax.ReturnStmt:
		s.Result = expr(s.Result)
	}
	return s
}

// target is the left side of an assignment.
func target(e syntax.Expr) syntax.Expr {
	switch e := e.(type) {
	case *syntax.IndexExpr:
		e.X, e.Y = expr(e.X), key(e.Y)
	case *syntax.DotExpr:
		e.X = expr(e.X)
	case *syntax.ParenExpr:
		e.X = target(e.X)
	case *syntax.ListExpr:
		for i, x := range e.List {
			e.List[i] = target(x)
		}
	case *syntax.TupleExpr:
		for i, x := range e.List {
			e.List[i] = target(x)
		}
	}
	return e
}

// key is something used as index of a list or key of a dict.
func key(e syntax.Expr) syntax.Expr {
	pos, _ := e.Span()
	return guard(pos, guardKey, expr(e))
}

// param is a parameter of a function, of which only the default is a value.
func param(e syntax.Expr) syntax.Expr {
	if b, ok := e.(*syntax.BinaryExpr); ok && b.Op == syntax.EQ {
		b.Y = expr(b.Y)
	}
	return e
}

func exprs(list []syntax.Expr) {
	for i, e := range list {
		list[i] = expr(e)
	}
}

func expr(e syntax.Expr) syntax.Expr {
	switch e := e.(type) {
	case nil:
		return nil
	case *syntax.BinaryExpr:
		e.X, e.Y = expr(e.X), expr(e.Y)
		if e.Op != syntax.AND && e.Op != syntax.OR {
			return guard(e.OpPos, guardOp+e.Op.String(), e.X, e.Y)
		}
	case *syntax.CallExpr:
		for i, a := range e.Args {
			if b, ok := a.(*syntax.BinaryExpr); ok && b.Op == syntax.EQ {
				b.Y = expr(b.Y)
			} else if u, ok := a.(*syntax.UnaryExpr); ok && (u.Op == syntax.STAR || u.Op == syntax.STARSTAR) {
				u.X = guard(u.OpPos, guardRead, expr(u.X))
			} else {
				e.Args[i] = expr(a)
			}
		}
		pos, _ := e.Fn.Span()
		e.Args = append([]syntax.Expr{expr(e.Fn)}, e.Args...)
		e.Fn = ident(pos, guardCall)
	case *syntax.Comprehension:
		var vars []string
		for i, c := range e.Clauses {
			switch c := c.(type) {
			case *syntax.ForClause:
				c.X = expr(c.X)
				c.Vars = target(c.Vars)
				vars = append(vars, namesIn(c.Vars)...)
			case *syntax.IfClause:
				c.Cond = weighed(c.Cond)
			}
			e.Clauses[i] = c
		}
		bind(e.Body, vars)
		if entry, ok := e.Body.(*syntax.DictEntry); ok {
			entry.Key, entry.Value = weighed(entry.Key), weighed(entry.Value)
			pos, _ := entry.Key.Span()
			entry.Key = guard(pos, guardKey, entry.Key)
		} else {
			e.Body = weighed(e.Body)
		}
		return made(e.Lbrack, e)
	case *syntax.CondExpr:
		e.Cond, e.True, e.False = expr(e.Cond), expr(e.True), expr(e.False)
	case *syntax.DictExpr:
		for _, x := range e.List {
			entry := x.(*syntax.DictEntry)
			entry.Key, entry.Value = key(entry.Key), expr(entry.Value)
		}
		return made(e.Lbrace, e)
	case *syntax.DotExpr:
		e.X = expr(e.X)
	case *syntax.IndexExpr:
		e.X, e.Y = expr(e.X), key(e.Y)
	case *syntax.LambdaExpr:
		for i, p := range e.Params {
			e.Params[i] = param(p)
		}
		e.Body = weighed(e.Body)
		return made(e.Lambda, e)
	case *syntax.ListExpr:
		exprs(e.List)
		return made(e.Lbrack, e)
	case *syntax.ParenExpr:
		e.X = expr(e.X)
	case *syntax.SliceExpr:
		e.X, e.Lo, e.Hi, e.Step = expr(e.X), expr(e.Lo), expr(e.Hi), expr(e.Step)
		return made(e.Lbrack, e)
	case *syntax.TupleExpr:
		pos, _ := e.Span()
		exprs(e.List)
		return made(pos, e)
	case *syntax.UnaryExpr:
		e.X = expr(e.X)
		if _, constant := e.X.(*syntax.Literal); e.Op != syntax.NOT && !constant {
			e.X = guard(e.OpPos, guardRead, e.X)
		}
	}
	return e
}

func namesIn(vars syntax.Expr) (names []string) {
	syntax.Walk(vars, func(n syntax.Node) bool {
		if id, ok := n.(*syntax.Ident); ok {
			names = append(names, id.Name)
		}
		return true
	})
	return names
}

// bind makes the functions in [lambda: f(x) for x in list] keep the x they were
// made with. Otherwise all of them would use the last one, which nobody means,
// and nobody notices.
func bind(body syntax.Expr, vars []string) {
	syntax.Walk(body, func(n syntax.Node) bool {
		f, ok := n.(*syntax.LambdaExpr)
		if !ok {
			return true
		}
		taken := map[string]bool{}
		used := map[string]bool{}
		for _, name := range namesIn(f.Body) {
			used[name] = true
		}
		for _, p := range f.Params {
			if u, ok := p.(*syntax.UnaryExpr); ok && (u.Op == syntax.STARSTAR || u.X != nil) {
				return false // there is no place left
			}
			for _, name := range namesIn(p) {
				taken[name] = true
			}
		}
		for _, name := range vars {
			if used[name] && !taken[name] {
				taken[name] = true
				f.Params = append(f.Params, &syntax.BinaryExpr{X: ident(f.Lambda, name), OpPos: f.Lambda, Op: syntax.EQ, Y: ident(f.Lambda, name)})
			}
		}
		return false
	})
}
