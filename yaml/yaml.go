// Package yaml reads the files of this module, such as specs of agents and
// datasets for evaluations, from YAML.
//
//	data, err := os.ReadFile("agent.yaml")
//	data, err = yaml.JSON(data)
//	s, err := spec.Parse(data)
package yaml

import (
	"bytes"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"io"
	"math"
	"math/big"
	"strconv"
	"strings"

	"go.yaml.in/yaml/v3"
)

// maxNodes limits what a file can grow to when its aliases are replaced by what
// they stand for.
const maxNodes = 1_000_000

// JSON turns a YAML document into JSON. The order of keys is kept, aliases and
// merge keys ("<<") are resolved, and keys that are numbers or booleans become
// strings. Dates stay as they are written. Errors name the line.
//
// Duplicate keys, several documents in one file, and numbers that JSON does not
// have are errors. An empty document is null.
func JSON(data []byte) ([]byte, error) {
	d := yaml.NewDecoder(bytes.NewReader(data))
	var doc, more yaml.Node
	if err := d.Decode(&doc); errors.Is(err, io.EOF) {
		return []byte("null"), nil
	} else if err != nil {
		return nil, err
	}
	if err := d.Decode(&more); err == nil {
		return nil, at(&more, "a second document begins here; only one is expected")
	} else if !errors.Is(err, io.EOF) {
		return nil, err
	}
	var out bytes.Buffer
	w := &writer{out: jsontext.NewEncoder(&out), open: map[*yaml.Node]bool{}}
	if err := w.node(&doc); err != nil {
		return nil, err
	}
	return bytes.TrimSpace(out.Bytes()), nil
}

func at(n *yaml.Node, format string, args ...any) error {
	return fmt.Errorf("yaml: line %d: %s", n.Line, fmt.Sprintf(format, args...))
}

type writer struct {
	out   *jsontext.Encoder
	nodes int
	open  map[*yaml.Node]bool // the anchors whose content is being written
}

func (w *writer) node(n *yaml.Node) error {
	if w.nodes++; w.nodes > maxNodes {
		return at(n, "the document is too large once its aliases are resolved")
	}
	switch n.Kind {
	case yaml.DocumentNode:
		return w.node(n.Content[0])
	case yaml.AliasNode:
		if w.open[n.Alias] {
			return at(n, "the alias *%s contains itself", n.Value)
		}
		w.open[n.Alias] = true
		defer delete(w.open, n.Alias)
		return w.node(n.Alias)
	case yaml.MappingNode:
		if n.Anchor != "" && !w.open[n] {
			w.open[n] = true
			defer delete(w.open, n)
		}
		return w.mapping(n)
	case yaml.SequenceNode:
		if n.Anchor != "" && !w.open[n] {
			w.open[n] = true
			defer delete(w.open, n)
		}
		if err := w.out.WriteToken(jsontext.BeginArray); err != nil {
			return err
		}
		for _, c := range n.Content {
			if err := w.node(c); err != nil {
				return err
			}
		}
		return w.out.WriteToken(jsontext.EndArray)
	}
	return w.scalar(n)
}

type pair struct{ key, value *yaml.Node }

func (w *writer) mapping(n *yaml.Node) error {
	pairs, err := w.pairs(n, 0)
	if err != nil {
		return err
	}
	if err := w.out.WriteToken(jsontext.BeginObject); err != nil {
		return err
	}
	for _, p := range pairs {
		if err := w.out.WriteToken(jsontext.String(p.key.Value)); err != nil {
			return at(p.key, "%v", err)
		}
		if err := w.node(p.value); err != nil {
			return err
		}
	}
	return w.out.WriteToken(jsontext.EndObject)
}

// pairs returns the entries of a mapping, with those that are merged into it
// at the end.
func (w *writer) pairs(n *yaml.Node, depth int) ([]pair, error) {
	if w.nodes += len(n.Content); w.nodes > maxNodes || depth > 100 {
		return nil, at(n, "the document is too large once its aliases are resolved")
	}
	var own, merged []pair
	seen := map[string]int{}
	for i := 0; i+1 < len(n.Content); i += 2 {
		k, v := n.Content[i], n.Content[i+1]
		if k.Kind == yaml.AliasNode {
			k = k.Alias
		}
		if k.Kind != yaml.ScalarNode {
			return nil, at(n.Content[i], "a key has to be a single value")
		}
		if k.ShortTag() == "!!merge" {
			for _, source := range sources(v) {
				if source.Kind == yaml.AliasNode {
					source = source.Alias
				}
				if source.Kind != yaml.MappingNode {
					return nil, at(v, "only a mapping can be merged with <<")
				}
				more, err := w.pairs(source, depth+1)
				if err != nil {
					return nil, err
				}
				merged = append(merged, more...)
			}
			continue
		}
		if line, ok := seen[k.Value]; ok {
			return nil, at(n.Content[i], "the key %q is already in line %d", k.Value, line)
		}
		seen[k.Value] = k.Line
		own = append(own, pair{k, v})
	}
	for _, p := range merged { // the first one wins
		if _, ok := seen[p.key.Value]; !ok {
			seen[p.key.Value] = p.key.Line
			own = append(own, p)
		}
	}
	return own, nil
}

func sources(n *yaml.Node) []*yaml.Node {
	if n.Kind == yaml.AliasNode && n.Alias.Kind == yaml.SequenceNode {
		n = n.Alias
	}
	if n.Kind == yaml.SequenceNode {
		return n.Content
	}
	return []*yaml.Node{n}
}

func (w *writer) scalar(n *yaml.Node) error {
	token := jsontext.String(n.Value)
	switch n.ShortTag() {
	case "!!null":
		token = jsontext.Null
	case "!!bool":
		var b bool
		if err := n.Decode(&b); err != nil {
			return err
		}
		token = jsontext.Bool(b)
	case "!!int":
		i, ok := new(big.Int).SetString(strings.TrimPrefix(n.Value, "+"), 0)
		if !ok {
			return at(n, "%q is not a whole number", n.Value)
		}
		return w.out.WriteValue(jsontext.Value(i.String()))
	case "!!float":
		// What is a number in JSON as well keeps all of its digits.
		if v := jsontext.Value(n.Value); v.Kind() == '0' && v.IsValid() {
			return w.out.WriteValue(v)
		}
		var f float64
		if err := n.Decode(&f); err != nil {
			return err
		}
		if math.IsInf(f, 0) || math.IsNaN(f) {
			return at(n, "JSON has no number for %s; put it in quotes if it is a text", n.Value)
		}
		return w.out.WriteValue(jsontext.Value(strconv.FormatFloat(f, 'g', -1, 64)))
	}
	if err := w.out.WriteToken(token); err != nil {
		return at(n, "%v", err)
	}
	return nil
}
