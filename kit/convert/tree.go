package convert

import (
	"bytes"
	"encoding/xml"
	"errors"
	"fmt"
	"io"
	"iter"
	"slices"
	"strconv"
	"strings"
)

// node is an element of an XML or HTML document, or a text if it has no name.
type node struct {
	name  string // without the prefix of the name space
	text  string
	attrs []attribute
	kids  []*node
	// block is set for an element of HTML that begins a new line, or that
	// contains one.
	block bool
}

type attribute struct{ name, value string }

// The methods accept nil, so that looking for something in something that does
// not exist needs no checks.

func (n *node) attr(name string) string {
	if n != nil {
		for _, a := range n.attrs {
			if a.name == name {
				return a.value
			}
		}
	}
	return ""
}

// number returns an attribute as a number between low and high. Without a valid
// one it is low.
func (n *node) number(name string, low, high int) int {
	v, err := strconv.Atoi(n.attr(name))
	if err != nil && !errors.Is(err, strconv.ErrRange) {
		return low
	}
	return min(max(v, low), high)
}

// children returns the children with one of the names, or all without a name.
func (n *node) children(names ...string) iter.Seq[*node] {
	return func(yield func(*node) bool) {
		if n == nil {
			return
		}
		for _, k := range n.kids {
			if (len(names) == 0 || slices.Contains(names, k.name)) && !yield(k) {
				return
			}
		}
	}
}

// child returns the element at a path below n, or nil.
func (n *node) child(names ...string) *node {
	for _, name := range names {
		var next *node
		for next = range n.children(name) {
			break
		}
		n = next
	}
	return n
}

// find returns the first element with a name anywhere below n, or nil.
func (n *node) find(name string) *node {
	for d := range n.all(name) {
		return d
	}
	return nil
}

// all returns the elements with a name anywhere below n.
func (n *node) all(name string) iter.Seq[*node] {
	return func(yield func(*node) bool) { n.walk(name, yield) }
}

func (n *node) walk(name string, yield func(*node) bool) bool {
	for k := range n.children() {
		if k.name == name && !yield(k) || !k.walk(name, yield) {
			return false
		}
	}
	return true
}

// content returns all text in n.
func (n *node) content() string {
	if n == nil {
		return ""
	}
	if n.name == "" {
		return n.text
	}
	var b strings.Builder
	for t := range n.all("") {
		b.WriteString(t.text)
	}
	return b.String()
}

// xml reads a document. If it has too many elements the rest is left out.
func (j *job) xml(r io.Reader) (*node, error) {
	d := j.decoder(r)
	for {
		t, err := d.Token()
		if err != nil {
			return nil, damaged(err)
		}
		if start, ok := t.(xml.StartElement); ok {
			return j.tree(d, start)
		}
	}
}

// each reads the elements with a name one by one, for documents that are too
// large to be read at once, until fn returns false.
func (j *job) each(r io.Reader, name string, fn func(*node) bool) error {
	d := j.decoder(r)
	for {
		t, err := d.Token()
		if errors.Is(err, io.EOF) {
			return nil
		}
		if err != nil {
			return damaged(err)
		}
		if start, ok := t.(xml.StartElement); ok && start.Name.Local == name {
			nodes := j.nodes
			n, err := j.tree(d, start)
			if err != nil || !fn(n) {
				return err
			}
			if j.nodes > 0 {
				j.nodes = nodes // n is gone
			}
		}
	}
}

func (j *job) decoder(r io.Reader) *xml.Decoder {
	d := xml.NewDecoder(&tagLimit{r, 0})
	d.CharsetReader = charsetReader
	return d
}

// tagLimit stops at a tag of enormous length, which the decoder would keep in
// memory with all of its attributes.
type tagLimit struct {
	io.Reader
	length int
}

func (t *tagLimit) Read(b []byte) (int, error) {
	n, err := t.Reader.Read(b)
	if i := bytes.LastIndexByte(b[:n], '>'); i >= 0 {
		t.length = n - i
	} else {
		t.length += n
	}
	if t.length > maxTag {
		return n, errTooLarge
	}
	return n, err
}

func damaged(err error) error {
	if errors.Is(err, errTooLarge) {
		return err
	}
	return fmt.Errorf("damaged file: %w", err)
}

// tree reads the element that begins with start.
func (j *job) tree(d *xml.Decoder, start xml.StartElement) (*node, error) {
	root := element(start)
	open := []*node{root}
	for len(open) > 0 {
		if j.nodes <= 0 {
			j.cut = true
			return root, nil
		}
		t, err := d.Token()
		if err != nil {
			return nil, damaged(err)
		}
		last := open[len(open)-1]
		switch t := t.(type) {
		case xml.StartElement:
			if len(open) >= maxDepth {
				return nil, errors.New("damaged file: its elements are nested too deeply")
			}
			n := element(t)
			last.kids = append(last.kids, n)
			open = append(open, n)
			j.nodes -= 1 + len(n.attrs)/4 // hardly any element has many
		case xml.CharData:
			if len(t) == 0 {
				continue
			}
			last.kids = append(last.kids, &node{text: string(t)})
			j.nodes--
		case xml.EndElement:
			open = open[:len(open)-1]
		}
	}
	return root, nil
}

func element(start xml.StartElement) *node {
	n := &node{name: start.Name.Local}
	for _, a := range start.Attr {
		name := a.Name.Local
		if strings.HasSuffix(a.Name.Space, "/relationships") {
			name = "r:" + name // office documents have both, id and r:id
		}
		n.attrs = append(n.attrs, attribute{name, a.Value})
	}
	return n
}
