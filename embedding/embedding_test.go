package embedding

import (
	"context"
	"errors"
	"fmt"
	"math"
	"testing"

	"github.com/ventrion/dachs/llm"
)

type lengths struct{ fail string }

func (lengths) Info() Info { return Info{Provider: "test", Name: "lengths", MaxInputs: 2} }

func (m lengths) Embed(ctx context.Context, r *Request) (*Result, error) {
	if len(r.Texts) > 2 {
		return nil, errors.New("too many")
	}
	res := &Result{Usage: llm.Usage{Requests: 1}}
	for _, t := range r.Texts {
		if t == m.fail {
			return nil, errors.New("bad text")
		}
		res.Vectors = append(res.Vectors, []float32{float32(len(t))})
	}
	return res, nil
}

func TestEmbedSplits(t *testing.T) {
	r, err := Embed(t.Context(), lengths{fail: "x"}, &Request{Texts: []string{"", "ab", "abc", "abcd", "abcde"}})
	if err != nil {
		t.Fatal(err)
	}
	if got := fmt.Sprint(r.Vectors); got != "[[0] [2] [3] [4] [5]]" || r.Usage.Requests != 3 {
		t.Error(got, r.Usage)
	}
	if _, err := Embed(t.Context(), lengths{fail: "x"}, &Request{Texts: []string{"a", "b", "c", "x"}}); err == nil || err.Error() != "bad text" {
		t.Error(err)
	}
	if v, err := Documents(t.Context(), lengths{}); err != nil || len(v) != 0 {
		t.Error(v, err)
	}
}

func TestCosine(t *testing.T) {
	for _, c := range []struct {
		a, b []float32
		want float64
	}{
		{[]float32{1, 0}, []float32{2, 0}, 1},
		{[]float32{1, 0}, []float32{0, 3}, 0},
		{[]float32{1, 1}, []float32{-1, -1}, -1},
		{[]float32{0, 0}, []float32{1, 1}, 0},
		{[]float32{1}, []float32{1, 1}, 0},
	} {
		if got := Cosine(c.a, c.b); math.Abs(got-c.want) > 1e-9 {
			t.Errorf("Cosine(%v, %v) = %v", c.a, c.b, got)
		}
	}
}
