package tool_test

import (
	"context"
	"encoding/json/jsontext"
	"errors"
	"strings"
	"testing"

	"github.com/ventrion/dachs/deps"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
)

type args struct {
	City  string `json:"city" minLength:"2"`
	Limit int    `json:"limit,omitzero" default:"3"`
}

func (a *args) Validate() error {
	if a.City == "Atlantis" {
		return errors.New("no such city")
	}
	return nil
}

func find(_ context.Context, in args) (args, error) { return in, nil }

func TestNew(t *testing.T) {
	f := tool.New("find", "Finds.", find, tool.NeedsApproval(), tool.Meta("k", 1))
	if err := f.Err(); err != nil {
		t.Fatal(err)
	}
	s := f.Spec()
	if s.Name != "find" || s.Parameters.Properties[0].Name != "city" || s.Returns != nil || !f.Approval || f.Meta["k"] != 1 {
		t.Errorf("%+v", s)
	}
	if s := f.With(tool.ShowReturns()).Spec(); s.Returns == nil {
		t.Error("return type is not shown")
	}
	in, err := f.Validate(t.Context(), `{"city":"Oslo"}`)
	if err != nil {
		t.Fatal(err)
	}
	if v, err := f.Handler(t.Context(), in); err != nil || v != (args{"Oslo", 3}) {
		t.Error(v, err)
	}
	var retry *llm.RetryError
	for _, bad := range []string{`{`, `{}`, `{"city":"x"}`, `{"city":"Oslo","x":1}`, `[]`, `{"city":"Oslo"`} {
		if _, err := f.Validate(t.Context(), bad); !errors.As(err, &retry) {
			t.Errorf("%s: %v", bad, err)
		}
	}
	if _, err := f.Handler(t.Context(), jsontext.Value(`{"city":"Atlantis"}`)); !errors.As(err, &retry) || !strings.Contains(err.Error(), "no such city") {
		t.Error(err)
	}
}

func TestInject(t *testing.T) {
	f := tool.Inject("f", "", func(_ context.Context, n int, _ struct{}) (int, error) { return n * 2, nil })
	if len(f.Needs()) != 1 {
		t.Error(f.Needs())
	}
	if v, err := f.Handler(deps.With(t.Context(), 21), jsontext.Value("{}")); err != nil || v != 42 {
		t.Error(v, err)
	}
	var missing *deps.MissingError
	if _, err := f.Handler(t.Context(), jsontext.Value("{}")); !errors.As(err, &missing) {
		t.Error(err)
	}
}

func TestErr(t *testing.T) {
	for want, f := range map[string]tool.Tool{
		"1 to 64":          tool.New("a b", "", find),
		"no handler":       {Name: "x"},
		"must be a struct": tool.New("x", "", func(context.Context, []int) (int, error) { return 0, nil }),
		"chan int":         tool.New("x", "", func(context.Context, struct{ C chan int }) (int, error) { return 0, nil }),
	} {
		if err := f.Err(); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("want %q, got %v", want, err)
		}
	}
	if err := tool.External[args]("ext", "").Err(); err != nil {
		t.Error(err)
	}
}

func TestCheckedBy(t *testing.T) {
	f := tool.New("f", "", find, tool.CheckedBy(func(_ context.Context, a args) error {
		if a.Limit > 5 {
			return llm.Retryf("at most 5")
		}
		return nil
	}))
	if _, err := f.Validate(t.Context(), `{"city":"Oslo","limit":6}`); err == nil || err.Error() != "at most 5" {
		t.Error(err)
	}
}

func TestSets(t *testing.T) {
	a, b := tool.New("a", "", find), tool.New("b", "", find)
	names := func(s tool.Set) string {
		t.Helper()
		tools, err := s.Tools(t.Context())
		if err != nil {
			t.Fatal(err)
		}
		var n []string
		for _, t := range tools {
			n = append(n, t.Name)
		}
		return strings.Join(n, " ")
	}
	all := tool.Join(a, tool.List{b})
	for want, s := range map[string]tool.Set{
		"a b":     all,
		"x_a x_b": tool.Prefix(all, "x_"),
		"b":       tool.Only(all, "b", "c"),
		"c b":     tool.Rename(all, map[string]string{"a": "c"}),
		"a":       tool.Filter(all, func(_ context.Context, t tool.Tool) bool { return t.Name == "a" }),
	} {
		if got := names(s); got != want {
			t.Errorf("got %q, want %q", got, want)
		}
	}
	deferred, _ := tool.Defer(all).Tools(t.Context())
	if !deferred[0].Deferred || a.Deferred {
		t.Error("Defer")
	}
	guarded, _ := tool.Approve(all, func(_ context.Context, _ tool.Tool, args jsontext.Value) bool {
		return strings.Contains(string(args), "Oslo")
	}).Tools(t.Context())
	var pause *tool.PauseError
	if _, err := guarded[0].Handler(t.Context(), jsontext.Value(`{"city":"Oslo"}`)); !errors.As(err, &pause) || pause.Kind != tool.ForApproval {
		t.Error(err)
	}
	if _, err := guarded[0].Handler(t.Context(), jsontext.Value(`{"city":"Rome"}`)); err != nil {
		t.Error(err)
	}
	if _, err := guarded[0].Handler(tool.WithCall(t.Context(), tool.Call{Approved: true}), jsontext.Value(`{"city":"Oslo"}`)); err != nil {
		t.Error(err)
	}
	wrapped, _ := tool.Wrap(all, func(t tool.Tool, next tool.Handler) tool.Handler {
		return func(context.Context, jsontext.Value) (any, error) { return t.Name + " wrapped", nil }
	}).Tools(t.Context())
	if v, _ := wrapped[1].Handler(t.Context(), nil); v != "b wrapped" {
		t.Error(v)
	}
}

func TestRender(t *testing.T) {
	img := &llm.File{MediaType: "image/png", Name: "x.png", Data: []byte("x")}
	for _, c := range []struct {
		in    any
		text  string
		files int
	}{
		{nil, "Done.", 0}, {"s", "s", 0}, {struct{}{}, "Done.", 0}, {[]int{1}, "[1]", 0}, {args{City: "x"}, `{"city":"x"}`, 0},
		{img, "See the attached file x.png.", 1}, {[]*llm.File{img, img}, "See the 2 attached files.", 2},
		{tool.Result{Value: 1, Files: []*llm.File{img}}, "1", 1}, {&tool.Result{Value: "p"}, "p", 0},
	} {
		r, text, err := tool.Render(c.in)
		if err != nil || text != c.text || len(r.Files) != c.files {
			t.Errorf("%v: %q %d %v", c.in, text, len(r.Files), err)
		}
	}
	if _, _, err := tool.Render(make(chan int)); err == nil {
		t.Error("a channel was rendered")
	}
}
