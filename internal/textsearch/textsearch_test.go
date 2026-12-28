package textsearch

import (
	"slices"
	"testing"
)

func TestWords(t *testing.T) {
	for in, want := range map[string][]string{
		"getUserFiles":              {"get", "user", "file"},
		"The boss sends_an-e-mail!": {"boss", "send", "e", "mail"},
		"Zürich 2024, über":         {"zürich", "2024", "über"},
		" ,;":                       nil,
	} {
		if got := Words(in); !slices.Equal(got, want) {
			t.Errorf("%q: %q", in, got)
		}
	}
}

func TestRank(t *testing.T) {
	docs := []Doc{
		{"send_mail", "Sends a message to somebody."},
		{"read_mail", "Shows the newest messages."},
		{"weather", "Tells the weather. Not for sending messages, mails or anything else that is mail."},
		{"", "Something about trains."},
	}
	order := func(queries ...string) (out []int) {
		for _, h := range Rank(docs, queries...) {
			out = append(out, h.Index)
		}
		return
	}
	for _, c := range []struct {
		queries []string
		want    []int
	}{
		{[]string{"send mail"}, []int{0, 1, 2}},
		{[]string{"trains", "weather"}, []int{2, 3}},
		{[]string{" WEATHER"}, []int{2}},
		{[]string{"read_mail"}, []int{1, 0, 2}},
		{[]string{"quantum", "the"}, nil},
		{nil, nil},
	} {
		if got := order(c.queries...); !slices.Equal(got, c.want) {
			t.Errorf("%q: %v, want %v", c.queries, got, c.want)
		}
	}
	if Rank(nil, "x") != nil {
		t.Error("found something in nothing")
	}
}
