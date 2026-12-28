package memory

import (
	"cmp"
	"context"
	"fmt"
	"slices"
	"strings"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/internal/textsearch"
	"github.com/ventrion/dachs/internal/transcript"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
)

// Log configures [WorkLog].
type Log struct {
	// Earlier returns the messages of other conversations that belong to the
	// same work, oldest first. Set it if a long task is spread over several
	// conversations, to one that loads them from a chat.Store for example.
	Earlier func(ctx context.Context) (llm.History, error)
	// Guide replaces the instructions on when to look into the log.
	Guide string
}

const (
	searchLog = "search_work_log"
	readLog   = "read_work_log"
	logPage   = 10_000 // characters
)

const logGuide = `There is a log of everything you have done in this work: each call of a tool with its full result, and what was said. It also has what you no longer see because the conversation was shortened. When you need an exact detail from earlier, or are not sure whether you have done something already, look there with search_work_log instead of guessing or doing it again.`

// WorkLog lets the model look up what it has done, for work that takes so long
// that the beginning is out of its sight. It gets the tools search_work_log and
// read_work_log.
//
// There is nothing to store or to keep in step: the messages of a conversation
// are only ever added to, and stay when it is shortened for the model, so the
// log is read from them.
func WorkLog(l Log) agent.Option {
	return agent.Options(
		agent.Instructions(cmp.Or(l.Guide, logGuide)),
		agent.Tools(
			tool.New(searchLog, "Searches the log of this work for calls of tools and messages. Without a query it lists the latest entries.", l.search, tool.OfKind(tool.Searches)),
			tool.New(readLog, "Returns an entry of the work log in full.", l.read, tool.OfKind(tool.Reads)),
		),
	)
}

// entry is a call of a tool, or something that was said.
type entry struct {
	number int
	time   time.Time
	title  string
	tool   string // empty for messages
	args   string
	text   string
}

func (e *entry) head() string {
	return fmt.Sprintf("[entry %d, %s, %s]", e.number, e.time.Format("2006-01-02 15:04"), e.title)
}

func (l *Log) entries(ctx context.Context) ([]*entry, error) {
	var h llm.History
	if l.Earlier != nil {
		var err error
		if h, err = l.Earlier(ctx); err != nil {
			return nil, fmt.Errorf("memory: work log: %w", err)
		}
	}
	h = append(slices.Clip(h), agent.RunFrom(ctx).Messages()...)

	var all []*entry
	add := func(e *entry) {
		e.number = len(all) + 1
		all = append(all, e)
	}
	open := map[string]*entry{} // calls without a result
	for _, m := range h {
		switch m := m.(type) {
		case *llm.Request:
			for _, p := range m.Parts {
				switch p := p.(type) {
				case *llm.UserPart:
					add(&entry{time: m.Time, title: "the user said", text: transcript.User(p)})
				case *llm.ToolResultPart:
					e := open[p.CallID]
					if e == nil {
						continue
					}
					delete(open, p.CallID)
					if e.text, e.title = p.Text, "call of "+p.Tool; p.Outcome != llm.Succeeded {
						e.title += ", " + string(p.Outcome)
					}
					if len(p.Files) > 0 {
						e.title += fmt.Sprintf(", files: %d", len(p.Files))
					}
				}
			}
		case *llm.Response:
			if text := strings.TrimSpace(m.Text()); text != "" {
				add(&entry{time: m.Time, title: "you said", text: text})
			}
			for _, c := range m.ToolCalls() {
				if c.Tool == searchLog || c.Tool == readLog {
					continue
				}
				e := &entry{time: m.Time, title: "call of " + c.Tool + ", no result", tool: c.Tool, args: c.Args}
				open[c.CallID] = e
				add(e)
			}
		}
	}
	return all, nil
}

type searchLogArgs struct {
	Query string `json:"query,omitzero" description:"Words that occur in the arguments, the result or the message"`
	Tool  string `json:"tool,omitzero" description:"Only calls of this tool"`
	Limit int    `json:"limit,omitzero" minimum:"1" maximum:"50" description:"Default: 10"`
}

func (l *Log) search(ctx context.Context, in searchLogArgs) (string, error) {
	all, err := l.entries(ctx)
	if err != nil {
		return "", err
	}
	if in.Tool != "" {
		all = slices.DeleteFunc(all, func(e *entry) bool { return e.tool != in.Tool })
	}
	var found []*entry
	if in.Query == "" {
		found = all
		slices.Reverse(found)
	} else {
		docs := make([]textsearch.Doc, len(all))
		for i, e := range all {
			docs[i] = textsearch.Doc{Text: e.tool + "\n" + e.args + "\n" + e.text}
		}
		for _, hit := range textsearch.Rank(docs, in.Query) {
			found = append(found, all[hit.Index])
		}
	}
	if len(found) == 0 {
		return "Nothing found. Try other words.", nil
	}
	limit := min(len(found), cmp.Or(in.Limit, 10))
	var b strings.Builder
	for _, e := range found[:limit] {
		b.WriteString(e.head() + "\n")
		if e.args != "" {
			b.WriteString(excerpt(e.args, in.Query, 300) + "\n→ ")
		}
		b.WriteString(excerpt(e.text, in.Query, 500) + "\n\n")
	}
	if more := len(found) - limit; more > 0 {
		fmt.Fprintf(&b, "%d more entries were found.", more)
	}
	return strings.TrimSpace(b.String()), nil
}

type readLogArgs struct {
	Entry int `json:"entry" description:"The number of the entry"`
	From  int `json:"from,omitzero" description:"The character of the result to begin with, for long ones. A negative number counts from the end."`
}

func (l *Log) read(ctx context.Context, in readLogArgs) (string, error) {
	all, err := l.entries(ctx)
	if err != nil {
		return "", err
	}
	if in.Entry < 1 || in.Entry > len(all) {
		return "", llm.Retryf("There are only the entries 1 to %d.", len(all))
	}
	e := all[in.Entry-1]
	var b strings.Builder
	b.WriteString(e.head() + "\n")
	if e.args != "" && in.From == 0 {
		b.WriteString(transcript.Cut(e.args, logPage) + "\n→ ")
	}
	text := []rune(e.text)
	start := in.From
	if start < 0 {
		start = max(0, len(text)+start)
	}
	start = min(start, len(text))
	end := min(len(text), start+logPage)
	b.WriteString(string(text[start:end]))
	if start > 0 || end < len(text) {
		fmt.Fprintf(&b, "\n[characters %d to %d of %d]", start, end, len(text))
	}
	return b.String(), nil
}

// excerpt cuts text down to about n bytes around the first word of a query.
func excerpt(text, query string, n int) string {
	if len(text) <= n {
		return text
	}
	at := len(text)
	lower := strings.ToLower(text)
	if len(lower) == len(text) { // otherwise the positions differ
		for _, w := range textsearch.Words(query) {
			if i := strings.Index(lower, w); i >= 0 {
				at = min(at, i)
			}
		}
	}
	if at == len(text) {
		at = 0
	}
	start := max(0, min(at-n/3, len(text)-n))
	cut := strings.ToValidUTF8(text[start:start+n], "")
	if start > 0 {
		cut = "…" + cut
	}
	if start+n < len(text) {
		cut += "…"
	}
	return cut
}
