package remind

import (
	"context"
	"fmt"
	"os"
	"regexp"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/llm"
)

// Clock configures [Time].
type Clock struct {
	// Zone is the time zone of the user. The default is that of the computer.
	Zone *time.Location
	// Every is how exactly the time is told, such as time.Hour. By default the
	// model only learns the date. A new time is a new message each time, so do
	// not be more exact than necessary.
	Every time.Duration
}

// Time keeps the model informed about the date, and the time if needed.
func Time(c Clock) agent.Option {
	return agent.State("time", func(ctx context.Context) (string, error) {
		t, err := now(ctx)
		if err != nil {
			return "", err
		}
		zone := c.Zone
		if zone == nil {
			zone = time.Local
		}
		t = t.In(zone)
		date := t.Format("Monday, 2 January 2006")
		if c.Every <= 0 || c.Every >= 24*time.Hour {
			return date + t.Format(" (MST)"), nil
		}
		midnight := time.Date(t.Year(), t.Month(), t.Day(), 0, 0, 0, 0, zone)
		from := midnight.Add(t.Sub(midnight).Truncate(c.Every))
		layout := "15:04"
		if c.Every < time.Minute {
			layout = time.TimeOnly
		}
		return fmt.Sprintf("%s, between %s and %s", date, from.Format(layout), from.Add(c.Every).Format(layout+" MST")), nil
	})
}

// Directory keeps the model informed about its working directory. By default
// that is the one of the process.
func Directory(dir func(ctx context.Context) (string, error)) agent.Option {
	if dir == nil {
		dir = func(context.Context) (string, error) { return os.Getwd() }
	}
	return agent.State("working directory", func(ctx context.Context) (string, error) {
		path, err := durable.Step(ctx, "working directory", dir)
		if err != nil || path == "" {
			return "", err
		}
		return fmt.Sprintf("%q", path), nil
	})
}

const (
	modelSource = "earlier answers"
	otherModel  = "Some of the earlier answers in this conversation come from another model. Check what they claim before you build on it, and do not imitate how they are written."
	ownAnswers  = "The earlier answers that you see now are your own."
)

// OtherModels tells the model when earlier answers in the conversation are not
// its own, which it would otherwise believe. It does not say whose they are.
func OtherModels() agent.Option {
	return func(s *agent.Setup) error {
		names := map[string]string{} // what providers call the models that were asked in this run
		return s.Apply(agent.Use(agent.Hooks{
			Inform: func(ctx context.Context, known llm.History) ([]llm.RequestPart, error) {
				run := agent.RunFrom(ctx)
				info := run.Model().Info()
				if n := len(known); n > 0 {
					if _, ok := known[n-1].(*llm.Response); ok {
						return nil, nil // the model only completes its answer
					}
				}
				other, told := false, ""
				for _, m := range known {
					switch m := m.(type) {
					case *llm.Response:
						other = other || m.Model != "" && !same(m, info, names[info.ID()])
					case *llm.Request:
						for _, p := range m.Parts {
							if c, ok := p.(*llm.ContextPart); ok && c.Source == modelSource {
								told = c.Text
							}
						}
					}
				}
				text := ownAnswers
				if other {
					text = otherModel
				}
				if text == told || !other && told == "" {
					return nil, nil
				}
				return []llm.RequestPart{&llm.ContextPart{Source: modelSource, Text: text, Authority: llm.OperatorAuthority, Time: run.Runtime().Now()}}, nil
			},
			Request: func(ctx context.Context, p *llm.Prompt, next agent.RequestFunc) (*llm.Response, error) {
				info := agent.RunFrom(ctx).Model().Info()
				r, err := next(ctx, p)
				if err == nil && r.Provider == info.Provider {
					names[info.ID()] = r.Model
				}
				return r, err
			},
		}))
	}
}

// version is what providers add to the name of a model that they were asked for.
var version = regexp.MustCompile(`[-@:](latest|\d{4}-\d{2}-\d{2}|\d{3,8})$`)

// same reports whether a response comes from a model. reported is the name that
// the provider has given it before in this run, if any.
func same(r *llm.Response, info llm.Info, reported string) bool {
	if r.Provider != info.Provider {
		return false
	}
	return r.Model == reported || version.ReplaceAllString(r.Model, "") == version.ReplaceAllString(info.Name, "")
}
