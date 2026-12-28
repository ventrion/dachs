package remind

import (
	"context"
	"errors"
	"fmt"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/spec"
)

// Register adds the abilities "reminders", "timers", "current_time",
// "working_directory", "other_models" and "watch_cache" to a registry:
//
//	use:
//	  - reminders:
//	      - {text: "Run the tests before you say that you are done.", after: [edit_file], once: true}
//	      - {task: true, every: 20}
//	  - current_time: {zone: "Europe/Berlin"}
func Register(r *spec.Registry) {
	r.Add("reminders", "Reminds the model of something when it matters. If a reminder has several conditions, one of them is enough.", func(_ context.Context, list []reminderSpec) (agent.Option, error) {
		var all []Reminder
		for i, c := range list {
			rem, err := c.reminder()
			if err != nil {
				return nil, fmt.Errorf("reminder %d: %w", i+1, err)
			}
			all = append(all, rem)
		}
		return That(all...), nil
	})
	r.Add("timers", "Lets the model set timers for itself.", func(_ context.Context, c struct {
		Longest spec.Duration `json:"longest,omitzero" description:"The longest time a timer can be set to. Default: 24h"`
		Pending int           `json:"pending,omitzero" minimum:"1" description:"How many timers there can be at a time. Default: 10"`
		Wait    spec.Duration `json:"wait,omitzero" description:"How long a run waits for a timer when there is nothing else to do. Default: as long as it takes"`
		NoWait  bool          `json:"no_wait,omitzero" description:"Runs do not wait for timers"`
		Guide   string        `json:"guide,omitzero" description:"Replaces the instructions on how to use timers"`
	}) (agent.Option, error) {
		if c.NoWait {
			c.Wait = -1
		}
		return Timers(TimerConfig{Longest: time.Duration(c.Longest), Pending: c.Pending, Wait: time.Duration(c.Wait), Guide: c.Guide}), nil
	})
	r.Add("current_time", "Tells the model the date, and the time if every is set.", func(_ context.Context, c struct {
		Zone  string        `json:"zone,omitzero" description:"The time zone, such as Europe/Berlin. Default: that of the computer"`
		Every spec.Duration `json:"every,omitzero" description:"How exactly the time is told, such as 1h. Default: only the date"`
	}) (agent.Option, error) {
		clock := Clock{Every: time.Duration(c.Every)}
		if c.Zone != "" {
			var err error
			if clock.Zone, err = time.LoadLocation(c.Zone); err != nil {
				return nil, err
			}
		}
		return Time(clock), nil
	})
	r.Add("working_directory", "Tells the model the working directory of the program.", func(context.Context, struct{}) (agent.Option, error) {
		return Directory(nil), nil
	})
	r.Add("other_models", "Tells the model when earlier answers come from another one.", func(context.Context, struct{}) (agent.Option, error) {
		return OtherModels(), nil
	})
	r.Add("watch_cache", "Reports with events when the prompt cache of the provider is lost or not used.", func(context.Context, struct{}) (agent.Option, error) {
		return WatchCache(), nil
	})
}

type reminderSpec struct {
	Text    string    `json:"text,omitzero" description:"What the model is told"`
	Task    bool      `json:"task,omitzero" description:"Remind the model of what the user has asked for, instead of text"`
	Every   int       `json:"every,omitzero" minimum:"1" description:"After every so many responses of the model"`
	After   []string  `json:"after,omitempty" description:"When one of these tools was used"`
	Without []string  `json:"without,omitempty" description:"When none of these tools was used for as many responses as every says"`
	At      time.Time `json:"at,omitzero" description:"At this time"`
	Once    bool      `json:"once,omitzero" description:"Not again as long as the model can still see it"`
	Passing bool      `json:"passing,omitzero" description:"Only for one request, instead of staying in the conversation"`
}

func (c reminderSpec) reminder() (Reminder, error) {
	r := Reminder{Text: c.Text, Once: c.Once, Passing: c.Passing}
	if (c.Text == "") != c.Task {
		return r, errors.New("give either text or task")
	}
	if c.Task {
		r.Write = Task
	}
	var when []Condition
	if len(c.Without) > 0 {
		if c.Every == 0 {
			return r, errors.New("without needs every")
		}
		when = append(when, Without(c.Every, c.Without...))
	} else if c.Every > 0 {
		when = append(when, Every(c.Every))
	}
	if len(c.After) > 0 {
		when = append(when, After(c.After...))
	}
	if !c.At.IsZero() {
		when = append(when, At(c.At))
	}
	if len(when) > 0 {
		r.When = func(ctx context.Context, h llm.History) bool {
			for _, c := range when {
				if c(ctx, h) {
					return true
				}
			}
			return false
		}
	}
	return r, nil
}
