// Package skills gives agents instructions for particular kinds of work, which
// they read only when they need them.
//
//	a, err := agent.New[string](model,
//		skills.Offer(skills.Config{Libraries: []skills.Library{skills.Dir("skills")}}),
//	)
//
// A skill is a folder with a file SKILL.md, in the format of agentskills.io:
//
//	---
//	name: release
//	description: Publishes a new version. Use it when the user wants a release.
//	---
//	1. Run the tests.
//	2. Write the change log as described in references/changelog.md.
//
// The model sees the names and descriptions. When it loads a skill, it is given
// the instructions, and it can read the other files of the folder.
//
// Skills are instructions, so only offer those of people you trust.
package skills

import (
	"context"
	"fmt"
	"io/fs"
	"path"
	"slices"
	"strings"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
)

// Skill is a set of instructions with the files that belong to it.
type Skill struct {
	Name string `json:"name"`
	// Description says what the skill does and when to use it. It is all the
	// model knows when it decides whether to load the skill.
	Description string `json:"description"`
	// Text are the instructions.
	Text string `json:"text,omitzero"`
	// Tools are the names of the tools the skill is allowed to use, see
	// [Config.Restrict]. They can contain * for any characters.
	Tools []string `json:"tools,omitempty"`
	// UserOnly skills are not offered to the model. They are for an application
	// with commands, see [Skill.Prompt].
	UserOnly bool `json:"user_only,omitzero"`
	// ModelOnly skills are not meant to be offered to users.
	ModelOnly bool `json:"model_only,omitzero"`

	License       string            `json:"license,omitzero"`
	Compatibility string            `json:"compatibility,omitzero"` // what the skill needs, in words
	Metadata      map[string]string `json:"metadata,omitempty"`

	// Files is the folder of the skill, if there are other files.
	Files fs.FS `json:"-"`
	// Dir is where the tools of the agent find the folder. It takes the place
	// of ${SKILL_DIR} in the instructions.
	Dir string `json:"dir,omitzero"`
}

// Config configures [Offer].
type Config struct {
	// Libraries are folders of skills. If several have a skill with the same
	// name, the first one counts, so begin with the most specific library.
	Libraries []Library
	// Skills are further skills, which come before those of the libraries.
	Skills []Skill
	// Only selects skills by name, and Without leaves some out. It is an error
	// if there is no skill with such a name.
	Only, Without []string
	// SkipInvalid leaves out skills that have mistakes, with the event
	// [*Skipped]. By default they are an error, so that they are noticed.
	SkipInvalid bool
	// Restrict limits the agent to the tools that a skill names in
	// allowed-tools, from the time it is loaded until the next prompt of the
	// user. If several skills are loaded, their tools add up. A skill that names
	// none has no limits. Tools for thinking, and those named in Always, can
	// always be used.
	Restrict bool
	Always   []string
}

// Skipped is the event for skills that could not be used.
type Skipped struct{ Err error }

// EventKind implements [agent.Event].
func (*Skipped) EventKind() string { return "skills_skipped" }

const readTool = "read_skill_file"

// Offer lets the model load skills. The libraries are read anew for every run,
// and the instructions of a skill when it is loaded, so that changes take effect
// without a restart. A skill that has been loaded stays in effect for the
// conversation, also when that is shortened.
func Offer(c Config) agent.Option {
	return func(s *agent.Setup) error {
		list, problem, err := c.list(s.Context())
		if err != nil {
			return err
		}
		if problem != nil && !c.SkipInvalid {
			return problem
		}
		var opts []agent.Option
		if problem != nil {
			opts = append(opts, agent.Use(agent.Hooks{Run: func(ctx context.Context, next func(context.Context) error) error {
				agent.RunFrom(ctx).Emit(&Skipped{problem})
				return next(ctx)
			}}))
		}
		files := false
		for _, sk := range list {
			files = files || sk.Files != nil
			if !sk.UserOnly {
				opts = append(opts, agent.OnDemand(sk.Name, strings.Join(strings.Fields(sk.Description), " "),
					agent.InstructionsFunc(func(ctx context.Context) (string, error) { return c.guide(ctx, sk) })))
			}
		}
		if files {
			opts = append(opts, agent.Tools(tool.New(readTool, "Returns a file that belongs to a skill, or the names of the files in a folder.", reader(list).read, tool.OfKind(tool.Reads))))
		}
		if c.Restrict {
			for _, sk := range list {
				for _, pattern := range sk.Tools {
					if _, err := path.Match(pattern, ""); err != nil || strings.Contains(pattern, "(") {
						return fmt.Errorf("skills: %s: the agent cannot be restricted to %q; only names of tools are possible", sk.Name, pattern)
					}
				}
			}
			s.Last(func(s *agent.Setup) error { // when the other tools are known
				return s.Apply(agent.Use(agent.Hooks{Tools: func(ctx context.Context, tools []tool.Tool) ([]tool.Tool, error) {
					return c.restrict(list, agent.RunFrom(ctx).Messages(), tools), nil
				}}))
			})
		}
		return s.Apply(opts...)
	}
}

// guide returns what the model reads when it loads a skill, or when it does not
// see that any more.
func (c *Config) guide(ctx context.Context, sk Skill) (string, error) {
	text, err := durable.Step(ctx, "skill "+sk.Name, func(context.Context) (string, error) {
		if sk.Text == "" { // from a library
			fresh, err := read(sk.Files, sk.Name)
			if err != nil {
				return "", err
			}
			sk.Text = fresh.Text
		}
		return sk.render("(what the user has asked for)"), nil
	})
	if err != nil && ctx.Err() == nil {
		if tool.CallFrom(ctx).ID != "" {
			return "", llm.Failf("The skill cannot be loaded: %v", err)
		}
		return fmt.Sprintf("The instructions of the skill %s are no longer available: %v", sk.Name, err), nil
	}
	return text, err
}

// Prompt returns the instructions as a prompt, for a user who has chosen the
// skill instead of the model, for example with a command. The arguments take
// the place of $ARGUMENTS, or are added at the end.
func (sk *Skill) Prompt(arguments string) string {
	text := sk.render(arguments)
	if arguments != "" && !strings.Contains(sk.Text, "$ARGUMENTS") {
		text += "\n\n" + arguments
	}
	return text
}

// render returns the instructions and what files there are.
func (sk *Skill) render(arguments string) string {
	text := strings.NewReplacer("$ARGUMENTS", arguments, "${SKILL_DIR}", sk.Dir, "${CLAUDE_SKILL_DIR}", sk.Dir).Replace(sk.Text)
	text = "# Skill: " + sk.Name + "\n\n" + strings.TrimSpace(text)
	if names := listFiles(sk.Files, "."); len(names) > 0 {
		text += "\n\nThe skill has these files, which you can read with " + readTool + ":\n- " + strings.Join(names, "\n- ")
		if sk.Dir != "" {
			text += "\nThey are in the folder " + sk.Dir + "."
		}
	}
	return text
}

// restrict returns the tools that may be used.
func (c *Config) restrict(list []Skill, h llm.History, tools []tool.Tool) []tool.Tool {
	allowed, limited := slices.Clone(c.Always), false
	for name := range loaded(h) {
		i := slices.IndexFunc(list, func(sk Skill) bool { return sk.Name == name })
		if i < 0 {
			continue // another capability
		}
		if len(list[i].Tools) == 0 {
			return tools
		}
		allowed, limited = append(allowed, list[i].Tools...), true
	}
	if !limited {
		return tools
	}
	return slices.DeleteFunc(slices.Clone(tools), func(t tool.Tool) bool {
		return t.Name != readTool && t.Kind != tool.Thinks && !slices.ContainsFunc(allowed, func(pattern string) bool {
			ok, _ := path.Match(pattern, t.Name)
			return ok
		})
	})
}

// loaded returns the IDs of what was loaded since the user has said something.
func loaded(h llm.History) map[string]bool {
	ids := map[string]bool{}
	for _, m := range slices.Backward(h) {
		r, ok := m.(*llm.Request)
		if !ok {
			continue
		}
		prompt, result := false, false
		for _, p := range r.Parts {
			switch p.(type) {
			case *llm.UserPart:
				prompt = true
			case *llm.ToolResultPart:
				result = true
			}
		}
		for _, id := range agent.Loaded(llm.History{r}) {
			ids[id] = true
		}
		if prompt && !result { // otherwise the user has said something in between
			break
		}
	}
	return ids
}
