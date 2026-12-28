package codemode

import (
	"context"
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"regexp"
	"slices"
	"strings"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/durable"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/jsonschema"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/store"
	"github.com/ventrion/dachs/tool"
)

// Library keeps programs that the model has saved as tools. It gets the tool
// save_tool for that, which tries a program out before it saves it. From the next
// run on, programs can call it like any other function. A program from the
// library can call the tools that programs of the run can call, and no others:
// it has no rights of its own.
//
// What the model saves reaches later runs as the description of a tool. If it
// reads text from strangers, have a person approve what is saved, and do not
// share a library between users who do not trust each other.
type Library struct {
	// Store has the tools under "codemode/" and their name. An application can
	// list and delete them there. Use store.Sub for one library per user.
	Store store.Store
	// Approval has a person approve every tool, before it is tried out.
	Approval bool
}

const (
	saveTool  = "save_tool"
	savedMeta = "codemode.saved" // marks tools of a library

	maxSaved       = 100
	maxDescription = 1000
)

// savedTool is an entry of a library.
type savedTool struct {
	Name        string             `json:"name"`
	Description string             `json:"description"`
	Parameters  *jsonschema.Schema `json:"parameters"`
	Code        string             `json:"code"`
}

// shelf is the library during one run.
type shelf struct {
	Library
	*coder
	saved []savedTool
}

func (l *Library) open(ctx context.Context, k *coder, running bool) error {
	if l.Store == nil {
		return errors.New("codemode: a Library needs a Store")
	}
	k.saved = &shelf{Library: *l, coder: k}
	if !running {
		return nil
	}
	var err error
	k.saved.saved, err = durable.Step(ctx, "saved tools", func(ctx context.Context) ([]savedTool, error) {
		var list []savedTool
		for item, err := range l.Store.List(ctx, store.Query{Prefix: "codemode/", Limit: maxSaved}) {
			if err != nil {
				return nil, fmt.Errorf("codemode: reading saved tools: %w", err)
			}
			var t savedTool
			if err := jsonx.Unmarshal(item.Value, &t); err != nil {
				return nil, fmt.Errorf("codemode: saved tool %s: %w", item.Key, err)
			}
			list = append(list, t)
		}
		return list, nil
	})
	return err
}

type saveArgs struct {
	Name        string      `json:"name" description:"In lower case, such as open_invoices. A saved tool with this name is replaced"`
	Description string      `json:"description" description:"What it does and returns, for somebody who sees nothing else of it"`
	Parameters  []saveParam `json:"parameters,omitempty"`
	Code        string      `json:"code" description:"The program. The parameters are variables in it, and the value of its last line is the result"`
	Example     string      `json:"example,omitzero" description:"Arguments to try it out with, as a JSON object"`
}

type saveParam struct {
	Name        string `json:"name"`
	Type        string `json:"type" enum:"string,integer,number,boolean,array,object"`
	Description string `json:"description,omitzero"`
	Optional    bool   `json:"optional,omitzero" description:"The variable is None if it is left out"`
}

func (s *shelf) tool() tool.Set {
	t := tool.New(saveTool, "Saves a program for "+codeTool+" as a function for later, if you are likely to need it again. It is run once with the arguments of the example, for real, and saved if it succeeds. Programs can call it from the next conversation or prompt on.", s.save)
	t.Approval = s.Approval
	t.Exclusive = true
	return programTool(t)
}

var savedName = regexp.MustCompile(`^[a-z][a-z0-9_]{0,63}$`)

func (s *shelf) save(ctx context.Context, in saveArgs) (any, error) {
	run := agent.RunFrom(ctx)
	if run == nil {
		return nil, errors.New("codemode: " + saveTool + " can only be called by an agent")
	}
	functions := s.functionsForSaved(run)
	t := savedTool{Name: in.Name, Description: strings.TrimSpace(in.Description), Code: in.Code, Parameters: jsonschema.Object()}
	taken := func(name string) bool {
		return reserved[name] || slices.ContainsFunc(functions, func(f function) bool { return f.name == name })
	}
	switch {
	case !savedName.MatchString(t.Name):
		return nil, llm.Retryf("The name must consist of lower case letters, digits and underscores, and begin with a letter.")
	case taken(t.Name), slices.ContainsFunc(run.Tools(), func(o tool.Tool) bool { return o.Name == t.Name && o.Meta[savedMeta] != true }):
		return nil, llm.Retryf("The name %s is taken.", t.Name)
	case t.Description == "" || len(t.Description) > maxDescription:
		return nil, llm.Retryf("The description must have between 1 and %d characters.", maxDescription)
	case len(s.saved) >= maxSaved && !slices.ContainsFunc(s.saved, func(o savedTool) bool { return o.Name == t.Name }):
		return nil, llm.Failf("There are %d saved tools already, which is the most there can be. Replace one of them.", maxSaved)
	}
	for _, p := range in.Parameters {
		if !savedName.MatchString(p.Name) || taken(p.Name) || t.Parameters.Property(p.Name) != nil {
			return nil, llm.Retryf("There cannot be a parameter %q. Use lower case letters, and no name twice or of a function.", p.Name)
		}
		t.Parameters.Properties = append(t.Parameters.Properties, jsonschema.Prop(p.Name, &jsonschema.Schema{Types: []string{p.Type}, Description: p.Description}))
		if !p.Optional {
			t.Parameters.Required = append(t.Parameters.Required, p.Name)
		}
	}
	example, err := t.tool(nil).Validate(ctx, in.Example)
	if err != nil {
		return nil, llm.Retryf("The example does not fit the parameters: %v", err)
	}
	x, err := s.run(ctx, t, functions, example)
	if err != nil {
		return nil, err
	}
	res, err := x.result()
	if err != nil {
		return nil, err
	}
	if _, err := durable.Step(ctx, "save tool", func(ctx context.Context) (string, error) {
		return store.Save(ctx, s.Store, store.Key("codemode", t.Name), t, store.Any)
	}); err != nil {
		return nil, fmt.Errorf("codemode: saving a tool: %w", err)
	}
	f := functionsOf([]tool.Tool{t.tool(nil)})[0]
	res.Value = fmt.Sprintf("Saved. Later programs can call %s. For the example the result was:\n%s", f.signature, res.Value)
	return res, nil
}

// functionsForSaved returns what programs from the library can call. They cannot
// call each other, so that none can call itself.
func (s *shelf) functionsForSaved(run *agent.Run) []function {
	return s.functions(slices.DeleteFunc(run.Tools(), func(t tool.Tool) bool { return t.Meta[savedMeta] == true }))
}

func (s *shelf) run(ctx context.Context, t savedTool, functions []function, args jsontext.Value) (*execution, error) {
	var vars map[string]jsontext.Value
	if err := jsonx.Unmarshal(args, &vars); err != nil {
		return nil, err
	}
	for _, p := range t.Parameters.Properties {
		if vars[p.Name] == nil {
			vars[p.Name] = jsontext.Value("null")
		}
	}
	return s.execute(ctx, t.Code, functions, vars)
}

// tool returns the entry as a tool. Without a shelf it cannot be called.
func (t savedTool) tool(s *shelf) tool.Tool {
	return tool.Raw(t.Name, t.Description, t.Parameters, func(ctx context.Context, args jsontext.Value) (any, error) {
		x, err := s.run(ctx, t, s.functionsForSaved(agent.RunFrom(ctx)), args)
		var res tool.Result
		if err == nil {
			res, err = x.data()
		}
		if retry, ok := errors.AsType[*llm.RetryError](err); ok {
			return nil, llm.Failf("%s", retry.Message) // whoever has called it cannot correct it
		}
		if err != nil {
			return nil, err
		}
		return res, nil
	}, tool.Meta(savedMeta, true))
}

// offer adds the saved tools to those of the agent. If the agent has got a tool
// of the same name in the meantime, that counts.
func (s *shelf) offer(ctx context.Context, tools []tool.Tool) ([]tool.Tool, error) {
	for _, t := range s.saved {
		if slices.ContainsFunc(tools, func(o tool.Tool) bool { return o.Name == t.Name }) {
			continue
		}
		list, err := programTool(t.tool(s)).Tools(ctx)
		if err != nil {
			return nil, err
		}
		if err := list[0].Err(); err != nil {
			return nil, fmt.Errorf("codemode: saved: %w", err)
		}
		tools = append(tools, list...)
	}
	return tools, nil
}
