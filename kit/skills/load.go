package skills

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/ventrion/dachs/durable"
)

// Library is a folder whose folders are skills.
type Library struct {
	Files fs.FS
	// Dir is where the tools of the agent find the library, such as
	// "/home/ann/skills", or "/skills" in a container. It is only needed for
	// skills with scripts.
	Dir string
	// Optional says that it is no mistake if the library does not exist.
	Optional bool
}

// Dir returns the library in a directory. Links in a skill that lead out of its
// folder are not followed.
func Dir(path string) Library {
	if abs, err := filepath.Abs(path); err == nil {
		path = abs
	}
	return Library{Files: root(path), Dir: path}
}

// root is a directory that files cannot be outside of.
type root string

func (r root) Open(name string) (fs.File, error) {
	return os.OpenInRoot(string(r), filepath.FromSlash(name))
}

// Sub makes the folder of a skill a root of its own.
func (r root) Sub(dir string) (fs.FS, error) {
	return root(filepath.Join(string(r), filepath.FromSlash(dir))), nil
}

const file = "SKILL.md"

// Load returns the skills of some libraries by name. If several have a skill
// with the same name, the first one counts. The error has all mistakes that were
// found; the skills without any are returned nevertheless.
func Load(libraries ...Library) ([]Skill, error) {
	found, errs := load(libraries)
	list := make([]Skill, len(found))
	for i, f := range found {
		list[i] = f.Skill
	}
	return list, errors.Join(errs...)
}

// located is a skill together with the index of its library, or -1.
type located struct {
	Skill
	Library int `json:"library"`
}

func load(libraries []Library) (list []located, errs []error) {
	for i, lib := range libraries {
		if lib.Files == nil {
			errs = append(errs, errors.New("skills: a Library needs Files"))
			continue
		}
		entries, err := fs.ReadDir(lib.Files, ".")
		if err != nil {
			if !lib.Optional || !errors.Is(err, fs.ErrNotExist) {
				errs = append(errs, fmt.Errorf("skills: %w", err))
			}
			continue
		}
		for _, e := range entries {
			name := e.Name()
			if !e.IsDir() && e.Type()&fs.ModeSymlink == 0 || strings.HasPrefix(name, ".") {
				continue
			}
			files, err := lib.sub(name)
			if err != nil {
				errs = append(errs, fmt.Errorf("skills: %s: %w", name, err))
				continue
			}
			if misnamed, ok := hasSkill(files); !ok {
				if misnamed != "" {
					errs = append(errs, fmt.Errorf("skills: %s/%s has to be named %s", name, misnamed, file))
				}
				continue
			}
			sk, err := read(files, name)
			if err != nil {
				errs = append(errs, err)
				continue
			}
			sk.Files = files
			if lib.Dir != "" {
				sk.Dir = filepath.Join(lib.Dir, name)
			}
			if !slices.ContainsFunc(list, func(o located) bool { return o.Name == sk.Name }) {
				list = append(list, located{sk, i})
			}
		}
	}
	slices.SortFunc(list, func(a, b located) int { return strings.Compare(a.Name, b.Name) })
	return list, errs
}

func (l Library) sub(name string) (fs.FS, error) { return fs.Sub(l.Files, name) }

// hasSkill reports whether a folder is a skill, or else which file was probably
// meant to make it one.
func hasSkill(files fs.FS) (misnamed string, ok bool) {
	if _, err := fs.Stat(files, file); err == nil {
		return "", true
	}
	entries, _ := fs.ReadDir(files, ".")
	for _, e := range entries {
		if strings.EqualFold(e.Name(), file) {
			return e.Name(), false
		}
	}
	return "", false
}

var (
	keys      = []string{"name", "description", "when-to-use", "license", "compatibility", "metadata", "allowed-tools", "disable-model-invocation", "user-invocable"}
	validName = regexp.MustCompile(`^[a-z0-9]+(-[a-z0-9]+)*$`)
)

// read reads the skill in a folder.
func read(files fs.FS, folder string) (Skill, error) {
	data, err := fs.ReadFile(files, file)
	if err != nil {
		return Skill{}, fmt.Errorf("skills: %s: %w", folder, err)
	}
	fields, text, errs := frontMatter(data, keys)
	str := func(key string) string {
		f := fields[key]
		s, ok := f.value.(string)
		if !ok && f.value != nil {
			errs = append(errs, at(f.line, "%s has to be a text", key))
		}
		return s
	}
	is := func(key string, or bool) bool {
		switch s := str(key); s {
		case "":
			return or
		case "true", "false":
			return s == "true"
		default:
			errs = append(errs, at(fields[key].line, "%s has to be true or false", key))
			return or
		}
	}
	sk := Skill{
		Name: str("name"), Description: str("description"), Text: text,
		License: str("license"), Compatibility: str("compatibility"),
		UserOnly: is("disable-model-invocation", false), ModelOnly: !is("user-invocable", true),
	}
	switch f := fields["metadata"]; v := f.value.(type) {
	case map[string]string:
		sk.Metadata = v
	case nil:
	default:
		if v != "" {
			errs = append(errs, at(f.line, "metadata has to consist of keys and values, one per line and indented"))
		}
	}
	switch v := fields["allowed-tools"].value.(type) {
	case []string:
		sk.Tools = v
	case string:
		sk.Tools = splitTools(v)
	case map[string]string:
		errs = append(errs, at(fields["allowed-tools"].line, "allowed-tools has to be a list of names"))
	}
	if sk.Name == "" {
		sk.Name = folder
	} else if sk.Name != folder {
		errs = append(errs, at(fields["name"].line, "the name is %q, but the folder is %q; they have to be the same", sk.Name, folder))
	}
	if _, given := fields["description"]; len(errs) == 0 || !given { // otherwise it may be empty because it is wrong
		errs = append(errs, sk.check()...)
	}
	if when := str("when-to-use"); when != "" {
		sk.Description += " " + when
	}
	for i, err := range errs {
		errs[i] = fmt.Errorf("skills: %s/%s: %w", folder, file, err)
	}
	return sk, errors.Join(errs...)
}

// check returns what is wrong with a skill. The numbers are those of the format.
func (sk *Skill) check() (errs []error) {
	if !validName.MatchString(sk.Name) || len(sk.Name) > 64 {
		errs = append(errs, fmt.Errorf("the name %q has to consist of at most 64 lower-case letters, digits, and single hyphens between them", sk.Name))
	}
	switch n := utf8.RuneCountInString(sk.Description); {
	case strings.TrimSpace(sk.Description) == "":
		errs = append(errs, errors.New("the description is missing; it tells the model when to use the skill"))
	case n > 1024:
		errs = append(errs, fmt.Errorf("the description has %d characters, but at most 1024 are possible", n))
	}
	if n := utf8.RuneCountInString(sk.Compatibility); n > 500 {
		errs = append(errs, fmt.Errorf("compatibility has %d characters, but at most 500 are possible", n))
	}
	if strings.TrimSpace(sk.Text) == "" {
		errs = append(errs, errors.New("there are no instructions"))
	}
	return errs
}

// splitTools splits names that are separated by spaces or commas, except in
// parentheses.
func splitTools(s string) []string {
	depth := 0
	return strings.FieldsFunc(s, func(r rune) bool {
		switch r {
		case '(':
			depth++
		case ')':
			depth--
		}
		return depth == 0 && (r == ',' || unicode.IsSpace(r))
	})
}

// list returns the skills to offer, without the instructions of those from
// libraries, and what was wrong with others.
func (c *Config) list(ctx context.Context) (list []Skill, problem, err error) {
	type catalog struct {
		Skills  []located `json:"skills"`
		Problem string    `json:"problem,omitzero"`
	}
	cat, err := durable.Step(ctx, "skills", func(context.Context) (catalog, error) {
		found, errs := load(c.Libraries)
		for i := range found {
			found[i].Text = ""
		}
		if err := errors.Join(errs...); err != nil {
			return catalog{found, err.Error()}, nil
		}
		return catalog{Skills: found}, nil
	})
	if err != nil {
		return nil, nil, err
	}
	if cat.Problem != "" {
		problem = errors.New(cat.Problem)
	}
	for _, sk := range c.Skills {
		if errs := sk.check(); len(errs) > 0 {
			return nil, nil, fmt.Errorf("skills: %s: %w", sk.Name, errors.Join(errs...))
		}
		list = append(list, sk)
	}
	for _, l := range cat.Skills {
		if slices.ContainsFunc(list, func(o Skill) bool { return o.Name == l.Name }) {
			continue
		}
		if l.Files, err = c.Libraries[l.Library].sub(l.Name); err != nil {
			return nil, nil, err
		}
		list = append(list, l.Skill)
	}
	for _, name := range slices.Concat(c.Only, c.Without) {
		if !slices.ContainsFunc(list, func(sk Skill) bool { return sk.Name == name }) {
			return nil, nil, errors.Join(fmt.Errorf("skills: there is no skill %q", name), problem)
		}
	}
	return slices.DeleteFunc(list, func(sk Skill) bool {
		return len(c.Only) > 0 && !slices.Contains(c.Only, sk.Name) || slices.Contains(c.Without, sk.Name)
	}), problem, nil
}
