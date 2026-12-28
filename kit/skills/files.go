package skills

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"path"
	"slices"
	"strings"
	"unicode/utf8"

	"github.com/ventrion/dachs/llm"
)

const (
	maxListed = 100
	maxFile   = 10 << 20
	page      = 50_000 // characters
)

// listFiles returns the names of the files below a folder, without SKILL.md and
// hidden ones.
func listFiles(files fs.FS, dir string) (names []string) {
	if files == nil {
		return nil
	}
	// What cannot be read is not listed.
	_ = fs.WalkDir(files, dir, func(name string, e fs.DirEntry, err error) error {
		switch {
		case err != nil:
			return nil
		case name != "." && strings.HasPrefix(path.Base(name), "."):
			if e.IsDir() {
				return fs.SkipDir
			}
			return nil
		case e.IsDir() || name == file:
			return nil
		case len(names) == maxListed:
			names = append(names, "…")
			return fs.SkipAll
		}
		names = append(names, name)
		return nil
	})
	return names
}

// reader serves the files of skills.
type reader []Skill

type readArgs struct {
	Skill string `json:"skill" description:"The name of the skill"`
	Path  string `json:"path" description:"The file, relative to the folder of the skill"`
	From  int    `json:"from,omitzero" minimum:"0" description:"The character to begin with, to go on reading a long file"`
}

func (r reader) read(_ context.Context, in readArgs) (string, error) {
	i := slices.IndexFunc(r, func(sk Skill) bool { return sk.Name == in.Skill })
	if i < 0 {
		return "", llm.Retryf("There is no skill %q.", in.Skill)
	}
	sk := r[i]
	if sk.Files == nil {
		return "", llm.Retryf("The skill has no other files.")
	}
	name := in.Path
	if sk.Dir != "" { // the model may know the whole path from the instructions
		name = strings.TrimPrefix(name, sk.Dir+"/")
	}
	name = path.Clean(name)
	if !fs.ValidPath(name) {
		return "", llm.Retryf("The path has to be relative to the folder of the skill, and cannot leave it.")
	}
	for dir := name; dir != "."; dir = path.Dir(dir) {
		// A Library made with Dir takes care of links itself, and hides them here.
		if info, err := fs.Lstat(sk.Files, dir); err == nil && info.Mode()&fs.ModeSymlink != 0 {
			return "", llm.Retryf("%s is a link, which is not followed.", dir)
		}
	}
	info, err := fs.Stat(sk.Files, name)
	if err == nil && info.IsDir() {
		return "The folder has these files:\n- " + strings.Join(listFiles(sk.Files, name), "\n- "), nil
	}
	if err == nil && info.Size() > maxFile {
		return "", llm.Failf("The file is too large to be read, with %d bytes.", info.Size())
	}
	var data []byte
	if err == nil {
		data, err = fs.ReadFile(sk.Files, name)
	}
	if errors.Is(err, fs.ErrNotExist) {
		return "", llm.Retryf("There is no file %s. The skill has these files:\n- %s", name, strings.Join(listFiles(sk.Files, "."), "\n- "))
	}
	if err != nil {
		return "", llm.Failf("The file cannot be read: %v", err)
	}
	if !utf8.Valid(data) {
		return "", llm.Failf("The file is not a text.")
	}
	text := []rune(string(data))
	start := min(in.From, len(text))
	end := min(len(text), start+page)
	out := string(text[start:end])
	if end < len(text) {
		out += fmt.Sprintf("\n[characters %d to %d of %d; go on with from=%d]", start, end, len(text), end)
	}
	return out, nil
}
