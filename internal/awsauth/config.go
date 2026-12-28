package awsauth

import (
	"cmp"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
)

// section holds the settings of a section in a configuration file.
type section map[string]string

// config is the content of the shared configuration files.
type config struct {
	profiles map[string]section
	sessions map[string]section // SSO sessions, which profiles refer to
}

// readConfig reads ~/.aws/config and ~/.aws/credentials. In case both set the
// same thing, the latter wins.
func readConfig() (config, error) {
	c := config{profiles: map[string]section{}, sessions: map[string]section{}}
	for _, file := range []struct{ variable, name string }{{"AWS_CONFIG_FILE", "config"}, {"AWS_SHARED_CREDENTIALS_FILE", "credentials"}} {
		path := cmp.Or(os.Getenv(file.variable), awsFile(file.name))
		data, err := os.ReadFile(path)
		if errors.Is(err, fs.ErrNotExist) || path == "" {
			continue
		}
		if err != nil {
			return c, fmt.Errorf("reading the AWS configuration: %w", err)
		}
		c.parse(string(data), file.name == "credentials")
	}
	return c, nil
}

// awsFile returns the path of a file below ~/.aws, or "" if there is no home directory.
func awsFile(elem ...string) string {
	home, err := os.UserHomeDir()
	if err != nil {
		return ""
	}
	return filepath.Join(append([]string{home, ".aws"}, elem...)...)
}

func (c config) parse(text string, credentials bool) {
	var current section
	for line := range strings.Lines(text) {
		// Indented lines are nested settings, such as those of s3. None are needed here.
		if strings.TrimSpace(line) == "" || strings.ContainsRune("#; \t", rune(line[0])) {
			continue
		}
		if line[0] == '[' {
			name, _, _ := strings.Cut(line[1:], "]")
			kind, rest, named := strings.Cut(strings.TrimSpace(name), " ")
			sections := c.profiles
			switch {
			case credentials:
				name = strings.TrimSpace(name)
			case !named && kind == "default":
				name = kind
			case named && kind == "profile":
				name = strings.Trim(strings.TrimSpace(rest), `"'`)
			case named && kind == "sso-session":
				sections, name = c.sessions, strings.Trim(strings.TrimSpace(rest), `"'`)
			default:
				current = section{} // of no interest
				continue
			}
			if sections[name] == nil {
				sections[name] = section{}
			}
			current = sections[name]
			continue
		}
		key, value, ok := strings.Cut(line, "=")
		if !ok || current == nil {
			continue
		}
		for _, comment := range []string{" #", " ;", "\t#", "\t;"} {
			value, _, _ = strings.Cut(value, comment)
		}
		current[strings.ToLower(strings.TrimSpace(key))] = strings.TrimSpace(value)
	}
}
