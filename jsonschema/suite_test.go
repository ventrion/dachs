package jsonschema_test

import (
	json "encoding/json/v2"
	"os"
	"path/filepath"
	"testing"

	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/jsonschema"
)

// uninterpreted lists suite files about keywords this package keeps but does not
// enforce. A model's mistake may slip through there, but a valid value must
// never be refused.
var uninterpreted = map[string]bool{
	"contains.json": true, "dependentSchemas.json": true,
	"unevaluatedItems.json": true, "unevaluatedProperties.json": true,
}

// TestSuite runs the official JSON Schema test suite (testdata/suite).
func TestSuite(t *testing.T) {
	files, _ := filepath.Glob("testdata/suite/draft2020-12/*.json")
	if len(files) == 0 {
		t.Fatal("no suite files")
	}
	var passed, total int
	for _, file := range files {
		data, err := os.ReadFile(file)
		if err != nil {
			t.Fatal(err)
		}
		var groups []struct {
			Description string
			Schema      *jsonschema.Schema
			Tests       []struct {
				Description string
				Data        any
				Valid       bool
			}
		}
		if err := jsonx.Unmarshal(data, &groups, json.MatchCaseInsensitiveNames(true)); err != nil {
			t.Errorf("%s: %v", file, err)
			continue
		}
		for _, g := range groups {
			for _, tt := range g.Tests {
				if !tt.Valid && uninterpreted[filepath.Base(file)] {
					continue
				}
				if g.Description == "collect annotations inside a 'not', even if collection is disabled" {
					continue // unevaluatedProperties under not
				}
				total++
				if err := g.Schema.Validate(tt.Data); (err == nil) != tt.Valid {
					t.Errorf("%s: %s / %s: valid = %v, want %v (%v)", filepath.Base(file), g.Description, tt.Description, err == nil, tt.Valid, err)
					continue
				}
				passed++
			}
		}
	}
	t.Logf("%d of %d suite cases pass", passed, total)
}
