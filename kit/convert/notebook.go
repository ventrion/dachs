package convert

import (
	"encoding/json/jsontext"
	"errors"
	"fmt"
	"regexp"
	"strings"

	"github.com/ventrion/dachs/internal/jsonx"
)

const maxResult = 10_000 // characters of the output of a cell

var colors = regexp.MustCompile("\x1b\\[[0-9;?]*[A-Za-z]")

// notebook writes the cells of a Jupyter notebook and what they have put out.
func (j *job) notebook(data []byte) error {
	type output struct {
		Text      lines                     `json:"text"`
		Data      map[string]jsontext.Value `json:"data"`
		Name      string                    `json:"ename"`
		Value     string                    `json:"evalue"`
		Traceback []string                  `json:"traceback"`
	}
	var book struct {
		Metadata struct {
			Language struct {
				Name string `json:"name"`
			} `json:"language_info"`
			Kernel struct {
				Language string `json:"language"`
			} `json:"kernelspec"`
		} `json:"metadata"`
		Cells []struct {
			Kind    string   `json:"cell_type"`
			Source  lines    `json:"source"`
			Outputs []output `json:"outputs"`
		} `json:"cells"`
	}
	if err := jsonx.Unmarshal([]byte(decodeText(data)), &book); err != nil {
		return fmt.Errorf("damaged file: %w", err)
	}
	if book.Cells == nil {
		return errors.New("damaged file: it has no cells")
	}
	language := book.Metadata.Language.Name
	if language == "" {
		language = book.Metadata.Kernel.Language
	}
	result := func(text string) {
		if text = colors.ReplaceAllString(text, ""); len(text) > maxResult {
			text = strings.ToValidUTF8(text[:maxResult], "") + "\n[…]"
		}
		j.fenced("", text)
	}
	for _, cell := range book.Cells {
		if j.done() {
			break
		}
		if cell.Kind != "code" {
			j.block(string(cell.Source))
			continue
		}
		j.fenced(oneLine(language), string(cell.Source))
		for _, o := range cell.Outputs {
			result(string(o.Text))
			var plain, markdown lines
			_ = jsonx.Unmarshal(o.Data["text/plain"], &plain)
			_ = jsonx.Unmarshal(o.Data["text/markdown"], &markdown)
			if markdown != "" {
				j.block(string(markdown))
			} else {
				result(string(plain))
			}
			for _, kind := range sortedKeys(o.Data) {
				if strings.HasPrefix(kind, "image/") {
					j.block("[Image]")
					break
				}
			}
			if o.Name != "" {
				j.block("Error: " + oneLine(o.Name+": "+colors.ReplaceAllString(o.Value, "")))
			}
		}
	}
	return nil
}

// lines is a text that can be stored as a list of its lines.
type lines string

func (l *lines) UnmarshalJSONFrom(d *jsontext.Decoder) error {
	v, err := d.ReadValue()
	if err != nil {
		return err
	}
	var text string
	var list []string
	switch v.Kind() {
	case '"':
		err = jsonx.Unmarshal(v, &text)
	case '[':
		if err = jsonx.Unmarshal(v, &list); err == nil {
			text = strings.Join(list, "")
		}
	}
	*l = lines(text)
	return err
}
