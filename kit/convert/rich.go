package convert

import (
	"bytes"
	"encoding/hex"
	"errors"
	"slices"
	"strconv"
	"strings"
	"unicode/utf16"

	"github.com/ventrion/dachs/llm"
)

// richGroup is what holds until the end of a group in an RTF file.
type richGroup struct {
	skip    int // see below
	font    int
	unicode int // bytes that follow a character for old programs
}

// What is in a group can be shown, hidden with the exception of texts that are
// marked as such, or hidden altogether.
const (
	shown = iota
	partly
	never
)

type richReader struct {
	*job
	group   richGroup
	outer   []richGroup
	charset map[int]int // of the fonts
	fonts   bool        // in the table of fonts

	text    strings.Builder
	units   []uint16 // characters whose second half may follow
	ignore  int      // bytes for old programs that are still to come
	level   int      // of the heading
	table   bool     // the paragraph is part of a table
	cells   []string
	rows    [][]string
	strange error
}

// rich writes an RTF file.
func (j *job) rich(data []byte) error {
	if !bytes.HasPrefix(data, []byte(`{\rtf`)) {
		return errors.New("damaged file: it does not begin like an RTF file")
	}
	r := &richReader{job: j, charset: map[int]int{}, group: richGroup{unicode: 1}}
	for i := 0; i < len(data) && !j.done() && r.strange == nil; {
		switch c := data[i]; c {
		case '{':
			if len(r.outer) >= 1000 {
				return errors.New("damaged file: its groups are nested too deeply")
			}
			r.outer = append(r.outer, r.group)
			r.ignore = 0
			i++
		case '}':
			if n := len(r.outer); n > 0 {
				r.group, r.outer = r.outer[n-1], r.outer[:n-1]
			}
			r.fonts = r.fonts && r.group.skip != shown
			r.ignore = 0
			i++
		case '\\':
			i = r.control(data, i+1)
		case '\r', '\n':
			i++
		default:
			r.byte(c)
			i++
		}
	}
	r.table = false
	r.paragraph()
	r.endTable()
	return r.strange
}

// control handles what follows a backslash and returns where the text goes on.
func (r *richReader) control(data []byte, i int) int {
	if i >= len(data) {
		return i
	}
	if !isLetter(data[i]) {
		c := data[i]
		i++
		switch c {
		case '\'':
			var b [1]byte
			if _, err := hex.Decode(b[:], data[i:min(i+2, len(data))]); err == nil && i+2 <= len(data) {
				r.byte(b[0])
			}
			return min(i+2, len(data))
		case '*': // a destination that programs may not know
			r.group.skip = max(r.group.skip, partly)
		case '~':
			r.show(" ")
		case '_':
			r.show("-")
		case '\r', '\n':
			r.paragraph()
		case '\\', '{', '}':
			r.byte(c)
		}
		return i
	}
	start := i
	for i < len(data) && isLetter(data[i]) {
		i++
	}
	word := string(data[start:min(i, start+32)])
	start = i
	if i < len(data) && data[i] == '-' {
		i++
	}
	for i < len(data) && '0' <= data[i] && data[i] <= '9' {
		i++
	}
	value, err := strconv.Atoi(string(data[start:min(i, start+11)]))
	given := err == nil
	if i < len(data) && data[i] == ' ' {
		i++
	}
	switch word {
	case "bin":
		return i + min(max(value, 0), len(data)-i)
	case "u":
		if r.group.skip == shown {
			r.units = append(r.units, uint16(value))
		}
		r.ignore = r.group.unicode
		return i
	case "uc":
		r.group.unicode = min(max(value, 0), 10)
	case "fonttbl":
		r.fonts, r.group.skip = true, never
	case "f":
		r.group.font = value
	case "fcharset":
		if r.fonts {
			r.charset[r.group.font] = value
		}
	case "object":
		r.group.skip = max(r.group.skip, partly)
	case "result", "shptxt": // the text of an object or of a text box
		if r.group.skip == partly {
			r.group.skip = shown
		}
	case "colortbl", "stylesheet", "info", "pict", "header", "headerl", "headerr", "headerf",
		"footer", "footerl", "footerr", "footerf", "fldinst", "listtable", "listoverridetable", "xmlnstbl", "nonesttables", "themedata":
		r.group.skip = never
	case "v":
		if !given || value != 0 {
			r.group.skip = never
		}
	case "footnote":
		r.show(" Note: ")
	case "par", "sect", "page":
		if r.group.skip == shown {
			r.paragraph()
		}
	case "line":
		r.show("\n")
	case "tab", "nestcell":
		r.show("\t")
	case "nestrow":
		r.show("\n")
	case "cell":
		if r.group.skip == shown {
			r.cells = append(r.cells, r.take())
		}
	case "row":
		if r.group.skip == shown && r.cells != nil {
			r.rows, r.cells = append(r.rows, r.cells), nil
		}
	case "pard":
		r.level, r.table = 0, false
	case "intbl":
		r.table = true
	case "outlinelevel":
		r.level = min(max(value, 0), 8) + 1
	default:
		if s, ok := richCharacters[word]; ok {
			r.show(s)
		}
	}
	return i
}

var richCharacters = map[string]string{
	"emdash": "—", "endash": "–", "lquote": "‘", "rquote": "’", "ldblquote": "“", "rdblquote": "”", "bullet": "•", "emspace": " ", "enspace": " ",
}

// byte shows a character in the encoding of the current font.
func (r *richReader) byte(c byte) {
	if r.ignore > 0 {
		r.ignore--
		return
	}
	if r.group.skip != shown {
		return
	}
	switch set := r.charset[r.group.font]; {
	case c < 0x80 && set != 2:
		r.show(string(rune(c)))
	case set == 2: // symbols, mostly bullets
		if c == ' ' {
			r.show(" ")
		} else {
			r.show("•")
		}
	case set <= 1:
		r.show(decodeWestern([]byte{c}))
	default:
		r.strange = llm.Unsupportedf("RTF files with characters of the set %d", set)
	}
}

func (r *richReader) show(s string) {
	if r.group.skip != shown {
		return
	}
	r.settle()
	r.text.WriteString(s)
}

func (r *richReader) settle() {
	if len(r.units) > 0 {
		r.text.WriteString(string(utf16.Decode(r.units)))
		r.units = nil
	}
}

// take returns the text since the last paragraph.
func (r *richReader) take() string {
	r.settle()
	text := strings.TrimSpace(r.text.String())
	r.text.Reset()
	return text
}

func (r *richReader) paragraph() {
	if r.table { // a cell can have several paragraphs
		r.show("\n")
		return
	}
	text := r.take()
	if text == "" {
		return
	}
	r.endTable()
	marker, rest, ok := strings.Cut(text, "\t")
	switch {
	case r.level > 0:
		r.heading(r.level, text)
	case ok && slices.Contains([]string{"•", "·", "-", "–", "o"}, marker):
		r.listItem(0, "-", rest)
	default:
		r.block(text)
	}
}

func (r *richReader) endTable() {
	if r.cells != nil { // the last row was not finished
		r.rows, r.cells = append(r.rows, r.cells), nil
	}
	if r.rows != nil {
		r.job.table(r.rows)
		r.rows = nil
	}
}
