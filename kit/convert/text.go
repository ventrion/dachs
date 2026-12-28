package convert

import (
	"bytes"
	"encoding/csv"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"unicode/utf16"
	"unicode/utf8"

	"github.com/ventrion/dachs/llm"
)

// isText guesses whether data is a text in one of the encodings that
// decodeText knows.
func isText(data []byte) bool {
	return wide(data) != 0 || strings.HasPrefix(http.DetectContentType(data), "text/")
}

// wide returns the byte order of a text in UTF-16, 'l' or 'b', or 0 for other
// data. Without a mark at the beginning it goes by where the zeros are, which
// works for texts that have at least some Latin letters or spaces.
func wide(data []byte) byte {
	switch {
	case bytes.HasPrefix(data, []byte("\xff\xfe")):
		return 'l'
	case bytes.HasPrefix(data, []byte("\xfe\xff")):
		return 'b'
	}
	head := data[:min(len(data), 1<<10)&^1]
	var zeros [2]int
	for i, c := range head {
		if c == 0 {
			zeros[i%2]++
		}
	}
	switch half := len(head) / 2; {
	case zeros[1] > half*2/3 && zeros[0] < half/8:
		return 'l'
	case zeros[0] > half*2/3 && zeros[1] < half/8:
		return 'b'
	}
	return 0
}

// decodeText returns a text as UTF-8. What is neither that nor UTF-16 is taken
// for Windows-1252, of which Latin-1 is a part.
func decodeText(data []byte) string {
	if order := wide(data); order != 0 {
		return decodeWide(data, order)
	}
	data = bytes.TrimPrefix(data, []byte("\uFEFF"))
	if utf8.Valid(data) {
		return string(data)
	}
	return decodeWestern(data)
}

func decodeWide(data []byte, order byte) string {
	units := make([]uint16, len(data)/2)
	for i := range units {
		a, b := uint16(data[2*i]), uint16(data[2*i+1])
		if order == 'l' {
			a, b = b, a
		}
		units[i] = a<<8 | b
	}
	return strings.TrimPrefix(string(utf16.Decode(units)), "\uFEFF")
}

// western has the characters of Windows-1252 from 0x80 to 0x9F. Those above are
// the same as in Unicode.
var western = []rune("€\u0081‚ƒ„…†‡ˆ‰Š‹Œ\u008dŽ\u008f\u0090‘’“”•–—˜™š›œ\u009džŸ")

func decodeWestern(data []byte) string {
	var b strings.Builder
	b.Grow(len(data) + len(data)/8)
	for _, c := range data {
		if c >= 0x80 && c < 0xa0 {
			b.WriteRune(western[c-0x80])
		} else {
			b.WriteRune(rune(c))
		}
	}
	return b.String()
}

// decodeCharset decodes a text whose encoding is given by name.
func decodeCharset(name string, data []byte) (string, error) {
	switch strings.ToLower(strings.TrimSpace(name)) {
	case "", "utf-8", "utf8", "us-ascii", "ascii", "utf-16":
		return decodeText(data), nil
	case "utf-16le":
		return decodeWide(data, 'l'), nil
	case "utf-16be":
		return decodeWide(data, 'b'), nil
	case "iso-8859-1", "latin1", "windows-1252", "cp1252":
		return decodeWestern(data), nil
	case "iso-8859-15":
		return strings.NewReplacer("¤", "€", "¦", "Š", "¨", "š", "´", "Ž", "¸", "ž", "¼", "Œ", "½", "œ", "¾", "Ÿ").Replace(decodeWestern(data)), nil
	}
	return "", llm.Unsupportedf("text in the encoding %q", name)
}

// charsetReader is decodeCharset for the packages mime and encoding/xml.
func charsetReader(name string, r io.Reader) (io.Reader, error) {
	data, err := io.ReadAll(r)
	if err != nil {
		return nil, err
	}
	text, err := decodeCharset(name, data)
	return strings.NewReader(text), err
}

func (j *job) csv(data []byte) error {
	text := decodeText(data)
	r := csv.NewReader(strings.NewReader(text))
	r.Comma, r.FieldsPerRecord, r.LazyQuotes = separator(text), -1, true
	var rows [][]string
	for size := 0; size <= j.max; {
		row, err := r.Read()
		if errors.Is(err, io.EOF) {
			j.table(rows)
			return nil
		}
		if err != nil {
			return fmt.Errorf("damaged file: %w", err)
		}
		if rows = append(rows, row); j.ctx.Err() != nil {
			return nil
		}
		for _, cell := range row {
			size += len(cell) + 3
		}
	}
	j.table(rows)
	j.cut = true
	return nil
}

// separator guesses what separates the fields of a table from its first line.
func separator(text string) rune {
	line, _, _ := strings.Cut(text, "\n")
	best, most := ',', 0
	for _, c := range "\t;|," {
		if n := strings.Count(line, string(c)); n > most {
			best, most = c, n
		}
	}
	return best
}
