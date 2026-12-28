// Package convert makes files readable for models that do not understand their
// format. Most models read plain text, PDF and a few kinds of images, but users
// send letters, spreadsheets and photos as large as their camera makes them.
//
//	a, err := agent.New[string](model, convert.Files(convert.Options{
//		Converters: map[string]convert.Converter{
//			"application/pdf": convert.Program(ws, "pdftotext", "-layout", "-", "-"),
//		},
//	}))
//	r, err := a.Run(ctx, "What does it cost?", agent.Attach(offer)) // a DOCX
//
// The option [Files] looks at the model of the run, converts only what that
// cannot read, and leaves the conversation as it is. [Text] converts a single
// document.
//
// This package has no PDF reader of its own: most models read PDF themselves,
// and for others a program such as pdftotext does it better. Images of the
// formats JPEG, PNG and GIF can be converted, and others when the program
// imports a decoder for the package image.
package convert

import (
	"archive/zip"
	"bytes"
	"cmp"
	"context"
	"errors"
	"fmt"
	"io"
	"maps"
	"net/http"
	"path"
	"slices"
	"strings"
	"unicode/utf8"

	"github.com/ventrion/dachs/llm"
)

const (
	defaultText = 200_000   // characters of a document that a model gets
	maxUnpacked = 64 << 20  // bytes that all parts of an archive may have together
	maxNodes    = 500_000   // elements and texts of a document that are read
	maxDepth    = 256       // elements inside of each other
	maxNesting  = 3         // files in files, such as the attachments of an e-mail
	maxParts    = 2_000     // slides, chapters, sheets, or parts of an e-mail
	maxCell     = 5_000     // characters of a cell in a table
	maxPlain    = 200 << 20 // bytes of a file that are looked at
	maxTag      = 4 << 20   // bytes between the tags of an XML document
)

// format is a kind of document that Text understands.
type format struct {
	// types are its media types, beginning with the usual one.
	types []string
	// names are file name extensions. They count if the media type says little.
	names []string
	// part is the file in an archive by which the format is recognized.
	part string
	// text is set if the file is readable as it is, too.
	text  bool
	write func(j *job, data []byte) error
}

const office = "application/vnd.openxmlformats-officedocument."

var formats []format

func init() { // e-mails contain documents, so a plain variable would refer to itself
	formats = []format{
		{types: []string{office + "wordprocessingml.document", office + "wordprocessingml.template", "application/vnd.ms-word.document.macroenabled.12"},
			names: []string{"docx", "dotx", "docm"}, part: "word/document.xml", write: (*job).word},
		{types: []string{office + "spreadsheetml.sheet", office + "spreadsheetml.template", "application/vnd.ms-excel.sheet.macroenabled.12"},
			names: []string{"xlsx", "xltx", "xlsm"}, part: "xl/workbook.xml", write: (*job).workbook},
		{types: []string{office + "presentationml.presentation", office + "presentationml.slideshow", office + "presentationml.template", "application/vnd.ms-powerpoint.presentation.macroenabled.12"},
			names: []string{"pptx", "ppsx", "potx", "pptm"}, part: "ppt/presentation.xml", write: (*job).slides},
		{types: []string{"application/epub+zip"}, names: []string{"epub"}, part: "META-INF/container.xml", write: (*job).book},
		{types: []string{"application/vnd.oasis.opendocument.text", "application/vnd.oasis.opendocument.spreadsheet", "application/vnd.oasis.opendocument.presentation"},
			names: []string{"odt", "ods", "odp"}, part: "content.xml", write: (*job).openDocument},
		{types: []string{"application/rtf", "text/rtf"}, names: []string{"rtf"}, write: (*job).rich},
		{types: []string{"message/rfc822"}, names: []string{"eml"}, write: (*job).mail},
		{types: []string{"application/x-ipynb+json"}, names: []string{"ipynb"}, write: (*job).notebook},
		{types: []string{"text/html", "application/xhtml+xml"}, names: []string{"html", "htm", "xhtml"}, text: true, write: (*job).page},
		{types: []string{"text/csv", "text/tab-separated-values"}, names: []string{"csv", "tsv"}, text: true, write: (*job).csv},
	}
}

// formatOf recognizes a document by its media type, its name or its contents.
// It returns nil if it is none of the formats.
func formatOf(f *llm.File) *format {
	mediaType := baseType(f.MediaType)
	for i, x := range formats {
		if slices.Contains(x.types, mediaType) {
			return &formats[i]
		}
	}
	if !vague[mediaType] {
		return nil
	}
	ext := strings.ToLower(strings.TrimPrefix(path.Ext(f.Name), "."))
	for i, x := range formats {
		if ext != "" && slices.Contains(x.names, ext) {
			return &formats[i]
		}
	}
	switch {
	case bytes.HasPrefix(f.Data, []byte(`{\rtf`)):
		return byName("rtf")
	case bytes.HasPrefix(f.Data, []byte("PK\x03\x04")):
		z, err := zip.NewReader(bytes.NewReader(f.Data), int64(len(f.Data)))
		if err != nil {
			return nil
		}
		for i, x := range formats {
			if x.part != "" && slices.ContainsFunc(z.File, func(z *zip.File) bool { return strings.EqualFold(z.Name, x.part) }) {
				return &formats[i]
			}
		}
	case mediaType != "text/plain" && looksLikeHTML(f.Data):
		return byName("html")
	}
	return nil
}

// vague has the media types that say little about a file, and those of old
// formats under which newer ones are often sent.
var vague = map[string]bool{
	"": true, "application/octet-stream": true, "application/zip": true, "application/x-zip-compressed": true, "text/plain": true,
	"application/json": true, "application/msword": true, "application/vnd.ms-excel": true, "application/vnd.ms-powerpoint": true,
}

func byName(ext string) *format {
	return &formats[slices.IndexFunc(formats, func(x format) bool { return slices.Contains(x.names, ext) })]
}

func looksLikeHTML(data []byte) bool {
	head := bytes.ToLower(bytes.TrimSpace(data[:min(len(data), 512)]))
	return bytes.HasPrefix(head, []byte("<!doctype html")) || bytes.HasPrefix(head, []byte("<html"))
}

// baseType returns a media type without parameters.
func baseType(mediaType string) string {
	t, _, _ := strings.Cut(mediaType, ";")
	return strings.ToLower(strings.TrimSpace(t))
}

// Text returns the text of a document as Markdown: of word processors,
// spreadsheets and presentations (DOCX, XLSX, PPTX, ODT, ODS, ODP), e-mails,
// e-books (EPUB), web pages, Jupyter notebooks, RTF and CSV. Any other text is
// returned as it is, converted to UTF-8 from UTF-16 or Windows-1252. What it
// does not understand, such as PDF, is an error that wraps
// [llm.ErrUnsupported].
//
// The result has at most limit characters, or 200,000 if that is 0. It says so
// if something was left out. Pictures, headers and footers are always left out.
func Text(ctx context.Context, f *llm.File, limit int) (string, error) {
	if limit <= 0 {
		limit = defaultText
	}
	j := &job{ctx: ctx, max: limit, unpack: maxUnpacked, nodes: maxNodes, out: &output{}}
	if err := j.file(f); err != nil {
		return "", err
	}
	text := strings.TrimSpace(j.out.String())
	if j.cut {
		text += "\n\n[The rest was left out, because the file is too long.]"
	}
	return text, nil
}

var errTooLarge = errors.New("the contents are too large")

// job is a conversion with its limits, which hold for everything it reads and
// writes together.
type job struct {
	ctx  context.Context
	out  *output
	max  int  // bytes to write
	full bool // nothing more can be written
	cut  bool // something was left out

	unpack  int64 // bytes that may still be unpacked
	nodes   int   // that may still be read
	nesting int   // of files
}

// output is the document written so far, or a piece of one.
type output struct {
	strings.Builder
	before int  // bytes written outside of this piece
	quoted int  // depth of quotations
	inside byte // of a cell of a table ('c'), or of an item of a list ('l')
	last   struct {
		item   bool // the last block was an item of a list
		quoted int
	}
}

// file writes a document of any kind.
func (j *job) file(f *llm.File) error {
	if len(f.Data) == 0 {
		return errors.New("the file is empty")
	}
	if len(f.Data) > maxPlain {
		return errTooLarge
	}
	x := formatOf(f)
	switch {
	case x != nil:
		if err := x.write(j, f.Data); err != nil {
			return err
		}
	case f.IsText() || baseType(f.MediaType) == "" && isText(f.Data):
		j.block(decodeText(f.Data))
	case bytes.HasPrefix(f.Data, []byte("\xd0\xcf\x11\xe0")):
		return llm.Unsupportedf("reading files of old or encrypted office formats")
	default:
		return llm.Unsupportedf("reading files of type %s", cmp.Or(baseType(f.MediaType), baseType(http.DetectContentType(f.Data))))
	}
	return context.Cause(j.ctx)
}

func orUnknown(mediaType string) string {
	if mediaType == "" {
		return "unknown"
	}
	return mediaType
}

// done reports whether going on is of no use.
func (j *job) done() bool { return j.full || j.ctx.Err() != nil }

// room is the number of bytes that can still be written.
func (j *job) room() int { return j.max - j.out.before - j.out.Len() }

// write adds text up to the limit.
func (j *job) write(s string) {
	if room := j.room(); len(s) > room {
		for room > 0 && !utf8.RuneStart(s[room]) {
			room--
		}
		s, j.full, j.cut = s[:max(room, 0)], true, true
	}
	j.out.WriteString(s)
}

// capture returns what fn writes instead of adding it to the document.
// inside says what it is for; what is inside of a cell stays that.
func (j *job) capture(inside byte, fn func()) string {
	outer := j.out
	if outer.inside == 'c' {
		inside = 'c'
	}
	j.out = &output{before: outer.before + outer.Len(), inside: inside}
	fn()
	text := j.out.String()
	j.out, j.full = outer, false // whoever adds the text finds out if there is no room
	return strings.TrimSpace(text)
}

// block adds a paragraph.
func (j *job) block(text string) { j.add(text, false) }

// listItem adds an item of a list. marker is a bullet or a number.
func (j *job) listItem(level int, marker, text string) {
	if text = strings.TrimSpace(text); text == "" {
		return
	}
	indent := strings.Repeat("  ", min(max(level, 0), 8))
	text = strings.ReplaceAll(text, "\n", "\n"+indent+"  ")
	text = strings.ReplaceAll(text, "\n"+indent+"  \n", "\n\n")
	j.add(indent+marker+" "+text, true)
}

func (j *job) heading(level int, text string) {
	if text = oneLine(text); text != "" {
		j.block(strings.Repeat("#", min(max(level, 1), 6)) + " " + text)
	}
}

func (j *job) add(text string, item bool) {
	if text = strings.Trim(text, "\n"); strings.TrimSpace(text) == "" || j.full {
		return
	}
	depth, last := min(j.out.quoted, 4), &j.out.last
	if quote := strings.Repeat("> ", depth); quote != "" {
		text = quote + strings.ReplaceAll(text, "\n", "\n"+quote)
	}
	switch {
	case j.out.Len() == 0:
	case item && (last.item || j.out.inside == 'l') && depth == last.quoted:
		j.write("\n")
	default:
		j.write("\n" + strings.TrimRight(strings.Repeat("> ", min(depth, last.quoted)), " ") + "\n")
	}
	last.item, last.quoted = item, depth
	j.write(text)
}

// fenced adds a block of code or of other text that is not Markdown.
func (j *job) fenced(language, text string) {
	if text = strings.Trim(text, "\n"); strings.TrimSpace(text) == "" {
		return
	}
	fence := "```"
	for strings.Contains(text, fence) && len(fence) < 20 {
		fence += "`"
	}
	j.block(fence + language + "\n" + text + "\n" + fence)
}

// table adds a table whose first row is the header. Columns without any text
// are left out.
func (j *job) table(rows [][]string) {
	filled := func(cell string) bool { return strings.TrimSpace(cell) != "" }
	rows = slices.DeleteFunc(rows, func(row []string) bool { return !slices.ContainsFunc(row, filled) })
	if j.out.inside == 'c' { // Markdown has no tables inside of tables
		for _, row := range rows {
			j.block(strings.Join(slices.Collect(func(yield func(string) bool) {
				for _, cell := range row {
					if filled(cell) && !yield(cell) {
						return
					}
				}
			}), "; "))
		}
		return
	}
	var used []bool
	for _, row := range rows {
		for i, cell := range row {
			if i >= len(used) {
				used = append(used, false)
			}
			used[i] = used[i] || filled(cell)
		}
	}
	var b strings.Builder
	for n, row := range rows {
		if b.Len() > j.room() {
			break // block notices that it is too long
		}
		columns := 0
		b.WriteString("|")
		for i, u := range used {
			if u {
				cell := ""
				if i < len(row) {
					cell = cellText(row[i])
				}
				b.WriteString(" " + cell + " |")
				columns++
			}
		}
		b.WriteString("\n")
		if n == 0 {
			b.WriteString("|" + strings.Repeat(" --- |", columns) + "\n")
		}
	}
	j.block(b.String())
}

// cellText makes text fit for a cell of a table.
func cellText(s string) string {
	s = strings.TrimSpace(s)
	if len(s) > maxCell {
		s = strings.ToValidUTF8(s[:maxCell], "") + "…"
	}
	return inCell.Replace(s)
}

var inCell = strings.NewReplacer("\r\n", "<br>", "\n\n", "<br>", "\n", "<br>", "\r", "<br>", "|", `\|`)

func oneLine(s string) string { return strings.Join(strings.Fields(s), " ") }

// archive is a document that consists of files in a ZIP archive.
type archive struct {
	j     *job
	files map[string]*zip.File
}

func (j *job) archive(data []byte) (*archive, error) {
	if bytes.HasPrefix(data, []byte("\xd0\xcf\x11\xe0")) {
		return nil, llm.Unsupportedf("reading files of old or encrypted office formats")
	}
	z, err := zip.NewReader(bytes.NewReader(data), int64(len(data)))
	if err != nil {
		return nil, fmt.Errorf("damaged file: %w", err)
	}
	a := &archive{j, make(map[string]*zip.File, len(z.File))}
	for _, f := range z.File {
		if name := partName(f.Name); a.files[name] == nil {
			a.files[name] = f
		}
	}
	return a, nil
}

// partName returns the name under which a part is found. Names of parts do not
// depend on the case.
func partName(name string) string {
	return strings.ToLower(strings.TrimPrefix(path.Clean("/"+name), "/"))
}

// open returns the contents of a part, or nil if there is none.
func (a *archive) open(name string) (io.ReadCloser, error) {
	f := a.files[partName(name)]
	if f == nil {
		return nil, nil
	}
	r, err := f.Open()
	if err != nil {
		return nil, fmt.Errorf("damaged file: %w", err)
	}
	return &part{r, a.j}, nil
}

// xml returns a part as a tree, or nil if there is none.
func (a *archive) xml(name string) (*node, error) {
	r, err := a.open(name)
	if r == nil || err != nil {
		return nil, err
	}
	defer r.Close()
	return a.j.xml(r)
}

// part reads from an archive until too much was unpacked or the context ends.
type part struct {
	io.ReadCloser
	j *job
}

func (p *part) Read(b []byte) (int, error) {
	if p.j.ctx.Err() != nil {
		return 0, context.Cause(p.j.ctx)
	}
	if p.j.unpack <= 0 {
		return 0, errTooLarge
	}
	n, err := p.ReadCloser.Read(b[:min(int64(len(b)), p.j.unpack)])
	p.j.unpack -= int64(n)
	return n, err
}

// relation is a reference of a part to another one or to an address.
type relation struct {
	kind   string // the last word of its type, such as "hyperlink"
	target string
}

// relations returns what a part of an office document refers to, by ID.
func (a *archive) relations(name string) (map[string]relation, error) {
	dir, base := path.Split(name)
	tree, err := a.xml(dir + "_rels/" + base + ".rels")
	if err != nil {
		return nil, err
	}
	all := map[string]relation{}
	for r := range tree.children("Relationship") {
		target := r.attr("Target")
		if r.attr("TargetMode") != "External" && !strings.HasPrefix(target, "/") {
			target = path.Join(dir, target)
		}
		all[r.attr("Id")] = relation{path.Base(r.attr("Type")), target}
	}
	return all, nil
}

func sortedKeys[V any](m map[string]V) []string { return slices.Sorted(maps.Keys(m)) }
