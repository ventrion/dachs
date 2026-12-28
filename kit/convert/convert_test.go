package convert_test

import (
	"archive/zip"
	"bytes"
	"context"
	"encoding/base64"
	"errors"
	"fmt"
	"strings"
	"testing"
	"unicode/utf16"

	"github.com/ventrion/dachs/kit/convert"
	"github.com/ventrion/dachs/llm"
)

// archive packs the parts of a document. They come as pairs of names and
// contents.
func archive(t testing.TB, parts ...string) []byte {
	t.Helper()
	var b bytes.Buffer
	z := zip.NewWriter(&b)
	for i := 0; i < len(parts); i += 2 {
		w, err := z.Create(parts[i])
		if err != nil {
			t.Fatal(err)
		}
		if _, err := w.Write([]byte(parts[i+1])); err != nil {
			t.Fatal(err)
		}
	}
	if err := z.Close(); err != nil {
		t.Fatal(err)
	}
	return b.Bytes()
}

const (
	wordNames  = `xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006" xmlns:wps="http://schemas.microsoft.com/office/word/2010/wordprocessingShape"`
	slideNames = `xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"`
	sheetNames = `xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"`
	openNames  = `xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0" xmlns:text="urn:oasis:names:tc:opendocument:xmlns:text:1.0" xmlns:table="urn:oasis:names:tc:opendocument:xmlns:table:1.0" xmlns:draw="urn:oasis:names:tc:opendocument:xmlns:drawing:1.0" xmlns:style="urn:oasis:names:tc:opendocument:xmlns:style:1.0" xmlns:xlink="http://www.w3.org/1999/xlink" xmlns:svg="urn:oasis:names:tc:opendocument:xmlns:svg-compatible:1.0" xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:presentation="urn:oasis:names:tc:opendocument:xmlns:presentation:1.0"`
	relation   = `http://schemas.openxmlformats.org/officeDocument/2006/relationships/`
)

func relations(all ...string) string { // ID, kind, target
	var b strings.Builder
	b.WriteString(`<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">`)
	for i := 0; i < len(all); i += 3 {
		mode := ""
		if strings.Contains(all[i+2], "://") {
			mode = ` TargetMode="External"`
		}
		fmt.Fprintf(&b, `<Relationship Id=%q Type=%q Target=%q%s/>`, all[i], relation+all[i+1], all[i+2], mode)
	}
	return b.String() + `</Relationships>`
}

// word returns a document with the given body and further parts.
func word(t testing.TB, body string, parts ...string) []byte {
	return archive(t, append([]string{"word/document.xml", `<?xml version="1.0" encoding="UTF-8"?><w:document ` + wordNames + `><w:body>` + body + `</w:body></w:document>`}, parts...)...)
}

func p(text string) string { return `<w:p><w:r><w:t>` + text + `</w:t></w:r></w:p>` }

// check converts a file and compares the result.
func check(t *testing.T, f *llm.File, want string) {
	t.Helper()
	got, err := convert.Text(t.Context(), f, 0)
	if err != nil {
		t.Fatal(err)
	}
	if want = strings.Trim(want, "\n"); got != want {
		t.Errorf("got:\n%s\n\nwant:\n%s", got, want)
	}
}

func named(name string, data []byte) *llm.File { return &llm.File{Name: name, Data: data} }

func TestWord(t *testing.T) {
	item := func(style, list, depth, text string) string {
		return `<w:p><w:pPr>` + style + `<w:numPr><w:ilvl w:val="` + depth + `"/><w:numId w:val="` + list + `"/></w:numPr></w:pPr><w:r><w:t>` + text + `</w:t></w:r></w:p>`
	}
	body := `<w:p><w:pPr><w:pStyle w:val="Titel"/></w:pPr><w:r><w:t>The </w:t></w:r><w:r><w:t xml:space="preserve">contract</w:t></w:r></w:p>` +
		`<w:p><w:pPr><w:pStyle w:val="Mine"/></w:pPr><w:r><w:t>Terms</w:t></w:r></w:p>` +
		`<w:p><w:r><w:t>Pay </w:t></w:r><w:del><w:r><w:delText>never </w:delText></w:r></w:del><w:ins><w:r><w:t>soon</w:t></w:r></w:ins>` +
		`<w:r><w:rPr><w:strike/></w:rPr><w:t>gone</w:t></w:r><w:r><w:rPr><w:strike w:val="0"/></w:rPr><w:tab/><w:t>here</w:t><w:br/><w:t>non</w:t><w:noBreakHyphen/><w:t>stop</w:t></w:r><w:r><w:footnoteReference w:id="2"/><w:endnoteReference w:id="3"/><w:commentReference w:id="4"/></w:r></w:p>` +
		`<w:p><w:hyperlink r:id="r1"><w:r><w:t>site</w:t></w:r></w:hyperlink><w:r><w:t>, </w:t></w:r><w:hyperlink r:id="r2"><w:r><w:t>bad</w:t></w:r></w:hyperlink><w:r><w:t>, </w:t></w:r><w:hyperlink w:anchor="x"><w:r><w:t>below</w:t></w:r></w:hyperlink></w:p>` +
		item("", "1", "0", "one") + item("", "1", "1", "one a") + item("", "1", "1", "one b") + item("", "1", "0", "two") + item("", "1", "1", "two a") +
		item("", "2", "0", "bullet") + item("", "3", "0", "again") + item("", "9", "0", "no such list") + item("", "4", "0", "unnumbered") +
		`<w:p><w:r><mc:AlternateContent><mc:Choice Requires="wps"><w:drawing><wp:docPr id="1" descr="A  chart"/><wps:txbx><w:txbxContent>` + p("In a box") + `</w:txbxContent></wps:txbx></w:drawing></mc:Choice><mc:Fallback>` + p("twice") + `</mc:Fallback></mc:AlternateContent></w:r></w:p>` +
		`<w:tbl><w:tr><w:tc>` + p("Item") + `</w:tc><w:tc>` + p("Price | net") + `</w:tc><w:tc/></w:tr>` +
		`<w:tr><w:tc><w:tcPr><w:vMerge w:val="restart"/></w:tcPr>` + p("Work") + p("Travel") + `</w:tc><w:tc><w:tbl><w:tr><w:tc>` + p("a") + `</w:tc><w:tc>` + p("b") + `</w:tc></w:tr></w:tbl></w:tc><w:tc/></w:tr>` +
		`<w:sdt><w:sdtContent><w:tr><w:tc><w:tcPr><w:vMerge/></w:tcPr>` + p("hidden") + `</w:tc><w:tc><w:tcPr><w:gridSpan w:val="2"/></w:tcPr>` + p("5") + `</w:tc></w:tr></w:sdtContent></w:sdt></w:tbl>` +
		`<w:tbl><w:tr><w:tc>` + p("Only a frame") + `</w:tc></w:tr></w:tbl>` +
		`<w:sdt><w:sdtPr><w:alias w:val="x"/></w:sdtPr><w:sdtContent>` + p("In a control") + `</w:sdtContent></w:sdt><w:sectPr/>`
	level := func(depth, format, text string) string {
		return `<w:lvl w:ilvl="` + depth + `"><w:start w:val="1"/><w:numFmt w:val="` + format + `"/><w:lvlText w:val="` + text + `"/></w:lvl>`
	}
	check(t, named("contract.docx", word(t, body,
		"word/_rels/document.xml.rels", relations("r1", "hyperlink", "https://example.com/a", "r2", "hyperlink", "javascript://x"),
		"word/styles.xml", `<w:styles `+wordNames+`><w:style w:styleId="Titel"><w:name w:val="Title"/></w:style><w:style w:styleId="H2"><w:name w:val="heading 2"/></w:style><w:style w:styleId="Mine"><w:name w:val="My own"/><w:basedOn w:val="H2"/></w:style></w:styles>`,
		"word/numbering.xml", `<w:numbering `+wordNames+`><w:abstractNum w:abstractNumId="7">`+level("0", "decimal", "%1.")+level("1", "lowerLetter", "%1.%2)")+`</w:abstractNum>`+
			`<w:abstractNum w:abstractNumId="8">`+level("0", "bullet", "")+`</w:abstractNum><w:abstractNum w:abstractNumId="9">`+level("0", "none", "")+`</w:abstractNum>`+
			`<w:num w:numId="1"><w:abstractNumId w:val="7"/></w:num><w:num w:numId="2"><w:abstractNumId w:val="8"/></w:num>`+
			`<w:num w:numId="3"><w:abstractNumId w:val="7"/><w:lvlOverride w:ilvl="0"><w:startOverride w:val="1"/></w:lvlOverride></w:num><w:num w:numId="4"><w:abstractNumId w:val="9"/></w:num></w:numbering>`,
		"word/footnotes.xml", `<w:footnotes `+wordNames+`><w:footnote w:id="0" w:type="separator">`+p("---")+`</w:footnote><w:footnote w:id="2">`+p("Within")+p("reason.")+`</w:footnote></w:footnotes>`,
		"word/endnotes.xml", `<w:endnotes `+wordNames+`><w:endnote w:id="3">`+p("The end.")+`</w:endnote></w:endnotes>`,
		"word/comments.xml", `<w:comments `+wordNames+`><w:comment w:id="4" w:author="Ann">`+p("Really?")+`</w:comment></w:comments>`,
	)), `
# The contract

## Terms

Pay soon~~gone~~	here
non-stop[^2][^e3][^c4]

[site](https://example.com/a), bad, below

1. one
  1.a) one a
  1.b) one b
2. two
  2.a) two a
- bullet
1. again

no such list

unnumbered

[Image: A chart]

In a box

| Item | Price \| net |
| --- | --- |
| Work<br>Travel | a; b |
|  | 5 |

Only a frame

In a control

[^2]: Within reason.

[^e3]: The end.

[^c4]: (comment by Ann) Really?
`)
}

func TestNumbers(t *testing.T) {
	var body strings.Builder
	for i := range 29 {
		fmt.Fprintf(&body, `<w:p><w:pPr><w:numPr><w:ilvl w:val="0"/><w:numId w:val="%d"/></w:numPr></w:pPr><w:r><w:t>x</w:t></w:r></w:p>`, i/29+1)
	}
	for format, want := range map[string]string{"lowerRoman": "xxix.", "upperRoman": "XXIX.", "upperLetter": "CC.", "chicago": "29."} {
		doc := word(t, body.String(), "word/numbering.xml", `<w:numbering `+wordNames+`><w:abstractNum w:abstractNumId="1"><w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="`+format+`"/><w:lvlText w:val="%1."/></w:lvl></w:abstractNum><w:num w:numId="1"><w:abstractNumId w:val="1"/></w:num></w:numbering>`)
		got, err := convert.Text(t.Context(), named("x.docx", doc), 0)
		if err != nil || !strings.HasSuffix(got, "\n"+want+" x") {
			t.Errorf("%s: %v\n%s", format, err, got)
		}
	}
}

// workbook has one sheet with the given rows.
func workbook(t testing.TB, rows string, parts ...string) []byte {
	return archive(t, append([]string{
		"xl/workbook.xml", `<workbook ` + sheetNames + `><sheets><sheet name="Data" sheetId="1" r:id="r1"/></sheets></workbook>`,
		"xl/_rels/workbook.xml.rels", relations("r1", "worksheet", "worksheets/sheet1.xml", "r2", "sharedStrings", "sharedStrings.xml"),
		"xl/worksheets/sheet1.xml", `<worksheet ` + sheetNames + `><sheetData>` + rows + `</sheetData></worksheet>`,
	}, parts...)...)
}

func TestWorkbook(t *testing.T) {
	styles := `<styleSheet ` + sheetNames + `><numFmts><numFmt numFmtId="170" formatCode="[$-407]dd/mm/yyyy;@"/><numFmt numFmtId="171" formatCode="[h]:mm"/><numFmt numFmtId="172" formatCode="0.0&quot;days&quot;\d_h"/><numFmt numFmtId="173" formatCode="0.0%"/><numFmt numFmtId="174" formatCode="&quot;open"/><numFmt numFmtId="175" formatCode="[red"/></numFmts><cellXfs>`
	for _, id := range []int{0, 14, 22, 21, 170, 171, 172, 173, 9, 174, 175} {
		styles += fmt.Sprintf(`<xf numFmtId="%d"/>`, id)
	}
	styles += `</cellXfs></styleSheet>`
	shared := `<sst ` + sheetNames + `><si><t>Name</t></si><si><r><t>Rich </t></r><r><rPr/><t>text</t></r><rPh><t>no</t></rPh></si></sst>`
	data := workbook(t, `<row r="1"><c r="B1" t="s"><v>0</v></c><c r="XFD1" t="s"><v>1</v></c></row><row r="2"/>`+
		`<row r="3"><c r="B3"><v>0.30000000000000004</v></c><c r="XFD3" t="inlineStr"><is><t>a|b</t></is></c></row>`+
		`<row r="4"><c r="B4" s="1"><v>45356</v></c><c r="XFD4" s="2"><v>45356.75</v></c></row>`+
		`<row r="5"><c r="B5" s="3"><v>0.5</v></c><c r="XFD5" s="4"><v>45356</v></c></row>`+
		`<row r="6"><c r="B6" s="5"><v>1.0625</v></c><c r="XFD6" s="6"><v>3</v></c></row>`+
		`<row r="7"><c r="B7" s="7"><v>0.125</v></c><c r="XFD7" s="8"><v>1</v></c></row>`+
		`<row r="8"><c r="B8" t="b"><v>1</v></c><c r="XFD8" t="b"><v>0</v></c></row>`+
		`<row r="9"><c r="B9" t="e"><v>#DIV/0!</v></c><c r="XFD9" t="str"><f>A1</f><v>calculated</v></c></row>`+
		`<row r="10"><c r="B10"><f>SUM(A1:A9)</f></c><c r="XFD10" t="s"><v>99</v></c></row>`+
		`<row r="11"><c r="B11"><v>1E+30</v></c><c r="XFD11"><v>12345678901234</v></c></row>`+
		`<row r="12"><c r="B12" s="5"><v>-0.5</v></c><c r="XFD12"><v>odd</v></c></row>`+
		`<row r="13"><c r="B13" s="9"><v>7</v></c><c r="XFD13" s="10"><v>8</v></c></row><row><c><v>1</v></c></row>`,
		"xl/sharedStrings.xml", shared, "xl/styles.xml", styles)
	check(t, named("numbers.xlsx", data), `
## Data

|  | Name | Rich text |
| --- | --- | --- |
|  | 0.3 | a\|b |
|  | 2024-03-05 | 2024-03-05 18:00 |
|  | 12:00 | 2024-03-05 |
|  | 25:30:00 | 3 |
|  | 12.5% | 100% |
|  | TRUE | FALSE |
|  | #DIV/0! | calculated |
|  | =SUM(A1:A9) |  |
|  | 1e+30 | 12345678901234 |
|  | -12:00:00 | odd |
|  | 7 | 8 |
| 1 |  |  |
`)

	check(t, named("old.xlsx", archive(t,
		"xl/workbook.xml", `<workbook `+sheetNames+`><workbookPr date1904="1"/><sheets><sheet name="A" r:id="r1"/><sheet name="B" state="hidden" r:id="r2"/><sheet name="Chart" r:id="r3"/></sheets></workbook>`,
		"xl/_rels/workbook.xml.rels", relations("r1", "worksheet", "/xl/a.xml", "r2", "worksheet", "b.xml", "r3", "chartsheet", "c.xml"),
		"xl/a.xml", `<worksheet `+sheetNames+`><sheetData><row><c s="0"><v>1</v></c></row></sheetData></worksheet>`,
		"xl/b.xml", `<worksheet `+sheetNames+`/>`,
		"xl/styles.xml", `<styleSheet `+sheetNames+`><cellXfs><xf numFmtId="14"/></cellXfs></styleSheet>`,
	)), `
## A

| 1904-01-02 |
| --- |

## B (hidden)

(empty)
`)
}

func deck(t testing.TB) []byte {
	shape := func(kind, body string) string {
		return `<p:sp><p:nvSpPr><p:cNvPr id="2" name="x"/><p:cNvSpPr/><p:nvPr><p:ph type="` + kind + `"/></p:nvPr></p:nvSpPr><p:spPr/><p:txBody><a:bodyPr/>` + body + `</p:txBody></p:sp>`
	}
	text := func(props, s string) string {
		return `<a:p>` + props + `<a:r><a:rPr/><a:t>` + s + `</a:t></a:r></a:p>`
	}
	slide := func(attrs, shapes string) string {
		return `<p:sld ` + slideNames + attrs + `><p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr/>` + shapes + `</p:spTree></p:cSld></p:sld>`
	}
	return archive(t,
		"[Content_Types].xml", `<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/><Override PartName="/ppt/slides/one.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/><Override PartName="/ppt/slides/two.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/></Types>`,
		"_rels/.rels", relations("r1", "officeDocument", "ppt/presentation.xml"),
		"ppt/presentation.xml", `<p:presentation `+slideNames+`><p:sldIdLst><p:sldId id="256" r:id="r2"/><p:sldId id="257" r:id="r1"/></p:sldIdLst><p:sldSz cx="9144000" cy="6858000"/><p:notesSz cx="6858000" cy="9144000"/></p:presentation>`,
		"ppt/_rels/presentation.xml.rels", relations("r1", "slide", "slides/two.xml", "r2", "slide", "slides/one.xml"),
		"ppt/slides/one.xml", slide("", shape("title", text("", "Our plan"))+
			shape("body", text("", "First")+text(`<a:pPr lvl="1"/>`, "Detail")+text(`<a:pPr><a:buNone/></a:pPr>`, "Plain")+`<a:p/>`+text(`<a:pPr><a:buAutoNum type="arabicPeriod"/></a:pPr>`, "Step")+text(`<a:pPr><a:buAutoNum type="arabicPeriod"/></a:pPr>`, "Next"))+
			`<p:grpSp><p:nvGrpSpPr><p:cNvPr id="7" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr/><p:pic><p:nvPicPr><p:cNvPr id="4" name="p" descr="Our office"/><p:cNvPicPr/><p:nvPr/></p:nvPicPr><p:blipFill/><p:spPr/></p:pic></p:grpSp>`+
			`<p:graphicFrame><p:nvGraphicFramePr><p:cNvPr id="5" name="t"/><p:cNvGraphicFramePr/><p:nvPr/></p:nvGraphicFramePr><p:xfrm><a:off x="0" y="0"/><a:ext cx="4000000" cy="1000000"/></p:xfrm><a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/table"><a:tbl><a:tblPr/><a:tblGrid><a:gridCol w="2000000"/><a:gridCol w="2000000"/></a:tblGrid><a:tr h="370840"><a:tc><a:txBody><a:bodyPr/>`+text("", "Year")+`</a:txBody></a:tc><a:tc><a:txBody><a:bodyPr/>`+text("", "Sales")+`</a:txBody></a:tc></a:tr><a:tr h="370840"><a:tc><a:txBody><a:bodyPr/>`+text("", "2024")+`</a:txBody></a:tc><a:tc><a:txBody><a:bodyPr/>`+text("", "7")+`</a:txBody></a:tc></a:tr></a:tbl></a:graphicData></a:graphic></p:graphicFrame>`+
			shape("sldNum", text("", "1"))),
		"ppt/slides/_rels/one.xml.rels", relations("r1", "notesSlide", "../notes/n1.xml", "r2", "diagramData", "../diagrams/d1.xml"),
		"ppt/notes/n1.xml", `<p:notes `+slideNames+`><p:cSld><p:spTree>`+shape("sldImg", "")+shape("body", text("", "Speak slowly."))+shape("sldNum", text("", "1"))+`</p:spTree></p:cSld></p:notes>`,
		"ppt/diagrams/d1.xml", `<dgm:dataModel xmlns:dgm="d" xmlns:a="a"><dgm:ptLst><dgm:pt><dgm:t><a:p><a:r><a:t>Plan</a:t></a:r></a:p></dgm:t></dgm:pt></dgm:ptLst></dgm:dataModel>`,
		"ppt/slides/two.xml", slide(` show="0"`, `<p:sp><p:nvSpPr><p:cNvPr id="2" name="x"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr><p:spPr/><p:txBody><a:bodyPr/><a:p><a:r><a:rPr><a:hlinkClick r:id="r9"/></a:rPr><a:t>Write to us</a:t></a:r><a:br/><a:fld id="{1}" type="x"><a:t>today</a:t></a:fld></a:p></p:txBody></p:sp>`),
		"ppt/slides/_rels/two.xml.rels", relations("r9", "hyperlink", "https://example.com/contact"),
	)
}

func TestSlides(t *testing.T) {
	check(t, named("plan.pptx", deck(t)), `
## Slide 1: Our plan

- First
  - Detail

Plain

1. Step
2. Next

[Image: Our office]

| Year | Sales |
| --- | --- |
| 2024 | 7 |

Notes: Speak slowly.

- Plan

## Slide 2 (hidden)

[Write to us](https://example.com/contact)
today
`)
}

func open(t testing.TB, kind, styles, body string, parts ...string) []byte {
	return archive(t, append([]string{"mimetype", "application/vnd.oasis.opendocument." + kind,
		"content.xml", `<office:document-content ` + openNames + `><office:automatic-styles>` + styles + `</office:automatic-styles><office:body>` + body + `</office:body></office:document-content>`}, parts...)...)
}

func TestOpenDocument(t *testing.T) {
	check(t, named("letter.odt", open(t, "text",
		`<style:style style:name="P1" style:parent-style-name="Title"/><text:list-style style:name="L1"><text:list-level-style-number text:level="1" style:num-format="1"/><text:list-level-style-bullet text:level="2"/></text:list-style>`,
		`<office:text><text:tracked-changes><text:p>old</text:p></text:tracked-changes><text:p text:style-name="P1">A letter</text:p><text:h text:outline-level="2">Part
			one</text:h><text:p>Two<text:s text:c="2"/>words<text:tab/>and <text:span>more<text:line-break/>lines</text:span> <text:a xlink:href="https://example.com">here</text:a><text:note><text:note-citation>1</text:note-citation><text:note-body><text:p>A note.</text:p></text:note-body></text:note><office:annotation><dc:creator>Bob</dc:creator><dc:date>2024</dc:date><text:p>Hm.</text:p></office:annotation></text:p>
			<text:list text:style-name="L1"><text:list-item><text:p>one</text:p><text:list><text:list-item><text:p>inner</text:p></text:list-item></text:list></text:list-item><text:list-item><text:p>two</text:p></text:list-item></text:list>
			<text:section><text:p>Look: <draw:frame><draw:image xlink:href="x.png"/><svg:desc>A cat</svg:desc></draw:frame><draw:frame><draw:text-box><text:p>In a box</text:p></draw:text-box></draw:frame></text:p></text:section>
			<table:table><table:table-header-rows><table:table-row><table:table-cell><text:p>A</text:p></table:table-cell><table:table-cell><text:p>B</text:p><text:p>C</text:p></table:table-cell></table:table-row></table:table-header-rows><table:table-row><table:table-cell table:number-columns-repeated="2"><text:p>x</text:p></table:table-cell></table:table-row></table:table></office:text>`)), `
# A letter

## Part one

Two  words	and more
lines [here](https://example.com)[^1] [Comment by Bob: Hm.]

1. one
  - inner
2. two

Look:

[Image: A cat]

In a box

| A | B<br>C |
| --- | --- |
| x | x |

[^1]: A note.
`)

	cell := func(attrs, s string) string {
		return `<table:table-cell ` + attrs + `><text:p>` + s + `</text:p></table:table-cell>`
	}
	check(t, named("table.ods", open(t, "spreadsheet", "", `<office:spreadsheet><table:table table:name="Costs"><table:table-row>`+cell("", "Name")+`<table:table-cell table:number-columns-repeated="3"/>`+cell("", "Sum")+`<table:table-cell table:number-columns-repeated="16379"/></table:table-row>`+
		`<table:table-row-group><table:table-row table:number-rows-repeated="2">`+cell("", "same")+`<table:covered-table-cell table:number-columns-repeated="3"/>`+cell("", "1")+`</table:table-row></table:table-row-group><table:table-row table:number-rows-repeated="1048573"><table:table-cell table:number-columns-repeated="16384"/></table:table-row></table:table></office:spreadsheet>`)), `
## Costs

| Name | Sum |
| --- | --- |
| same | 1 |
| same | 1 |
`)

	check(t, named("talk.odp", open(t, "presentation", "", `<office:presentation><draw:page draw:name="page1"><draw:frame presentation:class="title"><draw:text-box><text:p>Hello</text:p></draw:text-box></draw:frame><draw:custom-shape><text:p>A shape</text:p></draw:custom-shape><draw:frame><table:table><table:table-row>`+cell("", "a")+cell("", "b")+`</table:table-row></table:table></draw:frame><draw:frame presentation:class="title"><draw:text-box><text:p>Subtitle</text:p></draw:text-box></draw:frame><presentation:notes><draw:page-thumbnail/><draw:frame presentation:class="page-number"><draw:text-box><text:p>1</text:p></draw:text-box></draw:frame><draw:frame><draw:text-box><text:p>Smile.</text:p></draw:text-box></draw:frame></presentation:notes></draw:page></office:presentation>`)), `
## Slide 1: Hello

A shape

| a | b |
| --- | --- |

Subtitle

Notes: Smile.
`)

	_, err := convert.Text(t.Context(), named("secret.odt", open(t, "text", "", "", "META-INF/manifest.xml", `<m:manifest xmlns:m="m"><m:file-entry><m:encryption-data/></m:file-entry></m:manifest>`)), 0)
	if !errors.Is(err, llm.ErrUnsupported) {
		t.Error(err)
	}
}

func TestBook(t *testing.T) {
	parts := []string{
		"META-INF/container.xml", `<container><rootfiles><rootfile full-path="OPS/book.opf"/></rootfiles></container>`,
		"OPS/book.opf", `<package xmlns:dc="dc"><metadata><dc:title>Tales</dc:title></metadata><manifest><item id="c1" href="text/one%20.xhtml"/><item id="c2" href="two.xhtml"/></manifest><spine><itemref idref="c2"/><itemref idref="c1"/><itemref idref="c3"/></spine></package>`,
		"OPS/text/one .xhtml", `<html><head><title>x</title></head><body><h2>The end</h2><p>Gone&nbsp;for good.</p></body></html>`,
		"OPS/two.xhtml", `<?xml version="1.0"?><html><body><h2>Begin</h2><p>Once upon a time <a href="one.xhtml">later</a>.</p></body></html>`,
	}
	check(t, named("tales.epub", archive(t, parts...)), `
# Tales

## Begin

Once upon a time later.

## The end

Gone for good.
`)
	_, err := convert.Text(t.Context(), named("x.epub", archive(t, append(parts, "META-INF/encryption.xml", `<encryption><EncryptedData><CipherData><CipherReference URI="OPS/two.xhtml"/></CipherData></EncryptedData></encryption>`)...)), 0)
	if !errors.Is(err, llm.ErrUnsupported) || !strings.Contains(err.Error(), "copy protection") {
		t.Error(err)
	}
}

func TestPage(t *testing.T) {
	for _, tc := range []struct{ name, html, want string }{
		{"title", "<!DOCTYPE html><html><head><title>A &amp; B</title><style>p{}</style><script>if (a < b) document.write('<p>no</p>')</script></head><body><p>x</body>", "# A & B\n\nx"},
		{"title and heading", "<title>no</title><h1>Yes</h1>", "# Yes"},
		{"spaces", "<p>  one\n\n two <b>  bold </b><i>it</i><br>next <code>a  b</code> <s>old</s>  </p>", "one two **bold** *it*\nnext `a b` ~~old~~"},
		{"loose text", "before<p>inside</p>after <a href=https://x.org/a?b=1&amp;c=2>link</a>", "before\n\ninside\n\nafter [link](https://x.org/a?b=1&c=2)"},
		{"links", `<a href="javascript:x">a</a> <a href="/b">b</a> <a href="https://x.org">https://x.org</a> <a href="mailto:a@b.c">write</a> <a href="https://x.org"></a> <a href="https://x.org/(1)">c</a>`, "a b https://x.org [write](mailto:a@b.c) c"},
		{"unclosed", "<ul><li>one<li>two<ul><li>in</ul><li>three</ul><p>a<p>b<div>c</div>", "- one\n- two\n  - in\n- three\n\na\n\nb\n\nc"},
		{"numbered", `<ol start="3"><li><p>a</p><p>b</p></li><li>c</ol>`, "3. a\n\n  b\n4. c"},
		{"overlap", "<b><p>x</b> y</p></div></span> z", "x\n\ny z"},
		{"code", "<pre><code class=\"hl language-go x\">func a() {\n\treturn `x` // ```\n}</code></pre>", "````go\nfunc a() {\n\treturn `x` // ```\n}\n````"},
		{"quote", "<p>a</p><blockquote><p>b</p><blockquote>c</blockquote><p>d</blockquote>e", "a\n\n> b\n>\n> > c\n>\n> d\n\ne"},
		{"hidden", `<p style="display: none">no</p><span hidden>no</span><p>yes<b style="VISIBILITY:hidden">no</b></p><!-- no --><template>no</template><svg><text>no</text></svg>`, "yes"},
		{"image", `<img src=x alt="A  cat"><img src=y>`, "[Image: A cat]"},
		{"table", "<table><caption>Prices</caption><thead><tr><th>a<th>b</thead><tr><td colspan=2>x<tr hidden><td>1<td>2</tr><tr><td>1<br>2<td><ul><li>c<li>d</ul></table>", "Prices\n\n| a | b |\n| --- | --- |\n| x |  |\n| 1<br>2 | - c<br>- d |"},
		{"layout", "<table><tr><td><table><tr><td>a<td>b</table><td><p>c<p>d</table><table><tr><td>only</table>", "| a | b |\n| --- | --- |\n\nc\n\nd\n\nonly"},
		{"line", "a<hr/>b<dl><dt>t<dd>d<dt>u<dd>e</dl>", "a\n\n---\n\nb\n\nt\n\nd\n\nu\n\ne"},
		{"not tags", "<p>1 < 2 && 3 <> 4</p><", "1 < 2 && 3 <> 4\n\n<"},
		{"broken", "<p>a<!-- never closed <p>b", "a"},
		{"cut tag", "<p>a</p><a href=\"x", "a"},
		{"cut name", "<p>a</p><di", "a"},
		{"open script", "a<script>var b", "a"},
		{"textarea", "<textarea>a <b> c</textarea>", "a <b> c"},
	} {
		t.Run(tc.name, func(t *testing.T) { check(t, llm.Data([]byte(tc.html), "text/html"), tc.want) })
	}
}

func wide(s string, big, mark bool) []byte {
	var out []byte
	if mark {
		s = "\uFEFF" + s
	}
	for _, u := range utf16.Encode([]rune(s)) {
		if big {
			out = append(out, byte(u>>8), byte(u))
		} else {
			out = append(out, byte(u), byte(u>>8))
		}
	}
	return out
}

func TestEncodings(t *testing.T) {
	const text = "Grüße, 5 € – 😀 done"
	for name, data := range map[string][]byte{
		"UTF-8": []byte(text), "UTF-8 with mark": []byte("\uFEFF" + text),
		"UTF-16LE": wide(text, false, true), "UTF-16BE": wide(text, true, true),
		"UTF-16LE without mark": wide(text, false, false), "UTF-16BE without mark": wide(text, true, false),
	} {
		t.Run(name, func(t *testing.T) {
			check(t, llm.Data(data, "text/plain"), text)
			check(t, named("", data), text)
		})
	}
	check(t, llm.Data([]byte("Gr\xfc\xdfe, 5 \x80 \x96 \x9f"), "text/plain"), "Grüße, 5 € – Ÿ")
	check(t, llm.Data([]byte("<meta charset='iso-8859-15'><p>5 \xa4 \xe9"), "text/html"), "5 € é")
	check(t, llm.Data(wide("<meta charset='utf-16'><p>é</p>", false, true), "text/html"), "é")
	check(t, llm.Data([]byte("<?xml version='1.0' encoding='windows-1252'?><p>\x93q\x94</p>"), "text/html"), "“q”")
	if _, err := convert.Text(t.Context(), llm.Data([]byte("<meta charset=koi8-r><p>\xc1"), "text/html"), 0); !errors.Is(err, llm.ErrUnsupported) {
		t.Error(err)
	}
}

func TestTables(t *testing.T) {
	check(t, llm.Data([]byte("Name;Price\nTea;\"1,5\"\n\"a\nb\";2;more\n\n"), "text/csv"), "| Name | Price |  |\n| --- | --- | --- |\n| Tea | 1,5 |  |\n| a<br>b | 2 | more |")
	check(t, llm.Data([]byte("a\tb,c\n1\t2"), "text/tab-separated-values"), "| a | b,c |\n| --- | --- |\n| 1 | 2 |")
	check(t, named("x.csv", []byte("a \"quoted\" b,c\n")), "| a \"quoted\" b | c |\n| --- | --- |")
}

func TestMail(t *testing.T) {
	doc := base64.StdEncoding.EncodeToString(word(t, p("From the attachment")))
	mail := strings.ReplaceAll(`From: =?iso-8859-1?q?J=F6rg?= <j@example.com>
To: ann@example.com
Subject: =?UTF-8?B?R3LDvMOfZQ==?=
Date: Tue, 05 Mar 2024 10:00:00 +0100
Received: by nobody
Content-Type: multipart/mixed; boundary="mixed"

--mixed
Content-Type: multipart/alternative; boundary="alt"

--alt
Content-Type: text/plain; charset=utf-8

plain version
--alt
Content-Type: text/html; charset=iso-8859-1
Content-Transfer-Encoding: quoted-printable

<p>Sch=F6ne <b>version</b></p>
--alt
Content-Type: text/calendar

BEGIN:VCALENDAR
--alt--
--mixed
Content-Type: application/octet-stream; name="=?utf-8?q?ang=C3=A4bot.docx?="
Content-Disposition: attachment
Content-Transfer-Encoding: base64

`+doc+`
--mixed
Content-Type: image/png
Content-Disposition: attachment; filename=cat.png
Content-Transfer-Encoding: base64

iVBORw0KGgo=
--mixed
Content-Type: image/png
Content-Id: <logo>

x
--mixed
Content-Type: message/rfc822

From: carl@example.com
Subject: older

older text
--mixed
Content-Type: application/vnd.openxmlformats-officedocument.wordprocessingml.document; name=bad.docx

broken
--mixed--
`, "\n", "\r\n")
	check(t, named("mail.eml", []byte(mail)), `
From: Jörg <j@example.com>
To: ann@example.com
Date: Tue, 05 Mar 2024 10:00:00 +0100
Subject: Grüße

Schöne **version**

## Attachment without a name (text/calendar, 15 bytes)

BEGIN:VCALENDAR

## Attachment angäbot.docx (application/octet-stream, `+fmt.Sprint(base64.StdEncoding.DecodedLen(len(doc))-strings.Count(doc, "="))+` bytes)

From the attachment

## Attachment cat.png (image/png, 8 bytes)

## Attachment without a name (message/rfc822, 52 bytes)

From: carl@example.com
Subject: older

older text

## Attachment bad.docx (application/vnd.openxmlformats-officedocument.wordprocessingml.document, 6 bytes)

(It cannot be read: damaged file: zip: not a valid zip file)
`)

	check(t, named("x.eml", []byte("Subject: a\n\nplain\n")), "Subject: a\n\nplain")
	for name, mail := range map[string]string{
		"not a mail":       "no header",
		"encoding":         "Subject: a\nContent-Type: text/plain; charset=big5\n\nx",
		"all alternatives": "Content-Type: multipart/alternative; boundary=b\n\n--b\nContent-Type: text/html; charset=big5\n\nx\n--b--\n",
	} {
		if text, err := convert.Text(t.Context(), named("x.eml", []byte(mail)), 0); err == nil {
			t.Error(name, text)
		}
	}
}

func TestNotebook(t *testing.T) {
	check(t, named("work.ipynb", []byte(`{"metadata":{"language_info":{"name":"python"}},"cells":[
		{"cell_type":"markdown","source":["# Work\n","text"]},
		{"cell_type":"code","source":"print(1)","outputs":[{"output_type":"stream","text":["1\n"]},{"data":{"image/png":"aaaa","text/plain":["<Figure>"]}},{"data":{"text/markdown":"**md**","text/plain":"md"}},{"ename":"ValueError","evalue":"\u001b[31mbad\u001b[0m","traceback":["long"]}]},
		{"cell_type":"code","source":[]}]}`)), "# Work\ntext\n\n```python\nprint(1)\n```\n\n```\n1\n```\n\n```\n<Figure>\n```\n\n[Image]\n\n**md**\n\nError: ValueError: bad")
	check(t, named("work.ipynb", []byte(`{"metadata":{"kernelspec":{"language":"R"}},"cells":[{"cell_type":"code","source":"x","outputs":[{"text":"`+strings.Repeat("y", 20_000)+`"}]}]}`)), "```R\nx\n```\n\n```\n"+strings.Repeat("y", 10_000)+"\n[…]\n```")
	for _, bad := range []string{`{`, `{"cells":3}`, `{"worksheets":[]}`, `{"cells":[{"source":["a", 3]}]}`} {
		if text, err := convert.Text(t.Context(), named("x.ipynb", []byte(bad)), 0); err == nil {
			t.Error(bad, text)
		}
	}
}

func TestRich(t *testing.T) {
	check(t, named("letter.rtf", []byte(`{\rtf1\ansi\ansicpg1252\uc1{\fonttbl{\f0\fcharset0 Arial;}{\f1\fcharset2 Symbol;}}{\colortbl;\red0;}{\*\generator Test 1.0;}{\info{\title no}}
{\header head\par}\pard\outlinelevel0 The \b title\b0\par
\pard Gr\'fc\'dfe, \u8364? \u55357?\u56832? \{x\}\~y\_z \ldblquote q\rdblquote\line next{\v hidden}\par
{\listtext\f1\'b7\tab}item\par
{\field{\*\fldinst HYPERLINK "https://x.org"}{\fldrslt link}}{\pict\bin5 }}}}}\pngblip 00ff}\par
{\*\shpinst{\shptxt boxed\par}}
\trowd\intbl a\cell b\par c\cell\row\trowd\intbl 1\cell 2\cell\row
\pard after{\object{\*\objdata 00}{\result shown}}\
last}`)), "# The title\n\nGrüße, € 😀 {x} y-z “q”\nnext\n\n- item\n\nlink\n\nboxed\n\n| a | b<br>c |\n| --- | --- |\n| 1 | 2 |\n\naftershown\n\nlast")
	check(t, llm.Data([]byte(`{\rtf1 {\f1 a}\intbl x\cell`), "text/rtf"), "| ax |\n| --- |") // a table that never ends
	for name, doc := range map[string]string{
		"cyrillic": `{\rtf1{\fonttbl{\f0\fcharset204 Arial;}}\f0 \'e0}`,
		"depth":    `{\rtf1` + strings.Repeat("{", 2000),
	} {
		if text, err := convert.Text(t.Context(), named("x.rtf", []byte(doc)), 0); err == nil {
			t.Error(name, text)
		}
	}
	if _, err := convert.Text(t.Context(), named("x.rtf", []byte("hello")), 0); err == nil {
		t.Error("not RTF")
	}
}

// Formats are recognized by the contents if nothing else tells.
func TestRecognize(t *testing.T) {
	docx := word(t, p("hello"))
	for _, f := range []*llm.File{
		named("", docx), llm.Data(docx, "application/zip"), llm.Data(docx, "application/msword"), named("letter.DOCX", docx),
		llm.Data(docx, "application/vnd.openxmlformats-officedocument.wordprocessingml.document; x=y"),
		named("", []byte(`{\rtf1 hello}`)), named("", []byte("<!DOCTYPE HTML><p>hello")), named("", []byte("hello")),
		named("", workbookless(t)),
	} {
		if text, err := convert.Text(t.Context(), f, 0); err != nil || !strings.Contains(text, "hello") {
			t.Errorf("%s %s: %q, %v", f.MediaType, f.Name, text, err)
		}
	}
	for name, f := range map[string]*llm.File{
		"pdf": named("a.pdf", []byte("%PDF-1.7\x00")), "old": named("a.doc", []byte("\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1")), "old with a new name": named("a.docx", []byte("\xd0\xcf\x11\xe0")),
		"zip": llm.Data(archive(t, "a.txt", "x"), "application/zip"), "damaged zip": named("", []byte("PK\x03\x04")), "image": llm.Data([]byte("x"), "image/png"),
	} {
		if text, err := convert.Text(t.Context(), f, 0); !errors.Is(err, llm.ErrUnsupported) {
			t.Error(name, text, err)
		}
	}
	for _, f := range []*llm.File{named("a.docx", archive(t, "x", "y")), named("a.xlsx", archive(t, "x", "y")), named("a.pptx", archive(t, "x", "y")), named("a.odt", archive(t, "x", "y")), named("a.epub", archive(t, "x", "y")), named("a.txt", nil), named("a.docx", []byte("x"))} {
		if text, err := convert.Text(t.Context(), f, 0); err == nil || errors.Is(err, llm.ErrUnsupported) {
			t.Error(f.Name, text, err)
		}
	}
}

func workbookless(t testing.TB) []byte {
	return open(t, "text", "", `<office:text><text:p>hello</text:p></office:text>`)
}

func TestLimits(t *testing.T) {
	long := strings.Repeat("ä", 1000)
	row := `<row><c t="str"><v>` + strings.Repeat("x", 50) + `</v></c></row>`
	files := map[string]*llm.File{
		"docx": named("a.docx", word(t, strings.Repeat(p(long), 10))), "txt": llm.Data([]byte(strings.Repeat(long, 10)), "text/plain"),
		"xlsx": named("a.xlsx", workbook(t, strings.Repeat(row, 500))), "csv": llm.Data([]byte(strings.Repeat("a,b,c\n", 5000)), "text/csv"),
		"html": llm.Data([]byte("<table><tr><td>a<td>b"+strings.Repeat("<tr><td>"+long+"<td>x", 50)), "text/html"),
		"list": llm.Data([]byte("<ul>"+strings.Repeat("<li>"+long, 50)), "text/html"),
		"ods":  named("a.ods", open(t, "spreadsheet", "", `<office:spreadsheet><table:table>`+strings.Repeat(`<table:table-row table:number-rows-repeated="1000"><table:table-cell table:number-columns-repeated="1000"><text:p>x</text:p></table:table-cell></table:table-row>`, 100)+`</table:table></office:spreadsheet>`)),
		"rtf":  named("a.rtf", []byte(`{\rtf1 `+strings.Repeat(`word\par `, 5000))), "pptx": named("a.pptx", deck(t)),
		"mail": named("a.eml", []byte("Subject: a\n\n"+strings.Repeat("b\n", 5000))),
	}
	for name, f := range files {
		limit := 5000
		if name == "pptx" {
			limit = 60
		}
		text, err := convert.Text(t.Context(), f, limit)
		if cut := "\n\n[The rest was left out, because the file is too long.]"; err != nil || len(text) > limit+len(cut) || len(text) < limit/3 || !strings.HasSuffix(text, cut) || strings.Contains(text, "\uFFFD") {
			t.Errorf("%s: %d characters, %v, %s", name, len(text), err, text[max(0, len(text)-80):])
		}

		// It stops when nobody waits for it.
		ctx, cancel := context.WithCancelCause(t.Context())
		stop := errors.New("stop")
		cancel(stop)
		if text, err := convert.Text(ctx, f, 0); !errors.Is(err, stop) {
			t.Errorf("%s: canceled, but %v %.50s", name, err, text)
		}
	}
	// A result that just fits is not cut.
	if text, err := convert.Text(t.Context(), llm.Data([]byte("12345"), "text/plain"), 5); text != "12345" || err != nil {
		t.Error(text, err)
	}
}

// Files that are made to do harm.
func TestBombs(t *testing.T) {
	zeros := strings.Repeat(" ", 80<<20)
	for name, tc := range map[string]struct {
		file *llm.File
		want string // in the error, or the text
	}{
		"huge part":       {named("a.epub", archive(t, "META-INF/container.xml", `<container><rootfile full-path="a.opf"/></container>`, "a.opf", `<package><manifest><item id="a" href="a.html"/></manifest><spine><itemref idref="a"/></spine></package>`, "a.html", zeros)), "too large"},
		"huge text":       {named("a.docx", word(t, p("a")+zeros)), "too large"},
		"huge tag":        {named("a.docx", word(t, `<w:p `+strings.Repeat(`a="" `, 1<<20)+`/>`)), "too large"},
		"depth":           {named("a.docx", word(t, strings.Repeat("<w:sdt>", 5000)+strings.Repeat("</w:sdt>", 5000))), "nested too deeply"},
		"entities":        {named("a.docx", archive(t, "word/document.xml", `<!DOCTYPE x [<!ENTITY a "aaaa"><!ENTITY b "&a;&a;">]><document><body><p><r><t>&b;</t></r></p></body></document>`)), "entity"},
		"outside":         {named("a.docx", archive(t, "../../word/document.xml", `<document><body><p><r><t>inside</t></r></p></body></document>`)), "inside"},
		"many elements":   {named("a.docx", word(t, p("first")+strings.Repeat("<w:p/>", 600_000))), "The rest was left out"},
		"many values":     {named("a.docx", word(t, p("first")+strings.Repeat(`<w:p `+strings.Repeat(`a="" `, 200_000)+`/>`, 11))), "The rest was left out"},
		"nested frames":   {named("a.docx", word(t, strings.Repeat("<w:tbl><w:tr><w:tc>", 60)+p("inside")+strings.Repeat("</w:tc></w:tr></w:tbl>", 60))), "inside"},
		"long text again": {named("a.xlsx", workbook(t, `<row>`+strings.Repeat(`<c t="s"><v>0</v></c>`, 50_000)+`<c t="str"><v>last</v></c></row>`, "xl/sharedStrings.xml", `<sst><si><t>`+strings.Repeat(" ", 4<<20)+`</t></si></sst>`)), "last"},
		"wide sheet":      {named("a.xlsx", workbook(t, `<row><c r="A1" t="str"><v>a</v></c></row><row>`+strings.Repeat(`<c t="str"><v>x</v></c>`, 16000)+`</row>`+strings.Repeat(`<row><c t="str"><v>b</v></c></row>`, 20000))), "The rest was left out"},
		"wide row":        {named("a.ods", open(t, "spreadsheet", "", `<office:spreadsheet><table:table><table:table-row><table:table-cell><text:p>first</text:p></table:table-cell>`+strings.Repeat(`<table:table-cell table:number-columns-repeated="16384"/><table:table-cell><text:p>x</text:p></table:table-cell>`, 1000)+`</table:table-row></table:table></office:spreadsheet>`)), "first"},
		"deep HTML":       {llm.Data([]byte(strings.Repeat("<div><ul><li>", 100_000)+"bottom"), "text/html"), "bottom"},
		"open tags":       {llm.Data([]byte(strings.Repeat("<b>", 100_000)+"x"+strings.Repeat("</i>", 100_000)), "text/html"), "x"},
		"many attributes": {llm.Data([]byte("<p "+strings.Repeat("a=b ", 1<<20)+">x"), "text/html"), "x"},
		"many quotes":     {llm.Data([]byte(strings.Repeat("<blockquote>a", 1000)), "text/html"), "> > > > a"},
		"many scripts":    {llm.Data([]byte(strings.Repeat("</script <!- <!", 100_000)+"x"), "text/html"), ""},
		"loop of styles":  {named("a.docx", word(t, `<w:p><w:pPr><w:pStyle w:val="a"/></w:pPr><w:r><w:t>x</w:t></w:r></w:p>`, "word/styles.xml", `<w:styles `+wordNames+`><w:style w:styleId="a"><w:basedOn w:val="b"/></w:style><w:style w:styleId="b"><w:basedOn w:val="a"/></w:style></w:styles>`)), "x"},
		"parts of a mail": {named("a.eml", []byte("Content-Type: multipart/mixed; boundary=b\n\n"+strings.Repeat("--b\n\na\n", 10_000))), "a"},
		"mails in mails":  {named("a.eml", []byte(strings.Repeat("Content-Type: message/rfc822\n\n", 50)+"Subject: x\n\ny")), "inside of each other"},
		"parts in parts":  {named("a.eml", nested(50)), ""},
	} {
		t.Run(name, func(t *testing.T) {
			text, err := convert.Text(t.Context(), tc.file, 0)
			if err != nil {
				text = err.Error()
			}
			if !strings.Contains(text, tc.want) {
				t.Errorf("want %q, got %.300s", tc.want, text)
			}
		})
	}
}

func nested(n int) []byte {
	var b strings.Builder
	for i := range n {
		fmt.Fprintf(&b, "Content-Type: multipart/mixed; boundary=b%d\n\n--b%d\n", i, i)
	}
	return []byte(b.String())
}
