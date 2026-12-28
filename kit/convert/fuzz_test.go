package convert_test

import (
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/ventrion/dachs/kit/convert"
	"github.com/ventrion/dachs/llm"
)

// fuzz converts whatever it is given. wrap makes a file of the input.
func fuzz(f *testing.F, wrap func(t testing.TB, data string) *llm.File, seeds ...string) {
	for _, s := range seeds {
		f.Add(s)
	}
	f.Fuzz(func(t *testing.T, data string) {
		const limit = 2000
		text, err := convert.Text(t.Context(), wrap(t, data), limit)
		if err == nil && (len(text) > limit+100 || !utf8.ValidString(text)) {
			t.Errorf("%d bytes: %.200q", len(text), text)
		}
	})
}

func plain(mediaType string) func(testing.TB, string) *llm.File {
	return func(_ testing.TB, data string) *llm.File { return llm.Data([]byte(data), mediaType) }
}

func FuzzHTML(f *testing.F) {
	fuzz(f, plain("text/html"), "<ul><li>a<li>b</ul><table><tr><td>x<td>y</table>", "<p title='a\"b' hidden=>&amp;&#x110000;<br/", "</a><b></p><pre>\n x", "<table><td><table></td></table>")
}

func FuzzRTF(f *testing.F) {
	fuzz(f, plain("application/rtf"), `{\rtf1{\fonttbl{\f1\fcharset2 S;}}\u-10179?\u-8704 \'e4\f1\'b7\tab x\par\intbl a\cell\row\pard b\bin3 }}}`, `{\rtf\u55357 \uc3 \bin-5 \'`)
}

func FuzzMail(f *testing.F) {
	fuzz(f, plain("message/rfc822"), "Subject: =?utf-8?q?a?=\nContent-Type: multipart/mixed; boundary=b\n\n--b\nContent-Type: text/html\n\n<p>a\n--b\nContent-Transfer-Encoding: base64\nContent-Disposition: attachment; filename=a.txt\n\nYQ==\n--b--", "Subject: \xf9")
}

func FuzzNotebook(f *testing.F) {
	fuzz(f, plain("application/x-ipynb+json"), `{"cells":[{"cell_type":"code","source":["a"],"outputs":[{"text":"b","data":{"text/plain":["c"]}}]}]}`)
}

func FuzzText(f *testing.F) {
	fuzz(f, plain("text/csv"), "a;b\n\"c", "\xff\xfea\x00;\x00", "\xfe\xff\x00a", "a\x00b\x00c\x00d")
}

func FuzzWord(f *testing.F) {
	fuzz(f, func(t testing.TB, body string) *llm.File {
		return named("a.docx", word(t, body,
			"word/styles.xml", `<w:styles `+wordNames+`><w:style w:styleId="a"><w:name w:val="heading 1"/><w:basedOn w:val="a"/></w:style></w:styles>`,
			"word/numbering.xml", `<w:numbering `+wordNames+`><w:abstractNum w:abstractNumId="1"><w:lvl w:ilvl="0"><w:numFmt w:val="upperRoman"/><w:lvlText w:val="%1.%2"/></w:lvl></w:abstractNum><w:num w:numId="1"><w:abstractNumId w:val="1"/></w:num></w:numbering>`))
	}, p("a"), `<w:p><w:pPr><w:pStyle w:val="a"/><w:outlineLvl w:val="99"/><w:numPr><w:ilvl w:val="-1"/><w:numId w:val="1"/></w:numPr></w:pPr><w:r><w:t>x</w:t></w:r></w:p>`,
		`<w:tbl><w:tr><w:tc><w:tcPr><w:gridSpan w:val="99999999999999999999"/><w:vMerge/></w:tcPr>`+p("b")+`</w:tc></w:tr></w:tbl>`)
}

func FuzzWorkbook(f *testing.F) {
	fuzz(f, func(t testing.TB, rows string) *llm.File {
		return named("a.xlsx", workbook(t, rows, "xl/sharedStrings.xml", `<sst><si><t>a</t></si></sst>`,
			"xl/styles.xml", `<styleSheet><numFmts><numFmt numFmtId="200" formatCode="[h"/></numFmts><cellXfs><xf numFmtId="14"/><xf numFmtId="46"/><xf numFmtId="9"/><xf numFmtId="200"/></cellXfs></styleSheet>`))
	}, `<row><c r="A1" t="s"><v>0</v></c><c r="ZZZZZZZZ1" s="1"><v>-1e300</v></c></row>`, `<row><c t="s"><v>-1</v></c><c s="-1"><v>1e9</v></c><c s="0"><v>2958465.99999999</v></c></row>`)
}

func FuzzOpenDocument(f *testing.F) {
	fuzz(f, func(t testing.TB, body string) *llm.File {
		return named("a.ods", open(t, "spreadsheet", "", `<office:spreadsheet>`+body+`</office:spreadsheet>`))
	}, `<text:p> a <text:s text:c="-1"/>`+strings.Repeat(" ", 3)+`</text:p><text:list><text:list-item><text:p>x</text:p></text:list-item></text:list>`,
		`<table:table><table:table-row table:number-rows-repeated="0"><table:table-cell table:number-columns-repeated="-5"><text:p>a</text:p></table:table-cell></table:table-row></table:table>`,
		`<draw:page><draw:frame presentation:class="title"/></draw:page>`)
}

func FuzzSlides(f *testing.F) {
	fuzz(f, func(t testing.TB, shapes string) *llm.File {
		return named("a.pptx", archive(t,
			"ppt/presentation.xml", `<p:presentation `+slideNames+`><p:sldIdLst><p:sldId r:id="r1"/></p:sldIdLst></p:presentation>`,
			"ppt/_rels/presentation.xml.rels", relations("r1", "slide", "slides/one.xml"),
			"ppt/slides/one.xml", `<p:sld `+slideNames+`><p:cSld><p:spTree>`+shapes+`</p:spTree></p:cSld></p:sld>`))
	}, `<p:sp><p:nvSpPr><p:nvPr><p:ph type="title"/></p:nvPr></p:nvSpPr><p:txBody><a:p><a:pPr lvl="77"><a:buAutoNum/></a:pPr><a:r><a:t>a</a:t></a:r></a:p></p:txBody></p:sp>`)
}

// FuzzFile lets the format be recognized, and damages archives.
func FuzzFile(f *testing.F) {
	for _, data := range [][]byte{word(f, p("a")), workbook(f, `<row><c><v>1</v></c></row>`), deck(f), open(f, "text", "", `<office:text/>`)} {
		f.Add(data)
	}
	f.Fuzz(func(t *testing.T, data []byte) {
		if text, err := convert.Text(t.Context(), named("", data), 1000); err == nil && !utf8.ValidString(text) {
			t.Errorf("%.200q", text)
		}
	})
}
