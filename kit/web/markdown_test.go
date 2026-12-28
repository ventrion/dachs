package web_test

import (
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/ventrion/dachs/kit/web"
)

// convert returns what the model gets to read of an HTML page.
func convert(t *testing.T, page string) string {
	t.Helper()
	o := private
	o.MaxChars = 100 << 20
	base := site(t, map[string]http.HandlerFunc{"/dir/page": serve("text/html; charset=utf-8", page)})
	results, _ := play(t, o, []step{{"web_fetch", args{"url": base + "/dir/page"}, []string{"success"}}})
	_, text, _ := strings.Cut(results[0], "<material>\n")
	return strings.ReplaceAll(strings.TrimSuffix(text, "\n</material>\n"), base, "")
}

func TestMarkdown(t *testing.T) {
	long := strings.Repeat("word ", 60)
	for _, c := range [][2]string{
		{"<!DOCTYPE html><html><head><title>T &lt;1&gt;</title><style>p{}</style></head><body><h1>One</h1><p>a\n  b<br>c<br><br>d</p>e</body></html>", "Title: T <1>\n\n# One\n\na b\nc\n\nd\n\ne"},
		{"<h2><a href=x>In</a> side</h2><h3></h3><p>after", "## [In](/dir/x) side\n\nafter"},
		{"<p>a <b>bold</b>, <em>it</em><i> x </i>y <code>co de</code> z", "a **bold**, *it* *x* y `co de` z"},
		{"<ul><li>a<li>b<ul><li>c</li></ul></li></ul><ol start=3><li><p>x</p><p>y</p></li><li></li><li>z</ol>end", "- a\n- b\n  - c\n\n3. x\n\n  y\n\n5. z\n\nend"},
		{"<li><h3>T</h3>x", "- ### T\n\nx"},
		{"<blockquote><p>a</p><p>b</p></blockquote>c", "> a\n\n> b\n\nc"},
		{"<pre><code class='x language-go'>\nfunc a() {\n\tb &lt; c <b>d</b>\n}\n</code></pre>x", "```go\nfunc a() {\n\tb < c d\n}\n```\n\nx"},
		{"<pre></pre>a<pre>open", "a\n\n```\nopen\n```"},
		{"<table><tr><th>A<th>B|C</tr><tr><td><p>1</p><p>2</p></td><td><b>3</b></td></tr></table>x", "| A | B\\|C |\n| --- | --- |\n| 1 2 | **3** |\n\nx"},
		{"<table><tr><td>menu<td><table><tr><td>1<td>2</table><p>text</table>", "menu\n\n| 1 | 2 |\n| --- | --- |\n\ntext"},
		{"<table role=presentation><tr><td>a<td>b<tr><td>c</table>", "a b\nc"},
		{"<table><tr><td>1<td><pre>x\ny</pre></table>z", "| 1 |\n\n```\nx\ny\n```\n\nz"},
		{"<a href='/x?a=1&amp;b=(2)'>q</a> <a href='#top'>top</a> <a href='javascript:x()'>js</a> <a href='mailto:a@b'>mail</a> <a href=>none</a><a href=y></a>", "[q](/x?a=1&b=%282%29) top js mail none"},
		{"<a href='https://a.example/'>https://a.example/</a> <a href='http://a b'>bad</a> <a href='//c.example/x'>rel</a> <a href=1>x<a href=2>y</a>", "https://a.example/ bad [rel](http://c.example/x) [x](/dir/1)[y](/dir/2)"},
		{"<a href=card><h3>Card</h3><p>text</p></a>", "### Card\n\ntext (/dir/card)"},
		{"<base href='https://b.example/d/'><a href=x>x</a>", "[x](https://b.example/d/x)"},
		{"<img src=a.png alt='A\npic'><img src=b.png><img src='data:image/png;base64,xx' alt=B>", "![A pic](/dir/a.png)![B]"},
		{"<nav>menu <nav>x</nav></nav>a<svg><title>no</title><text>z</text></svg>b<button>c</button><footer>d</footer>", "ab"},
		{"a<p hidden>x<p>b<div style='color: red; DISPLAY : none'>y<div>z</div></div>c<span style='visibility:hidden'>w</span><li hidden>1<li hidden>2</li><li>3", "a\n\nb\nc\n- 3"},
		{"<body hidden style='display:none'>shown<dialog>no</dialog><dialog open>yes", "shown\nyes"},
		{"a\u200bb\u202ec&#8203;d\U000E0041e&shy;f", "abcdef"},
		{"<script>'</scripty>' <p>no</p></script>a<!-- <p>x</p> -->b<!doctype x>c<?php x ?>d</>e<style></style><noscript><p>x</noscript>", "abcde"},
		{"1 < 2 <3 a<b", "1 < 2 <3 a"},
		{"a<p title='<b>' data-x=\"'>\" hidden='' >x</p><p class=y/>b</p>", "a\n\nb"},
		{"a<!-- never closed <p>x", "a"},
		{"a<p title='never closed>x</p>", "a"},
		{"a<p", "a"},
		{"a<p x", "a"},
		{"a<p x=y", "a"},
		{"a<script>never closed", "a"},
		{"</p></ul></ol></li></blockquote></table></td></a></b></pre></h1></main>a<hr>b</br>c", "a\n\n---\n\nb\n\nc"},
		{"<div>side</div><main><p>" + long + "</main>rest", strings.TrimSpace(long)},
		{"<div>" + long + "</div><main>Loading</main>", strings.TrimSpace(long) + "\n\nLoading"},
		{"side<main><p>" + long, strings.TrimSpace(long)},
		{"<dl><dt>t<dd>d</dl><section>s</section><div>x</div><div>y</div>", "t\nd\n\ns\n\nx\ny"},
		{"<h1>a", "# a"},
		{"<title>x</title><title>y</title><ul><li><ul><li><a href=z><b>q</b> r</a></ul></ul>", "Title: x\n\n- [**q** r](/dir/z)"},
	} {
		if got := convert(t, c[0]); got != c[1] {
			t.Errorf("%s\n got: %q\nwant: %q", c[0], got, c[1])
		}
	}
}

// What is written to take long takes no longer than an ordinary page.
// TestHostileMarkup checks that eight times as much takes about eight times as
// long, and not 64 times. As the machine may have other things to do, one good
// attempt is enough.
func TestHostileMarkup(t *testing.T) {
	const n = 1 << 19
	for _, piece := range []string{
		"<", "<p", "<!--", "</", "<a href=x>", "<b>x", "<b><i><a href=y>x", "<table>", "<table><tr><td>", "<ul><li>", "<blockquote>x", "<div ", "<p a='", "<svg>",
		"&", "&amp", "<script>", "<pre>x", "<main>x", "<a href=" + strings.Repeat("y", 900) + ">z</a>", "<li hidden>", "</b>", "<b>x</b>", "<h1>", "<td>x", "\u200b", "<x y=z ", "=", "<a>\n",
	} {
		page := strings.Repeat(piece, n/len(piece))
		took := func(size int) time.Duration {
			start := time.Now()
			web.Markdown(page[:size])
			return time.Since(start)
		}
		var little, much time.Duration
		for range 3 {
			little, much = took(n/8), took(len(page))
			if much < 30*little+50*time.Millisecond {
				break
			}
		}
		if much >= 30*little+50*time.Millisecond {
			t.Errorf("%.20q: %v becomes %v", piece, little, much)
		}
		if got := web.Markdown(page); len(got) > 5<<20 {
			t.Errorf("%.20q becomes %d MB", piece, len(got)>>20)
		}
	}
}

func FuzzMarkdown(f *testing.F) {
	f.Add("<table><tr><td><pre><li><a href=x>")
	f.Add("<main></main></main><b><p hidden></table>")
	f.Fuzz(func(t *testing.T, page string) {
		if text := web.Markdown(page); len(text) > 100+20*len(page) {
			t.Errorf("%q becomes %q", page, text)
		}
	})
}
