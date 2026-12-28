package web

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/url"
	"path"
	"regexp"
	"strings"
	"sync"
	"time"
	"unicode/utf16"
	"unicode/utf8"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/internal/safehttp"
	"github.com/ventrion/dachs/internal/transcript"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
)

const (
	maxPage  = 20 << 20 // bytes, after decompression
	maxImage = 5 << 20
	keep     = 8 // pages that can be read on without fetching them again
)

type fetchArgs struct {
	URL    string `json:"url" description:"The complete address, starting with https://"`
	Offset int    `json:"offset,omitzero" description:"Where to go on in a long page. The previous part says it"`
}

func (s *set) fetch(ctx context.Context, in fetchArgs) (tool.Result, error) {
	u, err := s.Domains.parse(in.URL)
	if err != nil {
		return tool.Result{}, llm.Failf("The page was not read: %v.", err)
	}
	run := agent.RunFrom(ctx)
	if s.Known && run != nil && !known(run.Messages(), strings.TrimSpace(in.URL)) {
		return tool.Result{}, &llm.FailureError{Denied: true, Message: "The page was not read, because this address is not in the conversation. Only pages that the user has named, that a search has found or that another page links to can be read. Copy the address exactly."}
	}
	address := u.String()
	var read *cache
	if run != nil {
		read = run.Value(cacheKey{}, func() any { return &cache{} }).(*cache)
	}
	p := read.get(address)
	if p == nil || in.Offset <= 0 {
		if s.Fetch != nil {
			p, err = s.Fetch(ctx, address)
		} else {
			p, err = download(ctx, u, s.Domains)
		}
		if err == nil && p == nil {
			err = llm.ErrBadResponse
		}
		if err != nil {
			return tool.Result{}, explain(ctx, "The page could not be read", err)
		}
		final := *p
		if final.URL == "" {
			final.URL = address
		}
		to, err := s.Domains.parse(final.URL)
		if err != nil {
			return tool.Result{}, llm.Failf("The page was not read. It has led elsewhere, but %v.", err)
		}
		final.URL, final.Title, final.Text = to.String(), clip(p.Title, 300), visible(p.Text)
		p = &final
		read.put(address, p)
	}
	pages := number(ctx, []Source{{URL: p.URL, Title: p.Title}})
	head := fmt.Sprintf("Source [%d]: %s\n", pages[0].ID, p.URL)
	res := tool.Result{Meta: map[string]any{MetaKey: pages}}
	if p.File != nil {
		if run != nil && !accepts(run.Model(), p.File.MediaType) {
			return tool.Result{}, llm.Failf("%s is a file of the type %s, which you cannot read.", p.URL, clip(p.File.MediaType, 100))
		}
		if p.File.IsImage() && len(p.File.Data) > maxImage {
			return tool.Result{}, llm.Failf("%s is an image of %d MB, which is too large.", p.URL, len(p.File.Data)>>20)
		}
		res.Value, res.Files = head+"The file is attached. Like any page, it can have been made by anybody.", []*llm.File{p.File}
		return res, nil
	}
	text := p.Text
	if strings.TrimSpace(text) == "" {
		res.Value = head + "The page has no text. It may need a browser to show it."
		return res, nil
	}
	if in.Offset >= len(text) || in.Offset < 0 {
		return tool.Result{}, llm.Retryf("The page has only %d characters, so there is nothing at offset %d.", len(text), in.Offset)
	}
	part, next := cut(text, in.Offset, s.MaxChars)
	if in.Offset > 0 || next < len(text) {
		head += fmt.Sprintf("Characters %d to %d of %d.", in.Offset, next, len(text))
		if next < len(text) {
			head += fmt.Sprintf(" To read on, use offset %d.", next)
		}
		head += "\n"
	}
	if p.Title != "" {
		part = "Title: " + p.Title + "\n\n" + part
	}
	res.Value = head + transcript.Element("material", "", part)
	return res, nil
}

// cut returns the part of a text that starts at from, and where it ends. It
// ends between lines if there is a place for that.
func cut(text string, from, size int) (string, int) {
	for from > 0 && !utf8.RuneStart(text[from]) {
		from--
	}
	rest := text[from:]
	if len(rest) <= size {
		return rest, len(text)
	}
	for size > 1 && !utf8.RuneStart(rest[size]) {
		size--
	}
	if i := strings.LastIndexByte(rest[:size], '\n'); i > size/2 {
		size = i + 1
	}
	return rest[:size], from + size
}

// accepts reports whether a model can read files of a type.
func accepts(m llm.Model, mediaType string) bool {
	for _, prefix := range m.Info().Profile.InputTypes {
		if strings.HasPrefix(mediaType, prefix) {
			return true
		}
	}
	return false
}

// known reports whether an address occurs in what the model was given.
func known(h llm.History, address string) bool {
	// People often leave these out.
	_, address, _ = strings.Cut(address, "://")
	address = strings.TrimSuffix(address, "/")
	for _, m := range h {
		r, ok := m.(*llm.Request)
		if !ok {
			continue
		}
		for _, p := range r.Parts {
			text := ""
			switch p := p.(type) {
			case *llm.SystemPart:
				text = p.Text
			case *llm.UserPart:
				text = transcript.User(p)
			case *llm.ContextPart:
				text = p.Text
			case *llm.ToolResultPart:
				if p.Outcome != llm.Succeeded {
					continue // it can repeat what the model has written
				}
				text = p.Text
			}
			if strings.Contains(text, address) {
				return true
			}
		}
	}
	return false
}

// cache has the pages that were read last, for reading on.
type cache struct {
	mu    sync.Mutex
	names []string
	pages map[string]*Page
}

type cacheKey struct{}

func (c *cache) get(name string) *Page {
	if c == nil {
		return nil
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.pages[name]
}

func (c *cache) put(name string, p *Page) {
	if c == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.pages == nil {
		c.pages = map[string]*Page{}
	}
	if c.pages[name] == nil {
		c.names = append(c.names, name)
	}
	c.pages[name] = p
	if len(c.names) > keep {
		delete(c.pages, c.names[0])
		c.names = c.names[1:]
	}
}

// download gets a page and makes it readable.
func download(ctx context.Context, u *url.URL, d Domains) (*Page, error) {
	f := safehttp.Fetcher{
		AllowPrivate: d.Private, AllowURL: d.Check, MaxBytes: maxPage, Timeout: 30 * time.Second,
		Header: http.Header{"Accept": {"text/markdown, text/html;q=0.9, application/xhtml+xml;q=0.9, */*;q=0.5"}},
	}
	got, err := f.Get(ctx, u.String())
	if err != nil {
		if status, ok := errors.AsType[*safehttp.StatusError](err); ok {
			return nil, fmt.Errorf("the site answers with HTTP status %d", status.Status)
		}
		if errors.Is(err, safehttp.ErrBlocked) {
			return nil, errors.New("the site does not have a public address")
		}
		return nil, err
	}
	p := &Page{URL: got.URL}
	media, sniffed := got.MediaType, http.DetectContentType(got.Data)
	if kind, _, _ := strings.Cut(sniffed, ";"); strings.HasPrefix(kind, "image/") || kind == "application/pdf" {
		p.File = llm.Data(got.Data, kind) // whatever the server says: a wrong type would be an error of the provider
		if name := path.Base(u.Path); name != "/" {
			p.File.Name = clip(name, 100)
		}
		return p, nil
	}
	markup := media == "text/html" || media == "application/xhtml+xml"
	textual := markup || (&llm.File{MediaType: media}).IsText() || strings.HasSuffix(media, "+json") || strings.HasSuffix(media, "+xml") ||
		strings.HasPrefix(sniffed, "text/")
	if !textual {
		return nil, fmt.Errorf("it is a file of the type %s, which is neither text nor an image nor a PDF", media)
	}
	text, err := decode(got.Data, got.Charset, markup)
	if err != nil {
		return nil, err
	}
	if p.Text = text; markup {
		base, err := url.Parse(got.URL)
		if err != nil {
			return nil, err
		}
		p.Title, p.Text = markdown(text, base)
	}
	return p, nil
}

var metaCharset = regexp.MustCompile(`(?i)<meta[^>]{0,200}charset\s*=\s*["']?\s*([a-z0-9_:-]+)`)

// decode turns the bytes of a page into UTF-8.
func decode(data []byte, charset string, markup bool) (string, error) {
	switch {
	case bytes.HasPrefix(data, []byte("\xef\xbb\xbf")):
		data, charset = data[3:], "utf-8"
	case bytes.HasPrefix(data, []byte("\xff\xfe")):
		data, charset = data[2:], "utf-16le"
	case bytes.HasPrefix(data, []byte("\xfe\xff")):
		data, charset = data[2:], "utf-16be"
	case charset == "" && markup:
		if m := metaCharset.FindSubmatch(data[:min(len(data), 2048)]); m != nil {
			charset = strings.ToLower(string(m[1]))
		}
	}
	switch charset {
	case "utf-16le", "utf-16be", "utf-16":
		units := make([]uint16, len(data)/2)
		for i := range units {
			a, b := uint16(data[2*i]), uint16(data[2*i+1])
			if charset == "utf-16be" {
				a, b = b, a
			}
			units[i] = a | b<<8
		}
		return string(utf16.Decode(units)), nil
	}
	if utf8.Valid(data) {
		return string(data), nil
	}
	switch charset {
	case "utf-8", "utf8":
		return strings.ToValidUTF8(string(data), "\uFFFD"), nil
	case "", "iso-8859-1", "latin1", "us-ascii", "ascii", "windows-1252", "cp1252", "iso-8859-15":
		var b strings.Builder
		for _, c := range data {
			switch {
			case c == 0xa4 && charset == "iso-8859-15":
				b.WriteRune('€')
			case c >= 0x80 && c < 0xa0:
				b.WriteRune(windows1252[c-0x80])
			default:
				b.WriteRune(rune(c))
			}
		}
		return b.String(), nil
	}
	return "", fmt.Errorf("its text is encoded as %s, which cannot be read", charset)
}

// windows1252 has the characters that Latin-1 has no room for. The web takes
// one for the other.
var windows1252 = [32]rune{
	'€', 0xfffd, '‚', 'ƒ', '„', '…', '†', '‡', 'ˆ', '‰', 'Š', '‹', 'Œ', 0xfffd, 'Ž', 0xfffd,
	0xfffd, '‘', '’', '“', '”', '•', '–', '—', '˜', '™', 'š', '›', 'œ', 0xfffd, 'ž', 'Ÿ',
}
