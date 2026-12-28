package llm

import (
	"bytes"
	"cmp"
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"fmt"
	"mime"
	"net/http"
	"net/url"
	"os"
	"path"
	"path/filepath"
	"strings"
	"time"
)

// Content is something a user message or a tool result can contain: [Text],
// [*File] or [CachePoint].
type Content interface{ content() }

// Text is plain text content.
type Text string

// CachePoint marks the end of a prefix worth caching, for providers that cache
// on request. Others ignore it.
type CachePoint struct {
	TTL time.Duration `json:"ttl,omitzero"` // zero means the provider's default
}

// File is an image, audio clip, video or document. Its bytes come from exactly
// one of Data, URL or ID.
type File struct {
	MediaType string `json:"media_type,omitzero"`
	Name      string `json:"name,omitzero"`

	Data []byte `json:"data,omitempty"`
	URL  string `json:"url,omitzero"`
	// ID refers to a file uploaded to a provider's file store, named by Provider.
	ID       string `json:"file_id,omitzero"`
	Provider string `json:"provider,omitzero"`

	// Download makes the client fetch URL and send the bytes, instead of
	// passing the URL to a provider that could fetch it itself.
	Download bool `json:"download,omitzero"`

	// Extra holds provider-specific attributes, such as an image's detail level.
	Extra map[string]any `json:"extra,omitempty"`
}

func (Text) content()       {}
func (*File) content()      {}
func (CachePoint) content() {}

// Data returns a file with the given bytes. An empty media type is detected
// from the contents.
func Data(data []byte, mediaType string) *File {
	if mediaType == "" {
		mediaType, _, _ = strings.Cut(http.DetectContentType(data), ";")
	}
	return &File{Data: data, MediaType: mediaType}
}

// FileURL returns a file at a URL. The media type is derived from the path when
// it is recognised; set it on the result otherwise.
func FileURL(rawURL string) *File {
	f := &File{URL: rawURL}
	if u, err := url.Parse(rawURL); err == nil {
		f.Name = path.Base(u.Path)
		f.MediaType = MediaTypeByName(u.Path)
	}
	if strings.HasPrefix(rawURL, "data:") {
		if d, err := parseDataURL(rawURL); err == nil {
			return d
		}
	}
	return f
}

// Upload returns a reference to a file stored with a provider.
func Upload(provider, id string) *File { return &File{Provider: provider, ID: id} }

// ReadFile reads a file from disk.
func ReadFile(name string) (*File, error) {
	data, err := os.ReadFile(name)
	if err != nil {
		return nil, err
	}
	f := Data(data, MediaTypeByName(name))
	f.Name = filepath.Base(name)
	return f, nil
}

func parseDataURL(s string) (*File, error) {
	meta, payload, ok := strings.Cut(strings.TrimPrefix(s, "data:"), ",")
	if !ok {
		return nil, fmt.Errorf("llm: malformed data URL")
	}
	mediaType, isBase64 := strings.CutSuffix(meta, ";base64")
	if !isBase64 {
		text, err := url.PathUnescape(payload)
		return Data([]byte(text), mediaType), err
	}
	data, err := base64.StdEncoding.DecodeString(payload)
	return Data(data, mediaType), err
}

// IsImage reports whether the file is an image.
func (f *File) IsImage() bool { return strings.HasPrefix(f.MediaType, "image/") }

// IsAudio reports whether the file is audio.
func (f *File) IsAudio() bool { return strings.HasPrefix(f.MediaType, "audio/") }

// IsVideo reports whether the file is a video.
func (f *File) IsVideo() bool { return strings.HasPrefix(f.MediaType, "video/") }

// IsText reports whether the file's bytes are readable text.
func (f *File) IsText() bool {
	switch f.MediaType {
	case "application/json", "application/xml", "application/yaml", "application/x-yaml", "application/toml", "application/javascript":
		return true
	}
	return strings.HasPrefix(f.MediaType, "text/")
}

// Base64 returns the data in standard base64 encoding.
func (f *File) Base64() string { return base64.StdEncoding.EncodeToString(f.Data) }

// DataURL returns the data as a data: URL.
func (f *File) DataURL() string { return "data:" + f.MediaType + ";base64," + f.Base64() }

// Extension returns the usual file name extension without the dot, such as "png".
func (f *File) Extension() string {
	if e := strings.TrimPrefix(path.Ext(f.Name), "."); e != "" {
		return e
	}
	for ext, t := range extensions {
		if t == f.MediaType && preferred[ext] {
			return ext
		}
	}
	_, sub, _ := strings.Cut(f.MediaType, "/")
	return strings.TrimPrefix(sub, "x-")
}

// Label identifies the file in text sent to a model: its name, or a short hash
// of what it refers to.
func (f *File) Label() string {
	if f.Name != "" {
		return f.Name
	}
	src := f.Data
	if len(src) == 0 {
		src = []byte(cmp.Or(f.URL, f.ID))
	}
	sum := sha256.Sum256(src)
	return hex.EncodeToString(sum[:3])
}

// Equal reports whether two files have the same source and type.
func (f *File) Equal(g *File) bool {
	return f.MediaType == g.MediaType && f.URL == g.URL && f.ID == g.ID && f.Provider == g.Provider && bytes.Equal(f.Data, g.Data)
}

// extensions covers what models accept, independent of the system's MIME tables.
var extensions = map[string]string{
	"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg", "gif": "image/gif", "webp": "image/webp",
	"heic": "image/heic", "avif": "image/avif", "bmp": "image/bmp", "svg": "image/svg+xml", "tiff": "image/tiff",
	"mp3": "audio/mpeg", "wav": "audio/wav", "ogg": "audio/ogg", "oga": "audio/ogg", "flac": "audio/flac",
	"aac": "audio/aac", "aiff": "audio/aiff", "m4a": "audio/mp4", "opus": "audio/opus",
	"mp4": "video/mp4", "mkv": "video/x-matroska", "mov": "video/quicktime", "webm": "video/webm", "flv": "video/x-flv",
	"mpeg": "video/mpeg", "mpg": "video/mpeg", "wmv": "video/x-ms-wmv", "3gp": "video/3gpp",
	"pdf": "application/pdf", "txt": "text/plain", "csv": "text/csv", "html": "text/html", "md": "text/markdown",
	"tsv": "text/tab-separated-values", "eml": "message/rfc822", "ipynb": "application/x-ipynb+json",
	"rtf": "application/rtf", "epub": "application/epub+zip",
	"json": "application/json", "xml": "application/xml", "yaml": "application/yaml", "yml": "application/yaml",
	"doc":  "application/msword",
	"docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
	"xls":  "application/vnd.ms-excel",
	"xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
	"ppt":  "application/vnd.ms-powerpoint",
	"pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
	"odt":  "application/vnd.oasis.opendocument.text",
	"ods":  "application/vnd.oasis.opendocument.spreadsheet",
	"odp":  "application/vnd.oasis.opendocument.presentation",
}

var preferred = map[string]bool{
	"png": true, "jpg": true, "gif": true, "webp": true, "heic": true, "avif": true, "bmp": true, "svg": true, "tiff": true,
	"mp3": true, "wav": true, "ogg": true, "flac": true, "aac": true, "aiff": true, "m4a": true, "opus": true,
	"mp4": true, "mkv": true, "mov": true, "webm": true, "flv": true, "mpeg": true, "wmv": true, "3gp": true,
	"pdf": true, "txt": true, "csv": true, "html": true, "md": true, "json": true, "xml": true, "yaml": true,
	"doc": true, "docx": true, "xls": true, "xlsx": true, "ppt": true, "pptx": true,
	"odt": true, "ods": true, "odp": true, "rtf": true, "epub": true, "eml": true, "ipynb": true, "tsv": true,
}

// MediaTypeByName returns the media type that files with a name usually have, or
// nothing if it is unknown.
func MediaTypeByName(name string) string {
	ext := strings.ToLower(strings.TrimPrefix(path.Ext(filepath.ToSlash(name)), "."))
	if t := extensions[ext]; t != "" {
		return t
	}
	if ext == "" {
		return ""
	}
	t, _, _ := strings.Cut(mime.TypeByExtension("."+ext), ";")
	return t
}
