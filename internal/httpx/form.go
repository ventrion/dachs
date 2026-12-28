package httpx

import (
	"bytes"
	"fmt"
	"maps"
	"mime/multipart"
	"net/textproto"
	"slices"

	"github.com/ventrion/dachs/internal/jsonx"
)

// Form builds a multipart/form-data body.
type Form struct {
	fields []field
	files  []file
}

type field struct{ name, value string }

type file struct {
	field, name, mediaType string
	data                   []byte
}

// NewForm returns an empty form.
func NewForm() *Form { return &Form{} }

// Field adds a value unless it is nil or an empty text. A []string or []any
// adds a field for each value, and a map one with JSON.
func (f *Form) Field(name string, value any) {
	switch v := value.(type) {
	case nil:
	case []string:
		for _, s := range v {
			f.Field(name, s)
		}
	case []any:
		for _, s := range v {
			f.Field(name, s)
		}
	case map[string]any:
		f.Field(name, string(jsonx.MustMarshal(v)))
	default:
		if s := fmt.Sprint(v); s != "" {
			f.fields = append(f.fields, field{name, s})
		}
	}
}

// File adds a file. Files follow the fields, wherever they are added: some
// services stop reading fields at the first file.
func (f *Form) File(field, name, mediaType string, data []byte) {
	f.files = append(f.files, file{field, name, mediaType, data})
}

// Request completes the form and puts it in a request. The values in
// r.Settings.Body replace fields of the same name.
func (f *Form) Request(r Request) (Request, error) {
	extra := &Form{}
	for _, k := range slices.Sorted(maps.Keys(r.Settings.Body)) {
		extra.Field(k, r.Settings.Body[k])
	}
	var buf bytes.Buffer
	w := multipart.NewWriter(&buf)
	for _, x := range f.fields {
		if _, ok := r.Settings.Body[x.name]; ok {
			continue
		}
		if err := w.WriteField(x.name, x.value); err != nil {
			return r, err
		}
	}
	for _, x := range extra.fields {
		if err := w.WriteField(x.name, x.value); err != nil {
			return r, err
		}
	}
	for _, x := range f.files {
		h := textproto.MIMEHeader{}
		h.Set("Content-Disposition", fmt.Sprintf(`form-data; name=%q; filename=%q`, x.field, x.name))
		h.Set("Content-Type", x.mediaType)
		part, err := w.CreatePart(h)
		if err != nil {
			return r, err
		}
		if _, err := part.Write(x.data); err != nil {
			return r, err
		}
	}
	err := w.Close()
	r.Body, r.Type = buf.Bytes(), w.FormDataContentType()
	return r, err
}
