package systemone

import (
	"bytes"
	"fmt"
	"maps"
	"mime/multipart"
	"net/http"
	"net/textproto"

	"github.com/ventrion/dachs/internal/httpx"
	"github.com/ventrion/dachs/internal/jsonx"
	"github.com/ventrion/dachs/llm"
)

// attach writes a request with images as TypeSafe wants it: as a form, in which
// the request is the first part and says to which mark in the state each of the
// others belongs.
func attach(r *httpx.Request, body map[string]any, images []*llm.File) error {
	assets := map[string]any{}
	for i := range images {
		assets[fmt.Sprintf("<image %d>", i+1)] = map[string]string{"type": "image", "part": partName(i)}
	}
	body["assets"] = assets
	maps.Copy(body, r.Settings.Body)
	request, err := jsonx.Marshal(body)
	if err != nil {
		return fmt.Errorf("typesafe: encoding request: %w", err)
	}

	var form bytes.Buffer
	w := multipart.NewWriter(&form)
	add := func(name, disposition, mediaType string, data []byte) {
		// Writing to a buffer does not fail.
		part, _ := w.CreatePart(textproto.MIMEHeader{
			"Content-Disposition": {fmt.Sprintf(`form-data; name="%s"%s`, name, disposition)}, "Content-Type": {mediaType},
		})
		part.Write(data)
	}
	add("request", "", "application/json", request)
	for i, f := range images {
		add(partName(i), fmt.Sprintf(`; filename="%s"`, partName(i)), f.MediaType, f.Data)
	}
	w.Close()
	r.Body, r.Type = form.Bytes(), w.FormDataContentType()
	// Without this header the service refuses images, which are an experiment.
	r.Header = http.Header{"Typesafe-Danger-Zone-Images": {"true"}}
	return nil
}

func partName(i int) string { return fmt.Sprintf("asset-%d", i) }
