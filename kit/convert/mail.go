package convert

import (
	"bytes"
	"cmp"
	"context"
	"encoding/base64"
	"errors"
	"fmt"
	"io"
	"mime"
	"mime/multipart"
	"mime/quotedprintable"
	"net/mail"
	"net/textproto"
	"strings"

	"github.com/ventrion/dachs/llm"
)

// mail writes an e-mail and those of its attachments that can be read.
func (j *job) mail(data []byte) error {
	if j.nesting >= maxNesting {
		return errors.New("there are too many e-mails inside of each other")
	}
	j.nesting++
	defer func() { j.nesting-- }()
	msg, err := mail.ReadMessage(bytes.NewReader(data))
	if err != nil {
		return fmt.Errorf("damaged file: %w", err)
	}
	var head []string
	for _, name := range []string{"From", "To", "Cc", "Date", "Subject"} {
		if value := decodeHeader(msg.Header.Get(name)); value != "" {
			head = append(head, name+": "+value)
		}
	}
	j.block(strings.Join(head, "\n"))
	m := &mailReader{job: j}
	if err := m.part(textproto.MIMEHeader(msg.Header), msg.Body); err != nil {
		return err
	}
	for _, f := range m.attached {
		if j.done() {
			break
		}
		name := f.Name
		if name == "" {
			name = "without a name"
		}
		j.heading(2, fmt.Sprintf("Attachment %s (%s, %d bytes)", name, orUnknown(f.MediaType), len(f.Data)))
		if err := j.file(f); err != nil && !errors.Is(err, llm.ErrUnsupported) {
			if errors.Is(err, errTooLarge) || j.ctx.Err() != nil {
				return err
			}
			j.block("(It cannot be read: " + err.Error() + ")")
		}
	}
	return context.Cause(j.ctx)
}

func decodeHeader(value string) string {
	value = decodeText([]byte(value)) // some programs do not encode anything
	decoder := mime.WordDecoder{CharsetReader: charsetReader}
	if decoded, err := decoder.DecodeHeader(value); err == nil {
		value = decoded
	}
	return oneLine(value)
}

type mailReader struct {
	*job
	parts    int
	depth    int
	attached []*llm.File
}

// part writes a part of a message, or keeps it if it is an attachment.
func (m *mailReader) part(header textproto.MIMEHeader, body io.Reader) error {
	if m.parts++; m.parts > maxParts || m.depth > 20 {
		m.cut = true
		return nil
	}
	mediaType, params, err := mime.ParseMediaType(header.Get("Content-Type"))
	if err != nil {
		mediaType = "text/plain"
	}
	if strings.HasPrefix(mediaType, "multipart/") && params["boundary"] != "" {
		return m.multipart(mediaType, multipart.NewReader(body, params["boundary"]))
	}
	switch strings.ToLower(strings.TrimSpace(header.Get("Content-Transfer-Encoding"))) {
	case "base64":
		body = base64.NewDecoder(base64.StdEncoding, body)
	case "quoted-printable":
		body = quotedprintable.NewReader(body)
	}
	data, err := io.ReadAll(body)
	if err != nil && len(data) == 0 {
		return nil // mail programs send all kinds of broken parts
	}
	disposition, more, _ := mime.ParseMediaType(header.Get("Content-Disposition"))
	name := decodeHeader(cmp.Or(more["filename"], params["name"]))
	if disposition != "attachment" && name == "" {
		switch mediaType {
		case "text/plain":
			text, err := decodeCharset(params["charset"], data)
			if err != nil {
				return err
			}
			m.block(strings.ReplaceAll(text, "\r\n", "\n"))
			return nil
		case "text/html":
			text, err := decodePage(data, params["charset"])
			if err != nil {
				return err
			}
			h := &pageWriter{m.job}
			h.blocks(m.parse(text))
			return nil
		}
	}
	if strings.HasPrefix(mediaType, "image/") && disposition != "attachment" && header.Get("Content-Id") != "" {
		return nil // a picture in the text, such as a logo
	}
	m.attached = append(m.attached, &llm.File{MediaType: mediaType, Name: name, Data: data})
	return nil
}

func (m *mailReader) multipart(mediaType string, r *multipart.Reader) error {
	m.depth++
	defer func() { m.depth-- }()
	best := ""
	var failed error
	for m.ctx.Err() == nil {
		p, err := r.NextRawPart()
		if err != nil {
			break // the end, or the message was cut off
		}
		if mediaType != "multipart/alternative" {
			if err := m.part(p.Header, p); err != nil {
				return err
			}
			continue
		}
		// The versions come in order of preference, the best one last.
		if text := m.capture(m.out.inside, func() { err = m.part(p.Header, p) }); text != "" {
			best = text
		}
		failed = cmp.Or(err, failed)
	}
	if best == "" {
		return failed
	}
	m.block(best)
	return nil
}
