package convert

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"image"
	"image/color"
	"image/draw"
	_ "image/gif"
	"image/jpeg"
	"image/png"
	"math"

	"github.com/ventrion/dachs/llm"
)

const (
	defaultSide  = 2000
	defaultBytes = 3_750_000  // 5 MB in base64
	maxPixels    = 50_000_000 // which need up to 600 MB while they are decoded
)

// fit makes sure that an image has a format that the model reads, at most side
// pixels in each direction, and at most size bytes. It returns f itself if
// there is nothing to do.
func fit(ctx context.Context, f *llm.File, side, size int, reads func(mediaType string) bool) (*llm.File, error) {
	cfg, format, err := image.DecodeConfig(bytes.NewReader(f.Data))
	if err != nil {
		return nil, llm.Unsupportedf("converting images of type %s", orUnknown(f.MediaType))
	}
	mediaType := "image/" + format
	if len(f.Data) <= size && max(cfg.Width, cfg.Height) <= side && reads(mediaType) {
		if baseType(f.MediaType) == mediaType {
			return f, nil
		}
		f = new(*f) // some APIs refuse images whose type is wrong
		f.MediaType = mediaType
		return f, nil
	}
	if cfg.Width <= 0 || cfg.Height <= 0 || cfg.Width > maxPixels/cfg.Height {
		return nil, fmt.Errorf("an image with %d × %d pixels is too large", cfg.Width, cfg.Height)
	}
	if format == "jpeg" && cfg.Width*cfg.Height/100 > len(f.Data) {
		return nil, errors.New("damaged image: it has less data than its size needs")
	}
	src, _, err := image.Decode(bytes.NewReader(f.Data))
	if err != nil {
		return nil, fmt.Errorf("damaged image: %w", err)
	}
	turn := 1
	if format == "jpeg" {
		turn = orientation(f.Data)
	}
	b := src.Bounds()
	scale := min(1, float64(side)/float64(max(b.Dx(), b.Dy())))
	for scale*float64(max(b.Dx(), b.Dy())) >= 1 {
		small, err := shrink(ctx, src, max(1, int(math.Round(scale*float64(b.Dx())))), max(1, int(math.Round(scale*float64(b.Dy())))))
		if err != nil {
			return nil, err
		}
		small = rotate(small, turn)
		if format != "jpeg" && reads("image/png") {
			var out bytes.Buffer
			if err := png.Encode(&out, small); err != nil {
				return nil, err
			}
			if out.Len() <= size {
				return &llm.File{MediaType: "image/png", Name: f.Name, Data: out.Bytes()}, nil
			}
		}
		if reads("image/jpeg") {
			flat := image.NewRGBA(small.Rect) // JPEG has no transparency
			draw.Draw(flat, flat.Rect, image.NewUniform(color.White), image.Point{}, draw.Src)
			draw.Draw(flat, flat.Rect, small, image.Point{}, draw.Over)
			for _, quality := range []int{90, 75} {
				var out bytes.Buffer
				if err := jpeg.Encode(&out, flat, &jpeg.Options{Quality: quality}); err != nil {
					return nil, err
				}
				if out.Len() <= size {
					return &llm.File{MediaType: "image/jpeg", Name: f.Name, Data: out.Bytes()}, nil
				}
			}
		} else if !reads("image/png") {
			return nil, llm.Unsupportedf("images")
		}
		scale *= 0.75
	}
	return nil, errors.New("the image does not get small enough")
}

// shrink returns src with w × h pixels, not more than it has. Each new pixel is
// the average of the area it covers, so that thin lines and small letters do
// not disappear.
func shrink(ctx context.Context, src image.Image, w, h int) (*image.RGBA, error) {
	b := src.Bounds()
	out := image.NewRGBA(image.Rect(0, 0, w, h))
	if w == b.Dx() && h == b.Dy() {
		draw.Draw(out, out.Rect, src, b.Min, draw.Src)
		return out, nil
	}
	// A pixel of the source covers at most two of the result in each direction.
	columns := cover(b.Dx(), w)
	rows := cover(b.Dy(), h)
	line := image.NewRGBA(image.Rect(0, 0, b.Dx(), 1))
	sums := make([]float32, 4*w)   // of the current row of the result
	narrow := make([]float32, 4*w) // the current row of the source, with the new width
	for y, row := range rows {
		if y%64 == 0 && ctx.Err() != nil {
			return nil, context.Cause(ctx)
		}
		draw.Draw(line, line.Rect, src, image.Pt(b.Min.X, b.Min.Y+y), draw.Src)
		clear(narrow)
		for x, c := range columns {
			for i := range 4 {
				v := float32(line.Pix[4*x+i])
				narrow[4*c.at+i] += v * c.here
				if c.next > 0 {
					narrow[4*(c.at+1)+i] += v * c.next
				}
			}
		}
		for i, v := range narrow {
			sums[i] += v * row.here
		}
		if y+1 == len(rows) || rows[y+1].at > row.at {
			pix := out.Pix[row.at*out.Stride:]
			for i, v := range sums {
				pix[i] = uint8(min(v+0.5, 255))
				sums[i] = narrow[i] * row.next
			}
		}
	}
	return out, nil
}

// share says which pixels of the result one of the source belongs to: with the
// weight here to the one at, and with next to the one after it.
type share struct {
	at         int
	here, next float32
}

func cover(from, to int) []share {
	shares := make([]share, from)
	scale := float64(to) / float64(from)
	for i := range shares {
		start, end := float64(i)*scale, float64(i+1)*scale
		at := min(int(start), to-1)
		over := max(0, end-float64(at+1))
		if at == to-1 || over < 1e-6 {
			over = 0
		}
		shares[i] = share{at, float32(scale - over), float32(over)}
	}
	return shares
}

// rotate applies the orientation that cameras store instead of turning the
// image.
func rotate(src *image.RGBA, turn int) *image.RGBA {
	if turn < 2 || turn > 8 {
		return src
	}
	w, h := src.Rect.Dx(), src.Rect.Dy()
	out := image.NewRGBA(image.Rect(0, 0, w, h))
	if turn >= 5 {
		out = image.NewRGBA(image.Rect(0, 0, h, w))
	}
	for y := range h {
		for x := range w {
			var to image.Point
			switch turn {
			case 2:
				to = image.Pt(w-1-x, y)
			case 3:
				to = image.Pt(w-1-x, h-1-y)
			case 4:
				to = image.Pt(x, h-1-y)
			case 5:
				to = image.Pt(y, x)
			case 6:
				to = image.Pt(h-1-y, x)
			case 7:
				to = image.Pt(h-1-y, w-1-x)
			case 8:
				to = image.Pt(y, w-1-x)
			}
			out.SetRGBA(to.X, to.Y, src.RGBAAt(x, y))
		}
	}
	return out
}

// orientation returns the orientation in the EXIF data of a JPEG, or 1.
func orientation(data []byte) int {
	for i := 2; i+4 <= len(data) && data[i] == 0xff && data[i+1] != 0xda; {
		length := int(binary.BigEndian.Uint16(data[i+2:]))
		if length < 2 || i+2+length > len(data) {
			break
		}
		segment := data[i+4 : i+2+length]
		if tiff, ok := bytes.CutPrefix(segment, []byte("Exif\x00\x00")); ok && data[i+1] == 0xe1 && len(tiff) >= 8 {
			var order binary.ByteOrder = binary.BigEndian
			if tiff[0] == 'I' {
				order = binary.LittleEndian
			}
			at := int(order.Uint32(tiff[4:]))
			if at < 0 || at+2 > len(tiff) {
				break
			}
			for n := range int(order.Uint16(tiff[at:])) {
				entry := at + 2 + 12*n
				if entry+12 > len(tiff) {
					break
				}
				if order.Uint16(tiff[entry:]) == 0x0112 {
					return int(order.Uint16(tiff[entry+8:]))
				}
			}
			break
		}
		i += 2 + length
	}
	return 1
}
