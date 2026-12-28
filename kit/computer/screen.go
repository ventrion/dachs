package computer

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"image"
	"image/draw"
	"image/jpeg"
	"image/png"
	"math"
	"slices"
	"strconv"

	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/tool"
)

const (
	maxShot   = 64 << 20 // bytes of a screenshot
	maxPixels = 64 << 20 // of a screen
	maxFile   = 4 << 20  // bytes of a picture for the model
)

// screenshot writes the screen as a PNG file to its output.
const screenshot = `if command -v maim >/dev/null; then exec maim
elif command -v scrot >/dev/null; then
	dir=$(mktemp -d) || exit
	trap 'rm -rf "$dir"' EXIT
	scrot "$dir/screen.png" >&2 && cat "$dir/screen.png"
elif command -v import >/dev/null; then exec import -silent -window root png:-
else echo "none of the programs maim, scrot and import is installed" >&2; exit 127
fi`

// capture returns a picture of the screen in its real size.
func (c *computer) capture(ctx context.Context) (*image.RGBA, error) {
	info, err := c.ws.Info(ctx)
	if err != nil {
		return nil, fmt.Errorf("computer: %w", err)
	}
	if len(info.Shell) == 0 {
		return nil, fmt.Errorf("computer: a workspace without commands: %w", errors.ErrUnsupported)
	}
	data, err := c.run(ctx, append(slices.Clone(info.Shell), screenshot)...)
	if f, ok := errors.AsType[*llm.FailureError](err); ok { // the model cannot do anything about it
		return nil, fmt.Errorf("computer: there is no picture of the display %s: %s", c.Display, f.Message)
	}
	if err != nil {
		return nil, err
	}
	// The size is checked before memory is reserved for it.
	size, err := png.DecodeConfig(bytes.NewReader(data))
	if err != nil {
		return nil, fmt.Errorf("computer: the screenshot (%d bytes) is not a PNG file: %w", len(data), err)
	}
	if size.Width < 1 || size.Height < 1 || size.Width > maxPixels/size.Height {
		return nil, fmt.Errorf("computer: a screenshot of %dx%d pixels cannot be used", size.Width, size.Height)
	}
	shot, err := png.Decode(bytes.NewReader(data))
	if err != nil {
		return nil, fmt.Errorf("computer: the screenshot: %w", err)
	}
	c.screen = Point{size.Width, size.Height}
	return crop(shot, Point{}, c.screen), nil
}

// shown returns the size of the picture that the model gets of the screen.
func (c *computer) shown() Point { return fit(c.screen, c.MaxSize) }

// fit scales a size down so that no side is longer than longest.
func fit(size Point, longest int) Point {
	side := max(size.X, size.Y)
	if side <= longest {
		return size
	}
	scale := func(n int) int { return max(1, (n*longest+side/2)/side) }
	return Point{scale(size.X), scale(size.Y)}
}

// real converts a position on the picture into one on the screen.
func (c *computer) real(p Point) Point {
	size := c.shown()
	scale := func(n, from, to int) int { return min((2*n+1)*to/(2*from), to) }
	if size == c.screen {
		return p
	}
	return Point{scale(p.X, size.X, c.screen.X), scale(p.Y, size.Y, c.screen.Y)}
}

// position returns the arguments that move the mouse to a position on the
// picture.
func (c *computer) position(p Point) ([]string, error) {
	if size := c.shown(); p.X < 0 || p.Y < 0 || p.X >= size.X || p.Y >= size.Y {
		return nil, llm.Failf("%d, %d is outside of the picture, which is %dx%d", p.X, p.Y, size.X, size.Y)
	}
	p = c.real(p)
	return []string{"mousemove", strconv.Itoa(p.X), strconv.Itoa(p.Y)}, nil
}

func crop(src image.Image, from, to Point) *image.RGBA {
	dst := image.NewRGBA(image.Rect(0, 0, to.X-from.X, to.Y-from.Y))
	draw.Draw(dst, dst.Bounds(), src, src.Bounds().Min.Add(image.Pt(from.X, from.Y)), draw.Src)
	return dst
}

// picture makes a result with an image that is small enough.
func (c *computer) picture(img *image.RGBA, what string) (tool.Result, error) {
	size := fit(Point{img.Rect.Dx(), img.Rect.Dy()}, c.MaxSize)
	img = shrink(img, size)
	file := &llm.File{MediaType: "image/png"}
	var b bytes.Buffer
	err := (&png.Encoder{CompressionLevel: png.BestSpeed}).Encode(&b, img)
	if err == nil && b.Len() > maxFile {
		b.Reset()
		file.MediaType = "image/jpeg"
		err = jpeg.Encode(&b, img, &jpeg.Options{Quality: 80})
	}
	if err != nil {
		return tool.Result{}, fmt.Errorf("computer: %w", err)
	}
	file.Data = b.Bytes()
	return tool.Result{Value: fmt.Sprintf("%s, %dx%d:", what, size.X, size.Y), Files: []*llm.File{file}}, nil
}

// shrink makes a picture smaller. Every pixel becomes the average of the area
// it covers, so that thin lines and small text do not get lost.
func shrink(src *image.RGBA, size Point) *image.RGBA {
	w, h := src.Rect.Dx(), src.Rect.Dy()
	if w == size.X && h == size.Y {
		return src
	}
	columns, rows := areas(w, size.X), areas(h, size.Y)
	dst := image.NewRGBA(image.Rect(0, 0, size.X, size.Y))
	for y, row := range rows {
		for x, column := range columns {
			var sum [4]float64
			for j, weight := range row.weights {
				line := src.Pix[(row.start+j)*src.Stride+4*column.start:]
				for i, part := range column.weights {
					for k := range sum {
						sum[k] += weight * part * float64(line[4*i+k])
					}
				}
			}
			for k := range sum {
				dst.Pix[y*dst.Stride+4*x+k] = uint8(math.Round(sum[k]))
			}
		}
	}
	return dst
}

// area is what a pixel of the smaller picture covers in one direction.
type area struct {
	start   int
	weights []float64
}

func areas(from, to int) []area {
	list := make([]area, to)
	for i := range list {
		// All positions are multiples of 1/to, so there is nothing to round.
		start, end := i*from, (i+1)*from
		a := area{start: start / to}
		for p := a.start; p*to < end; p++ {
			covered := min(end, (p+1)*to) - max(start, p*to)
			a.weights = append(a.weights, float64(covered)/float64(from))
		}
		list[i] = a
	}
	return list
}
