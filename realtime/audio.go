package realtime

import (
	"cmp"
	"encoding/binary"
	"fmt"
	"math"
	"time"

	"github.com/ventrion/dachs/llm"
)

// Encoding is the way samples of audio are written.
type Encoding int

const (
	// PCM is a signed 16-bit integer for each sample, low byte first.
	PCM Encoding = iota
	// MuLaw is G.711 as used by telephones in North America and Japan.
	MuLaw
	// ALaw is G.711 as used by telephones in the rest of the world.
	ALaw
)

// Format describes audio with one channel. The zero value is [PCM] with 24,000
// samples a second.
type Format struct {
	Encoding Encoding
	// Rate is the number of samples per second. The default is 24000 for PCM
	// and 8000 for the others.
	Rate int
}

func (f Format) complete() Format {
	if f.Encoding == PCM {
		f.Rate = cmp.Or(f.Rate, 24000)
	} else {
		f.Rate = cmp.Or(f.Rate, 8000)
	}
	return f
}

func (f Format) check() error {
	if f.Encoding < PCM || f.Encoding > ALaw || f.Rate < 4000 || f.Rate > 192000 {
		return fmt.Errorf("realtime: invalid audio format: encoding %d with %d samples per second", f.Encoding, f.Rate)
	}
	return nil
}

// width is the number of bytes per sample.
func (f Format) width() int {
	if f.Encoding == PCM {
		return 2
	}
	return 1
}

// Duration returns how long n bytes of audio last.
func (f Format) Duration(n int) time.Duration {
	f = f.complete()
	return time.Duration(n) * time.Second / time.Duration(f.Rate*f.width())
}

// Bytes returns how many bytes audio of the given duration has.
func (f Format) Bytes(d time.Duration) int {
	f = f.complete()
	return int(d*time.Duration(f.Rate)/time.Second) * f.width()
}

func (f Format) sample(b []byte) float64 {
	switch f.Encoding {
	case MuLaw:
		return float64(fromMuLaw(b[0]))
	case ALaw:
		return float64(fromALaw(b[0]))
	}
	return float64(int16(binary.LittleEndian.Uint16(b)))
}

func (f Format) append(b []byte, v float64) []byte {
	s := int16(max(math.MinInt16, min(math.MaxInt16, math.RoundToEven(v))))
	switch f.Encoding {
	case MuLaw:
		return append(b, toMuLaw(s))
	case ALaw:
		return append(b, toALaw(s))
	}
	return binary.LittleEndian.AppendUint16(b, uint16(s))
}

// reach is how many samples to either side a filter looks at, at the lower of
// the two rates. More samples cut off more sharply and delay the sound longer.
const reach = 16

// converter changes the format of a stream of audio, whose pieces may end in
// the middle of a sample.
type converter struct {
	from, to Format
	rest     []byte // the beginning of a sample

	// Changing the rate from M to L samples: output k is the input at the
	// position k*M/L, computed by a windowed sinc filter. There is one filter
	// for each of the L fractions a position can have.
	filters  [][]float64
	step     int       // M
	side     int       // samples a filter needs on either side
	samples  []float64 // input that is still needed; starts with silence
	position int       // of the next output in samples, in units of 1/L
}

func newConverter(from, to Format) *converter {
	c := &converter{from: from.complete(), to: to.complete()}
	if c.from.Rate == c.to.Rate {
		return c
	}
	d := gcd(c.from.Rate, c.to.Rate)
	phases := c.to.Rate / d
	c.step = c.from.Rate / d
	scale := min(1, float64(c.to.Rate)/float64(c.from.Rate))
	c.side = int(math.Ceil(reach / scale))
	c.filters = make([][]float64, phases)
	for p := range c.filters {
		filter := make([]float64, 2*c.side)
		sum := 0.0
		for i := range filter {
			// The distance between the output and input i.
			x := float64(p)/float64(phases) + float64(c.side-1-i)
			w := 0.5 + 0.5*math.Cos(math.Pi*max(-1, min(1, x/float64(c.side))))
			filter[i] = sinc(x*scale*0.94) * w // a little lower, as no filter is perfectly steep
			sum += filter[i]
		}
		for i := range filter {
			filter[i] /= sum
		}
		c.filters[p] = filter
	}
	c.reset()
	return c
}

func (c *converter) reset() {
	c.rest, c.position = nil, 0
	c.samples = make([]float64, max(0, c.side-1))
}

func (c *converter) convert(b []byte) []byte {
	if c.from == c.to && len(c.rest) == 0 && len(b)%c.from.width() == 0 {
		return b
	}
	b = append(c.rest, b...)
	n := len(b) - len(b)%c.from.width()
	b, c.rest = b[:n:n], append([]byte(nil), b[n:]...)
	if c.from == c.to {
		return b
	}
	if c.filters == nil {
		out := make([]byte, 0, n/c.from.width()*c.to.width())
		for ; len(b) > 0; b = b[c.from.width():] {
			out = c.to.append(out, c.from.sample(b))
		}
		return out
	}
	for ; len(b) > 0; b = b[c.from.width():] {
		c.samples = append(c.samples, c.from.sample(b))
	}
	return c.filter()
}

func (c *converter) filter() []byte {
	var out []byte
	phases := len(c.filters)
	for {
		start := c.position / phases
		if start+2*c.side > len(c.samples) {
			break
		}
		v := 0.0
		for i, f := range c.filters[c.position%phases] {
			v += c.samples[start+i] * f
		}
		out = c.to.append(out, v)
		c.position += c.step
	}
	done := min(c.position/phases, len(c.samples))
	c.samples = append(c.samples[:0], c.samples[done:]...)
	c.position -= done * phases
	return out
}

// finish returns the end of the audio, which the filter has held back, and
// makes the converter ready for new audio.
func (c *converter) finish() []byte {
	defer c.reset()
	if c.filters == nil {
		return nil
	}
	c.samples = append(c.samples, make([]float64, c.side)...)
	return c.filter()
}

func gcd(a, b int) int {
	for b != 0 {
		a, b = b, a%b
	}
	return a
}

func sinc(x float64) float64 {
	if x == 0 {
		return 1
	}
	return math.Sin(math.Pi*x) / (math.Pi * x)
}

func toMuLaw(s int16) byte {
	const bias, limit = 0x84, 32635
	v, sign := int(s), byte(0)
	if v < 0 {
		v, sign = -v, 0x80
	}
	v = min(v, limit) + bias
	exponent := 7
	for mask := 0x4000; v&mask == 0 && exponent > 0; mask >>= 1 {
		exponent--
	}
	return ^(sign | byte(exponent)<<4 | byte(v>>(exponent+3))&0x0f)
}

func fromMuLaw(b byte) int16 {
	b = ^b
	v := (int16(b&0x0f)<<3+0x84)<<(b>>4&7) - 0x84
	if b&0x80 != 0 {
		return -v
	}
	return v
}

func toALaw(s int16) byte {
	v, sign := int(s), byte(0x80)
	if v < 0 {
		v, sign = -v-1, 0
	}
	exponent := 7
	for mask := 0x4000; v&mask == 0 && exponent > 0; mask >>= 1 {
		exponent--
	}
	shift := max(exponent, 1) + 3
	return (sign | byte(exponent)<<4 | byte(v>>shift)&0x0f) ^ 0x55
}

func fromALaw(b byte) int16 {
	b ^= 0x55
	v, exponent := int16(b&0x0f)<<4+8, b>>4&7
	if exponent > 0 {
		v = (v + 0x100) << (exponent - 1)
	}
	if b&0x80 == 0 {
		return -v
	}
	return v
}

// wav returns audio as a WAV file, which text models and players understand.
func wav(f Format, audio []byte) *llm.File {
	f = f.complete()
	codec := uint16(1)
	switch f.Encoding {
	case MuLaw:
		codec = 7
	case ALaw:
		codec = 6
	}
	le := binary.LittleEndian
	b := append(make([]byte, 0, 44+len(audio)), "RIFF"...)
	b = le.AppendUint32(b, uint32(36+len(audio)))
	b = append(b, "WAVEfmt "...)
	b = le.AppendUint32(b, 16)
	b = le.AppendUint16(b, codec)
	b = le.AppendUint16(b, 1)
	b = le.AppendUint32(b, uint32(f.Rate))
	b = le.AppendUint32(b, uint32(f.Rate*f.width()))
	b = le.AppendUint16(b, uint16(f.width()))
	b = le.AppendUint16(b, uint16(8*f.width()))
	b = append(b, "data"...)
	b = le.AppendUint32(b, uint32(len(audio)))
	return &llm.File{MediaType: "audio/wav", Data: append(b, audio...)}
}

// unwav returns the audio of a WAV file in another format.
func unwav(file *llm.File, to Format) ([]byte, error) {
	b, le := file.Data, binary.LittleEndian
	if len(b) < 12 || string(b[:4]) != "RIFF" || string(b[8:12]) != "WAVE" {
		return nil, llmUnsupported("%s as a recording for a realtime model, which has to be a WAV file", cmp.Or(file.MediaType, "a file"))
	}
	var from Format
	for b = b[12:]; len(b) >= 8; {
		kind, size := string(b[:4]), int(le.Uint32(b[4:]))
		b = b[8:]
		chunk := b[:min(size, len(b))]
		b = b[min(size+size%2, len(b)):]
		switch {
		case kind == "fmt " && len(chunk) >= 16:
			codec, channels, bits := le.Uint16(chunk), le.Uint16(chunk[2:]), le.Uint16(chunk[14:])
			encoding, ok := map[uint16]Encoding{1: PCM, 7: MuLaw, 6: ALaw}[codec]
			from = Format{encoding, int(le.Uint32(chunk[4:]))}
			if !ok || channels != 1 || int(bits) != 8*from.width() || from.check() != nil {
				return nil, llmUnsupported("this kind of WAV file; use one channel with 16 bits per sample")
			}
		case kind == "data" && from.Rate > 0:
			c := newConverter(from, to)
			return append(c.convert(chunk), c.finish()...), nil
		}
	}
	return nil, fmt.Errorf("realtime: %w: a WAV file without audio", llm.ErrInvalidRequest)
}
