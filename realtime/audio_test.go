package realtime

import (
	"bytes"
	"encoding/binary"
	"math"
	"testing"
	"time"
)

func tone(rate, hertz, n int) []byte {
	var b []byte
	for i := range n {
		b = binary.LittleEndian.AppendUint16(b, uint16(int16(10000*math.Sin(2*math.Pi*float64(hertz*i)/float64(rate)))))
	}
	return b
}

func samples(b []byte) []float64 {
	var out []float64
	for ; len(b) > 1; b = b[2:] {
		out = append(out, float64(int16(binary.LittleEndian.Uint16(b))))
	}
	return out
}

func rms(v []float64) float64 {
	sum := 0.0
	for _, x := range v {
		sum += x * x
	}
	return math.Sqrt(sum / float64(len(v)))
}

func TestConvertRate(t *testing.T) {
	for _, r := range [][2]int{{8000, 24000}, {24000, 16000}, {16000, 24000}, {48000, 24000}, {44100, 24000}, {24000, 8000}} {
		from, to := r[0], r[1]
		c := newConverter(Format{Rate: from}, Format{Rate: to})
		in := tone(from, 1000, from) // one second
		var out []byte
		for len(in) > 0 { // in pieces that split samples
			n := min(777, len(in))
			out = append(out, c.convert(in[:n])...)
			in = in[n:]
		}
		out = append(out, c.finish()...)
		if d := len(out)/2 - to; d < -1 || d > 1 {
			t.Errorf("%d to %d: %d samples", from, to, len(out)/2)
		}
		got, want := samples(out), samples(tone(to, 1000, to))
		worst := 0.0
		for i := to / 10; i < to*9/10; i++ {
			worst = max(worst, math.Abs(got[i]-want[i]))
		}
		if worst > 60 { // 45 dB below the tone
			t.Errorf("%d to %d: off by %.0f", from, to, worst)
		}
	}
	// A tone the lower rate cannot represent has to disappear.
	c := newConverter(Format{Rate: 24000}, Format{Rate: 8000})
	out := samples(c.convert(tone(24000, 7000, 24000)))
	if level := rms(out[1000:7000]); level > 40 {
		t.Errorf("alias of level %.0f", level)
	}
}

func TestConvertEncoding(t *testing.T) {
	for _, e := range []Encoding{MuLaw, ALaw} {
		pcm := Format{Rate: 8000}
		in := tone(8000, 440, 800)
		small := newConverter(pcm, Format{Encoding: e}).convert(in)
		if len(small) != 800 {
			t.Fatal(len(small))
		}
		out := samples(newConverter(Format{Encoding: e}, pcm).convert(small))
		for i, v := range samples(in) {
			if d := math.Abs(out[i] - v); d > 0.04*math.Abs(v)+16 {
				t.Fatalf("%d: sample %d is %v, want %v", e, i, out[i], v)
			}
		}
		// Every code survives a round trip.
		for b := range 256 {
			f := Format{Encoding: e}
			got := f.append(nil, f.sample([]byte{byte(b)}))[0]
			if got != byte(b) && !(e == MuLaw && b == 0x7f) { // the second zero of µ-law
				t.Errorf("%d: %#x becomes %#x", e, b, got)
			}
		}
	}
	// Values from the tables of G.711.
	if toMuLaw(0) != 0xff || toMuLaw(32767) != 0x80 || toMuLaw(-32768) != 0 || toALaw(0) != 0xd5 || toALaw(32767) != 0xaa || toALaw(-32768) != 0x2a {
		t.Error("wrong codes")
	}
}

func TestFormat(t *testing.T) {
	if (Format{}).Duration(48000) != time.Second || (Format{Encoding: MuLaw}).Duration(800) != 100*time.Millisecond {
		t.Error("wrong duration")
	}
	if (Format{}).Bytes(20*time.Millisecond) != 960 || (Format{Encoding: ALaw}).Bytes(time.Second) != 8000 {
		t.Error("wrong number of bytes")
	}
	if (Format{Rate: 1}).check() == nil || (Format{Encoding: 9, Rate: 8000}).check() == nil || (Format{}).complete().check() != nil {
		t.Error("check")
	}
	same := newConverter(Format{}, Format{})
	if got := append(bytes.Clone(same.convert([]byte{1, 2, 3})), same.convert([]byte{4})...); !bytes.Equal(got, []byte{1, 2, 3, 4}) {
		t.Error(got)
	}
	f := wav(Format{Encoding: MuLaw}, []byte{1, 2})
	if len(f.Data) != 46 || string(f.Data[:4]) != "RIFF" || f.Data[20] != 7 || !f.IsAudio() {
		t.Error(f.Data)
	}
}
