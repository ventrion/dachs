package realtime

import (
	"io"
	"slices"
	"sync"
	"time"

	"github.com/ventrion/dachs/llm"
)

const (
	// maxQueued is how much audio waits for the application to read it.
	maxQueued = 5 * time.Minute
	// maxRead keeps reads short, because the session can only tell from the
	// next one that the audio has been played.
	maxRead = 100 * time.Millisecond
)

// speech is the audio of one piece of a response. The counts are bytes in the
// format of the session and belong to the player.
type speech struct {
	item         string
	part         *llm.SpeechPart
	total, heard int
	kept         []byte // for Options.KeepAudio
}

// chunk is audio on its way to the person.
type chunk struct {
	speech *speech
	audio  []byte
}

// player holds what the model says until it is read, and works out how much of
// it has been heard.
type player struct {
	format   Format
	unplayed func() time.Duration
	// progress receives a value when something more has been heard.
	progress chan struct{}

	mu    sync.Mutex
	cond  sync.Cond
	queue []chunk
	given []chunk // read, but not known to be played
	size  int     // of queue
	rest  []byte  // of a sample of which the reader has the beginning
	busy  int     // bytes of the last read, which the reader is dealing with
	used  bool    // somebody reads
	ended bool
	over  chan struct{} // closed when it has ended
	line  *Line         // that reads, if there is one
	// flushes is how many times what was not heard has been thrown away.
	flushes int
}

func newPlayer(o *Options) *player {
	p := &player{format: o.Format, unplayed: o.Unplayed, progress: make(chan struct{}, 1), over: make(chan struct{})}
	p.cond.L = &p.mu
	return p
}

// add queues audio and returns how much had to be thrown away for it.
func (p *player) add(s *speech, audio []byte) (dropped time.Duration) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if len(audio) == 0 || p.ended {
		return 0
	}
	s.total += len(audio)
	p.queue = append(p.queue, chunk{s, audio})
	p.size += len(audio)
	n := 0
	for limit := p.format.Bytes(maxQueued); p.size > limit; p.queue = p.queue[1:] {
		c := p.queue[0]
		c.speech.heard += len(c.audio) // or else the response would never be finished
		p.size -= len(c.audio)
		n += len(c.audio)
	}
	p.cond.Signal()
	if !p.used {
		return 0
	}
	return p.format.Duration(n)
}

// join has a line read the audio, and reports whether it is the first one.
func (p *player) join(line *Line) bool {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.line != nil {
		return false
	}
	p.line, p.unplayed, line.flushes = line, line.unplayed, p.flushes
	return true
}

func (p *player) Read(b []byte) (int, error) {
	n, _, err := p.take(b)
	return n, err
}

// take is Read, and also returns the value of flushes at that time.
func (p *player) take(b []byte) (n, flushes int, err error) {
	if len(b) == 0 {
		return 0, 0, nil
	}
	p.settle(true)
	p.mu.Lock()
	defer p.mu.Unlock()
	if len(p.rest) > 0 { // even if the speech is interrupted, or else everything after it would be noise
		n = copy(b, p.rest)
		p.rest = p.rest[n:]
		return n, p.flushes, nil
	}
	for len(p.queue) == 0 {
		if p.ended {
			return 0, 0, io.EOF
		}
		p.cond.Wait()
	}
	c, width := &p.queue[0], p.format.width()
	n = min(len(b)-len(b)%width, len(c.audio), p.format.Bytes(maxRead))
	if n == 0 {
		n = width
	}
	p.rest = c.audio[copy(b, c.audio[:n]):n]
	p.given = append(p.given, chunk{c.speech, c.audio[:n]})
	p.busy = n
	p.size -= n
	if c.audio = c.audio[n:]; len(c.audio) == 0 {
		p.queue = p.queue[1:]
	}
	return n - len(p.rest), p.flushes, nil
}

// settle finds out what has been played by now. back is set if the reader has
// dealt with what it was given last.
func (p *player) settle(back bool) {
	p.mu.Lock()
	defer p.mu.Unlock()
	var waiting time.Duration
	if p.unplayed != nil {
		waiting = p.unplayed() // with the lock, or else it could be about an earlier read
	}
	if back {
		p.used, p.busy = true, 0
	}
	played := -p.busy - p.format.Bytes(waiting)
	for _, c := range p.given {
		played += len(c.audio)
	}
	if played <= 0 {
		return
	}
	for played > 0 {
		c := &p.given[0]
		n := min(played, len(c.audio))
		c.speech.heard += n
		played -= n
		if c.audio = c.audio[n:]; len(c.audio) == 0 {
			p.given = p.given[1:]
		}
	}
	select {
	case p.progress <- struct{}{}:
	default:
	}
}

// flush throws away everything that has not been heard.
func (p *player) flush() {
	p.settle(false)
	p.mu.Lock()
	defer p.mu.Unlock()
	p.queue, p.given, p.size, p.busy = nil, nil, 0, 0
	p.flushes++
	if p.line != nil {
		p.line.flushed(p.flushes)
	}
}

// withdraw throws away speeches if nobody has heard anything of them, and
// reports whether that is so.
func (p *player) withdraw(speeches []*speech) bool {
	p.mu.Lock()
	defer p.mu.Unlock()
	of := func(c chunk) bool { return slices.Contains(speeches, c.speech) }
	if !p.used && len(speeches) > 0 || slices.ContainsFunc(p.given, of) || slices.ContainsFunc(speeches, func(s *speech) bool { return s.heard > 0 }) {
		return false
	}
	p.queue = slices.DeleteFunc(p.queue, func(c chunk) bool {
		if of(c) {
			p.size -= len(c.audio)
		}
		return of(c)
	})
	return true
}

// read reports whether somebody reads the audio.
func (p *player) read() bool {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.used
}

// heard returns how much of a speech has been heard, and how much there is. If
// nobody reads the audio, the transcript is all that matters, and everything
// counts as heard.
func (p *player) heard(s *speech) (heard, total int) {
	p.mu.Lock()
	defer p.mu.Unlock()
	if !p.used {
		return s.total, s.total
	}
	return s.heard, s.total
}

// end lets the reader have what is left and then io.EOF.
func (p *player) end() {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.ended = true
	close(p.over)
	p.cond.Broadcast()
}
