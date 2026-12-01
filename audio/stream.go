package audio

// Resampler converts a stream between two sample rates one chunk at a time.
// It keeps the filter's state between chunks, so the joined output of
// Process calls followed by Flush matches what Resample makes from the whole
// stream at once. Resampling each chunk on its own instead restarts the
// filter at every chunk edge, which is heard as a click.
//
// A Resampler holds one stream's state and is not safe for concurrent use.
type Resampler struct {
	same     bool      // fromHz == toHz: samples pass through unchanged
	up, down int       // the rate ratio, toHz/fromHz in lowest terms
	h        []float64 // the low-pass filter, as Resample designs it
	centre   int

	// Output k is at position k*down + centre of the upsampled signal. To
	// keep these numbers small on long streams, every up outputs the count
	// and the input indices are moved back by down inputs, which leaves
	// every sum unchanged.
	k     int     // the next output's index, less the moves
	inEnd int     // one past the last input received, less the moves
	start int     // the input index buf[0] holds, less the moves
	buf   []int16 // the inputs still needed

	in, out int64 // inputs taken and outputs made since the stream began
}

// NewResampler returns a Resampler from fromHz to toHz. Like Resample, it
// suits rates whose ratio is a small fraction, such as 8, 16, 24 and
// 44.1 kHz. It panics if either rate is not positive.
func NewResampler(fromHz, toHz int) *Resampler {
	if fromHz <= 0 || toHz <= 0 {
		panic("audio: sample rates must be positive")
	}
	if fromHz == toHz {
		return &Resampler{same: true}
	}
	g := gcd(fromHz, toHz)
	up, down := toHz/g, fromHz/g
	h := lowpass(up, down)
	return &Resampler{up: up, down: down, h: h, centre: len(h) / 2}
}

// Process takes the next chunk of the stream and returns the output it
// completes. The filter looks a little ahead, so the last few output
// samples of a chunk wait for the next chunk, or for Flush. The returned
// slice is new; chunk is not kept.
func (r *Resampler) Process(chunk []int16) []int16 {
	if r.same {
		out := make([]int16, len(chunk))
		copy(out, chunk)
		return out
	}
	r.buf = append(r.buf, chunk...)
	r.inEnd += len(chunk)
	r.in += int64(len(chunk))
	var out []int16
	// Output k needs inputs up to (k*down + centre) / up.
	for (r.k*r.down+r.centre)/r.up < r.inEnd {
		out = append(out, r.next())
	}
	r.trim()
	return out
}

// Flush ends the stream: it returns the output still owed, reading the
// inputs after the end as silence, as Resample does. The Resampler is then
// ready for a new stream.
func (r *Resampler) Flush() []int16 {
	if r.same {
		return nil
	}
	total := r.in * int64(r.up) / int64(r.down)
	var out []int16
	for r.out < total {
		out = append(out, r.next())
	}
	*r = Resampler{up: r.up, down: r.down, h: r.h, centre: r.centre}
	return out
}

// next makes output k from the inputs held, with the same taps and in the
// same order as Resample, and moves on to output k+1.
func (r *Resampler) next() int16 {
	pos := r.k*r.down + r.centre
	var acc float64
	for j := pos % r.up; j < len(r.h); j += r.up {
		idx := (pos - j) / r.up // exact: pos - j is a multiple of up
		if idx < r.start {
			break // before the stream began
		}
		if idx < r.inEnd {
			acc += r.h[j] * float64(r.buf[idx-r.start])
		}
	}
	r.out++
	r.k++
	if r.k == r.up {
		r.k = 0
		r.inEnd -= r.down
		r.start -= r.down
	}
	return clip16(acc)
}

// trim drops the inputs no later output can reach.
func (r *Resampler) trim() {
	lo := r.k*r.down + r.centre - (len(r.h) - 1)
	first := lo / r.up
	if lo < 0 {
		first = (lo - r.up + 1) / r.up // round down
	}
	if drop := first - r.start; drop > 0 {
		if drop > len(r.buf) {
			drop = len(r.buf)
		}
		n := copy(r.buf, r.buf[drop:])
		r.buf = r.buf[:n]
		r.start += drop
	}
}
