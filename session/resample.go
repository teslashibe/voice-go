package session

import "github.com/teslashibe/voice-go/audio"

// streamResampler converts a stream between rates block by block with the
// same result as converting it in one piece: each block is resampled with
// enough real audio on both sides to cover audio.Resample's filter, and only
// the middle is kept. It holds back ctx input samples of look-ahead.
type streamResampler struct {
	from, to, up, down, ctx int
	buf                     []int16 // ctx samples of history, then input not yet converted
}

func newStreamResampler(from, to int) *streamResampler {
	g := gcd(from, to)
	up, down := to/g, from/g
	m := max(up, down)
	half := 12*m/up + 2 // audio.Resample's filter half-width, in input samples
	ctx := (half + down - 1) / down * down
	return &streamResampler{from: from, to: to, up: up, down: down, ctx: ctx, buf: make([]int16, ctx)}
}

// push adds input and returns the output it completes.
func (r *streamResampler) push(in []int16) []int16 {
	if r.from == r.to {
		return append([]int16(nil), in...)
	}
	r.buf = append(r.buf, in...)
	n := (len(r.buf) - 2*r.ctx) / r.down * r.down
	if n <= 0 {
		return nil
	}
	win := r.buf[:2*r.ctx+n]
	res := audio.Resample(win, r.from, r.to)
	out := append([]int16(nil), res[r.ctx*r.up/r.down:(r.ctx+n)*r.up/r.down]...)
	r.buf = append(r.buf[:0], r.buf[n:]...)
	return out
}

// flush returns the rest of the stream, as if silence followed, and starts over.
func (r *streamResampler) flush() []int16 {
	if r.from == r.to {
		return nil
	}
	pending := len(r.buf) - r.ctx
	if pending <= 0 {
		r.buf = r.buf[:r.ctx]
		clear(r.buf)
		return nil
	}
	pad := (r.down - pending%r.down) % r.down
	out := r.push(make([]int16, r.ctx+pad))
	want := pending * r.up / r.down
	if len(out) > want {
		out = out[:want]
	}
	r.buf = make([]int16, r.ctx)
	return out
}

func gcd(a, b int) int {
	for b != 0 {
		a, b = b, a%b
	}
	return a
}
