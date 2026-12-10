package stt

import (
	"context"
	"errors"
	"time"
)

// Fallback is an ordered pair of recognizers. Primary is asked first; if it
// fails, or has not answered within its share of the time, Backup is asked
// for the same audio and its transcript is marked Transcript.Backup. Both
// run inside the context they are given, so a deadline set around the pair
// (the turn's transcription deadline) bounds the two together.
//
// A Primary that answers with no words has answered: silence is not a
// failure. If the context itself ends, Backup is not asked.
type Fallback struct {
	Primary, Backup Transcriber
	// PrimaryTimeout is how long Primary may take before Backup is asked.
	// When zero, Primary gets PrimaryShare of the time left on the
	// context's deadline, and all the time there is if the context has
	// none.
	PrimaryTimeout time.Duration
	// PrimaryTimeoutPerAudioSecond is added to PrimaryTimeout for each
	// second of audio, for a recognizer that takes longer over longer
	// clips.
	PrimaryTimeoutPerAudioSecond time.Duration
	// PrimaryShare is the part of the context's remaining time Primary may
	// use when PrimaryTimeout is zero; DefaultPrimaryShare when zero. An
	// explicit PrimaryTimeout is also cut to this share when it would
	// leave Backup less, so Backup always has time inside the deadline.
	PrimaryShare float64
	// OnFallback, when set, is told why Primary did not answer, just
	// before Backup is asked.
	OnFallback func(err error)
}

// DefaultPrimaryShare is the part of a deadline Fallback gives its Primary.
const DefaultPrimaryShare = 0.5

// ErrPrimaryTimeout is what OnFallback is given when Primary ran out of
// its time.
var ErrPrimaryTimeout = errors.New("stt: primary recognizer timed out")

var _ Transcriber = (*Fallback)(nil)

func (f *Fallback) primaryTimeout(ctx context.Context, samples int) time.Duration {
	d := f.PrimaryTimeout
	if d > 0 {
		d += time.Duration(int64(f.PrimaryTimeoutPerAudioSecond) * int64(samples) / 16000)
	}
	if dl, ok := ctx.Deadline(); ok {
		share := f.PrimaryShare
		if share <= 0 || share >= 1 {
			share = DefaultPrimaryShare
		}
		if most := time.Duration(float64(time.Until(dl)) * share); d <= 0 || d > most {
			d = most
		}
	}
	return d
}

// Transcribe asks Primary, then Backup if Primary failed or ran out of time.
func (f *Fallback) Transcribe(ctx context.Context, pcm16k []int16, lang string) (Transcript, error) {
	if f.Backup == nil {
		return f.Primary.Transcribe(ctx, pcm16k, lang)
	}
	pctx, cancel := ctx, context.CancelFunc(func() {})
	if d := f.primaryTimeout(ctx, len(pcm16k)); d > 0 {
		pctx, cancel = context.WithTimeout(ctx, d)
	}
	tr, err := f.Primary.Transcribe(pctx, pcm16k, lang)
	timedOut := pctx.Err() != nil && ctx.Err() == nil
	cancel()
	if err == nil {
		return tr, nil
	}
	if ctx.Err() != nil {
		return Transcript{}, err // the turn itself was cancelled or ran out of time
	}
	if f.OnFallback != nil {
		if timedOut {
			err = errors.Join(ErrPrimaryTimeout, err)
		}
		f.OnFallback(err)
	}
	tr, berr := f.Backup.Transcribe(ctx, pcm16k, lang)
	if berr != nil {
		return Transcript{}, errors.Join(err, berr)
	}
	tr.Backup = true
	return tr, nil
}
