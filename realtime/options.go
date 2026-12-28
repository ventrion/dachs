package realtime

import (
	"cmp"
	"errors"
	"fmt"
	"slices"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/pricing"
)

// Options are the settings of a session that do not depend on the provider. Give
// them to an agent or to [Connect] with [Configure]. The zero value is a spoken
// conversation in which the provider notices when somebody speaks.
type Options struct {
	// Format is the format of the audio written to and read from the session.
	// The session converts it if the provider wants another one.
	Format Format
	// Turns says how the turns of the person are found.
	Turns Turns
	// TextOutput has the model write instead of speak.
	TextOutput bool

	// NoTranscript turns off the transcription of what the person says, for
	// which most providers use a second model and charge extra. The history
	// then only says that something was said.
	NoTranscript bool
	// Transcriber is the model for transcriptions. The default is up to the
	// provider.
	Transcriber string
	// Language is what the person speaks, such as "de". It helps the
	// transcription, and is detected if it is empty.
	Language string
	// KeepAudio adds the recordings of both sides to the history as WAV files.
	// They take 48 KB per second in the default format. A realtime model that is
	// given the history gets the recording only where there is no transcript.
	KeepAudio bool

	// Unplayed returns how much of the audio that was read from the session has
	// not been played yet. Set it if the player keeps more than a tenth of a
	// second, or else the session believes that it has been heard. It is called
	// often and from several goroutines, and must not use the session.
	Unplayed func() time.Duration

	// Reconnects is how many times in a row the session tries to restore a lost
	// connection. The default is 5; a negative number turns it off.
	Reconnects int

	// Prices puts a price on every response, so that limits on the cost work.
	// The options of package pricing cannot do that, because to them the whole
	// session is one request.
	Prices *pricing.Table
}

// Turns says how the turns of the person are found. By default the provider
// listens for speech and silence, and speech interrupts the model.
type Turns struct {
	// Manual leaves it to the application: it calls [Session.Commit] when the
	// person has finished, for example because a button was released, and
	// [Session.Interrupt] when they begin while the model speaks.
	Manual bool
	// Semantic considers what is said, and not only the silence after it, to
	// find out whether the person has finished.
	Semantic bool
	// Sensitivity is "low", "medium" or "high": how readily a sound counts as
	// speech, or with Semantic a pause as the end of the turn.
	Sensitivity string
	// Silence is how long a pause ends the turn.
	Silence time.Duration
	// Lead is how much of the audio before the speech belongs to it.
	Lead time.Duration
	// Uninterrupted lets the model finish when the person speaks.
	Uninterrupted bool
	// Idle has the model say something if the person is silent for so long after
	// it has spoken.
	Idle time.Duration
}

// ProviderOptions marks Options as model settings, so that an agent can carry them.
func (*Options) ProviderOptions() {}

// Configure is an agent option that sets the options of its sessions. It has no
// effect on other runs, and replaces options set before as a whole.
func Configure(o Options) agent.Option {
	return agent.Settings(llm.Settings{Extra: []llm.ProviderOptions{&o}})
}

func (o *Options) complete() error {
	o.Format = o.Format.complete()
	if err := o.Format.check(); err != nil {
		return err
	}
	if !slices.Contains([]string{"", "low", "medium", "high"}, o.Turns.Sensitivity) {
		return fmt.Errorf("realtime: sensitivity %q is not low, medium or high", o.Turns.Sensitivity)
	}
	if t := o.Turns; t.Manual && t != (Turns{Manual: true}) {
		return errors.New("realtime: with Turns.Manual there is nothing else to set")
	}
	o.Reconnects = cmp.Or(o.Reconnects, 5)
	return nil
}
