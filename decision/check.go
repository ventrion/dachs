package decision

import (
	"errors"
	"fmt"
	"math"
	"strconv"
	"strings"

	"github.com/ventrion/dachs/llm"
)

// whichApplies is asked if only the options of a question say what it is about.
const whichApplies = "Which of these applies?"

// complete checks a question and makes sure that it asks something, which
// most services insist on.
func complete(q Question, l Limits) (Question, error) {
	if q == nil {
		return nil, errors.New("there is no question")
	}
	text, notes := q.about()
	names := map[string]bool{"": true, "question": true}
	for _, n := range notes {
		if names[n.Name] {
			return nil, fmt.Errorf("the note %q needs a name of its own", n.Name)
		}
		names[n.Name] = true
	}
	asks := text != "" || len(notes) > 0
	switch q := q.(type) {
	case YesNo:
		if !asks && q.Yes == "" && q.No == "" {
			return nil, errors.New("the question has no text")
		}
		if !asks {
			q.Text = whichApplies
		}
		return q, nil
	case Choice:
		if len(q.Options) < 2 {
			return nil, errors.New("a choice needs at least two options")
		}
		if l.Options > 0 && len(q.Options) > l.Options {
			return nil, fmt.Errorf("there are %d options, but the model takes at most %d", len(q.Options), l.Options)
		}
		seen := map[string]bool{}
		for _, o := range q.Options {
			if o.Name == "" || seen[o.Name] {
				return nil, fmt.Errorf("the option %q needs a name of its own", o.Name)
			}
			seen[o.Name] = true
		}
		if !asks {
			q.Text = whichApplies
		}
		return q, nil
	case Score:
		if len(q.Levels) < 2 {
			return nil, errors.New("a rubric needs at least two levels")
		}
		if l.Levels > 0 && len(q.Levels) > l.Levels {
			return nil, fmt.Errorf("there are %d levels, but the model takes at most %d", len(q.Levels), l.Levels)
		}
		if !asks {
			q.Text = whichApplies
		}
		return q, nil
	}
	return nil, fmt.Errorf("a question must be a YesNo, a Choice or a Score, not a %T", q)
}

// check compares an answer with its question.
func check(q Question, a Answer) error {
	switch q := q.(type) {
	case Choice:
		names := make([]string, len(q.Options))
		chosen := false
		for i, o := range q.Options {
			names[i] = o.Name
			chosen = chosen || o.Name == a.Choice
		}
		if !chosen {
			return fmt.Errorf("%q is not an option", a.Choice)
		}
		_, _, err := distribution(a, names)
		return err
	case Score:
		names := make([]string, len(q.Levels))
		for i := range q.Levels {
			names[i] = strconv.Itoa(i)
		}
		low, high, err := distribution(a, names)
		if err != nil {
			return err
		}
		if !results(low, high, a.Score) {
			return fmt.Errorf("the score %v does not result from the probabilities", a.Score)
		}
		return nil
	}
	if a.Choice != "" || len(a.Probabilities) > 0 {
		return errors.New("it is not an answer of yes or no")
	}
	if !isProbability(a.Yes) {
		return fmt.Errorf("%v is not a probability", a.Yes)
	}
	return nil
}

func isProbability(p float64) bool { return p >= 0 && p <= 1 } // which NaN is not

// floatError is how far a number may be off because the service has
// calculated it with 32 bits.
const floatError = 1e-6

// distribution checks the probabilities of an answer. Services round them to
// two decimals or more, so it returns between what they can have been, in the
// order of names.
func distribution(a Answer, names []string) (low, high []float64, err error) {
	if len(a.Probabilities) != len(names) {
		return nil, nil, fmt.Errorf("there are %d probabilities for %d possible answers", len(a.Probabilities), len(names))
	}
	if !isProbability(a.Confidence) {
		return nil, nil, fmt.Errorf("the confidence %v is not between 0 and 1", a.Confidence)
	}
	var sum, least, most float64
	for _, name := range names {
		p, ok := a.Probabilities[name]
		if !ok || !isProbability(p) {
			return nil, nil, fmt.Errorf("there is no probability for %q", name)
		}
		e := rounding(p)
		low, high = append(low, max(0, p-e)), append(high, min(1, p+e))
		sum, least, most = sum+p, least+max(0, p-e), most+min(1, p+e)
	}
	if sum == 0 || least > 1+floatError || most < 1-floatError {
		return nil, nil, fmt.Errorf("the probabilities add up to %.3f", sum)
	}
	return low, high, nil
}

// results reports whether score can be the mean of the levels if the
// probability of each is between low and high.
func results(low, high []float64, score float64) bool {
	rest := 1.0 // what is to be added to the lowest probabilities
	for _, p := range low {
		rest -= p
	}
	// The mean is smallest with the rest at the lowest levels, and greatest
	// with it at the highest.
	var smallest, greatest float64
	down, up := rest, rest
	for i := range low {
		add := min(down, high[i]-low[i])
		down -= add
		smallest += float64(i) * (low[i] + add)

		j := len(low) - 1 - i
		add = min(up, high[j]-low[j])
		up -= add
		greatest += float64(j) * (low[j] + add)
	}
	e := rounding(score) + floatError
	return score >= max(0, smallest-e) && score <= min(float64(len(low)-1), greatest+e)
}

// rounding returns how far v can be from the number it was rounded from.
func rounding(v float64) float64 {
	_, decimals, _ := strings.Cut(strconv.FormatFloat(v, 'f', -1, 64), ".")
	return max(math.Pow10(-max(2, len(decimals)))/2, floatError)
}

// invalid is the error for an answer that does not fit its question.
func invalid(info llm.Info, name string, err error) error {
	return &llm.APIError{
		Provider: info.Provider, Model: info.Name, Kind: llm.ErrBadResponse,
		Message: fmt.Sprintf("the answer to %q does not fit the question: %v", name, err),
	}
}
