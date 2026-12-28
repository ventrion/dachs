// Package tokens estimates how many tokens a conversation takes up when no
// provider has counted it.
package tokens

import (
	"unicode"

	"github.com/ventrion/dachs/llm"
)

// file is what an image or a page of a document costs, roughly.
const file = 1600

// Text estimates the tokens of a text. It is about a quarter of the letters for
// prose, and more for numbers, code, other scripts and encoded data.
func Text(s string) int {
	var quarters, run int // run is the length of the current word
	for _, r := range s {
		switch {
		case r > unicode.MaxLatin1:
			if run = 0; r > 0xffff {
				quarters += 8 // mostly emoji
			} else {
				quarters += 4
			}
		case r >= '0' && r <= '9':
			run++
			quarters += 2
		case unicode.IsLetter(r):
			if run++; run > 24 { // nothing that is in a dictionary
				quarters += 3
			} else {
				quarters++
			}
		case r == ' ' || r == '\n' || r == '\t':
			run = 0
			quarters++
		default:
			run = 0
			quarters += 3
		}
	}
	return (quarters + 3) / 4
}

// Message estimates the tokens of what a model reads of a message, with count
// for the text.
func Message(m llm.Message, count func(string) int) int {
	n := 4
	switch m := m.(type) {
	case *llm.Request:
		for _, p := range m.Parts {
			switch p := p.(type) {
			case *llm.SystemPart:
				n += count(p.Text)
			case *llm.UserPart:
				n += User(p, count)
			case *llm.ToolResultPart:
				if p.Stub != "" {
					n += count(p.Stub)
				} else {
					n += count(p.Text) + file*len(p.Files)
				}
			case *llm.RetryPart:
				n += count(p.Text)
			case *llm.ContextPart:
				n += count(p.Text)
			}
			n += 8
		}
	case *llm.Response:
		for _, p := range m.Parts {
			switch p := p.(type) {
			case *llm.TextPart:
				n += count(p.Text)
			case *llm.ThinkingPart:
				n += count(p.Text)
			case *llm.ToolCallPart:
				if p.Stub != "" {
					n += 8 + count(p.Stub)
				} else {
					n += 8 + count(p.Args)
				}
			case *llm.NativeCallPart:
				n += 8 + count(p.Args)
			case *llm.NativeResultPart:
				if s, ok := p.Result.(string); ok {
					n += count(s)
				} else {
					n += file
				}
			case *llm.FilePart:
				n += file
			case *llm.SpeechPart:
				n += count(p.Transcript)
			case *llm.CompactionPart:
				n += count(p.Summary) + len(p.Encrypted)/8
				for _, k := range p.Kept {
					n += User(k, count)
				}
			}
		}
	}
	return n
}

// User estimates the tokens of a message of the user.
func User(p *llm.UserPart, count func(string) int) int {
	n := 0
	for _, c := range p.Content {
		switch c := c.(type) {
		case llm.Text:
			n += count(string(c))
		case *llm.File:
			n += file
		}
	}
	return n
}
