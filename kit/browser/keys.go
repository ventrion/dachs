package browser

import (
	"context"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/ventrion/dachs/llm"
)

// key is a key with the modifiers that are held down.
type key struct {
	name, code, text string
	number           int // its Windows virtual key code
	modifiers        int
}

var modifiers = map[string]int{"alt": 1, "control": 2, "ctrl": 2, "meta": 4, "shift": 8}

var keys = map[string]key{
	"enter": {name: "Enter", number: 13, text: "\r"}, "tab": {name: "Tab", number: 9}, "escape": {name: "Escape", number: 27},
	"backspace": {name: "Backspace", number: 8}, "delete": {name: "Delete", number: 46}, "insert": {name: "Insert", number: 45},
	"space": {name: " ", code: "Space", number: 32, text: " "}, "home": {name: "Home", number: 36}, "end": {name: "End", number: 35},
	"pageup": {name: "PageUp", number: 33}, "pagedown": {name: "PageDown", number: 34},
	"arrowleft": {name: "ArrowLeft", number: 37}, "arrowup": {name: "ArrowUp", number: 38},
	"arrowright": {name: "ArrowRight", number: 39}, "arrowdown": {name: "ArrowDown", number: 40},
	"f1": {name: "F1", number: 112}, "f2": {name: "F2", number: 113}, "f3": {name: "F3", number: 114}, "f4": {name: "F4", number: 115},
	"f5": {name: "F5", number: 116}, "f6": {name: "F6", number: 117}, "f7": {name: "F7", number: 118}, "f8": {name: "F8", number: 119},
	"f9": {name: "F9", number: 120}, "f10": {name: "F10", number: 121}, "f11": {name: "F11", number: 122}, "f12": {name: "F12", number: 123},
}

// parseKey understands names such as "Enter", "a", "+" and "Control+Shift+k".
func parseKey(s string) (key, error) {
	held, rest := 0, s
	for {
		name, after, ok := strings.Cut(rest, "+")
		if !ok || name == "" || after == "" {
			break
		}
		m := modifiers[strings.ToLower(strings.TrimSpace(name))]
		if m == 0 {
			return key{}, llm.Retryf("There is no key %q. Keys that can be held down are Alt, Control, Meta and Shift.", name)
		}
		held |= m
		rest = after
	}
	k, ok := keys[strings.ToLower(strings.TrimSpace(rest))]
	if r, size := utf8.DecodeRuneInString(rest); !ok && rest != "" && size == len(rest) && unicode.IsPrint(r) {
		k, ok = key{name: rest, text: rest}, true
		switch u := unicode.ToUpper(r); {
		case u >= 'A' && u <= 'Z':
			k.code, k.number = "Key"+string(u), int(u)
		case r >= '0' && r <= '9':
			k.code, k.number = "Digit"+rest, int(r)
		}
	}
	if !ok {
		return key{}, llm.Retryf("There is no key %q. Use a single character or a name like Enter, Tab, Escape, Backspace, Delete, Space, Home, End, PageUp, PageDown, ArrowLeft, ArrowRight, ArrowUp, ArrowDown or F1. To write text, use browser_type.", s)
	}
	if k.code == "" && k.number != 0 {
		k.code = k.name
	}
	k.modifiers = held
	if held&^modifiers["shift"] != 0 {
		k.text = "" // a shortcut does not write anything
	}
	return k, nil
}

func (s *session) key(ctx context.Context, t *tab, name string) error {
	k, err := parseKey(name)
	if err != nil {
		return err
	}
	params := map[string]any{"type": "rawKeyDown", "key": k.name, "code": k.code, "windowsVirtualKeyCode": k.number, "modifiers": k.modifiers}
	if k.text != "" {
		params["type"], params["text"] = "keyDown", k.text
	}
	if err := s.conn.call(ctx, t.session, "Input.dispatchKeyEvent", params, nil); err != nil {
		return err
	}
	delete(params, "text")
	params["type"] = "keyUp"
	return s.conn.call(ctx, t.session, "Input.dispatchKeyEvent", params, nil)
}
