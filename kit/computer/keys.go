package computer

import (
	"fmt"
	"strings"
	"unicode"
	"unicode/utf8"
)

// keysyms has the names that X gives to keys.
var keysyms = map[string]string{
	"ctrl": "ctrl", "control": "ctrl", "alt": "alt", "option": "alt", "shift": "shift", "super": "super", "meta": "super", "cmd": "super", "win": "super",
	"enter": "Return", "return": "Return", "tab": "Tab", "escape": "Escape", "esc": "Escape", "space": "space", "backspace": "BackSpace",
	"delete": "Delete", "insert": "Insert", "home": "Home", "end": "End", "pageup": "Prior", "page_up": "Prior", "pagedown": "Next", "page_down": "Next",
	"up": "Up", "down": "Down", "left": "Left", "right": "Right", "arrowup": "Up", "arrowdown": "Down", "arrowleft": "Left", "arrowright": "Right",
	"printscreen": "Print", "pause": "Pause", "menu": "Menu", "capslock": "Caps_Lock",
	"f1": "F1", "f2": "F2", "f3": "F3", "f4": "F4", "f5": "F5", "f6": "F6", "f7": "F7", "f8": "F8", "f9": "F9", "f10": "F10", "f11": "F11", "f12": "F12",
}

// chord returns the keys of a combination such as "ctrl+shift+t".
func chord(s string) ([]string, error) {
	var keys []string
	for rest := s; ; {
		name, after, more := strings.Cut(rest, "+")
		if name == "" || after == "" { // the key + itself, or the last one
			name, more = rest, false
		}
		name = strings.TrimSpace(name)
		sym := keysyms[strings.ToLower(name)]
		if r, size := utf8.DecodeRuneInString(name); sym == "" && name != "" && size == len(name) && unicode.IsPrint(r) {
			sym = keysym(r)
		}
		if sym == "" {
			return nil, fmt.Errorf("there is no key %q; use a single character or a name like Enter, Tab, Escape, Up, PageDown, F5, ctrl, alt, shift or super", name)
		}
		keys = append(keys, sym)
		if !more {
			return keys, nil
		}
		rest = after
	}
}

// keysym returns the name of the key for a character.
func keysym(r rune) string {
	switch {
	case r == '\n':
		return "Return"
	case r == '\t':
		return "Tab"
	case r < 0x80 && (unicode.IsLetter(r) || unicode.IsDigit(r)):
		return string(r)
	}
	return fmt.Sprintf("U%04X", r) // xdotool finds out how to produce it
}
