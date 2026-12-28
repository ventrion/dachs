package guard

import "strings"

// Secrets finds keys and tokens that can be told by their form: those of
// Anthropic, OpenAI, AWS, GitHub, GitLab, Slack, Stripe, Google, npm, PyPI,
// Hugging Face, SendGrid and others, JSON web tokens, and private keys. The
// secret key that belongs to an AWS access key has no such form; use [Pattern]
// for it and for keys of your own.
func Secrets(text string) []Match { return secrets(text) }

var secrets = seen(false, func(text string) []Match {
	out := privateKeys(text)
	for _, t := range tokens {
		for _, prefix := range t.prefixes {
			out = append(out, t.find(text, prefix)...)
		}
	}
	return merge(append(out, webTokens(text)...))
})

// token is a kind of secret that starts with something fixed.
type token struct {
	name     string
	prefixes []string
	chars    string // that can follow, besides letters and digits
	min, max int    // number of characters that follow; no max means any number
}

// Of tokens with the same start, the more specific ones come first.
var tokens = []token{
	{"anthropic_key", []string{"sk-ant-"}, "_-", 20, 0},
	{"openai_key", []string{"sk-"}, "_-", 20, 0},
	{"aws_access_key", []string{"AKIA", "ASIA"}, "", 16, 16},
	{"github_token", []string{"ghp_", "gho_", "ghu_", "ghs_", "ghr_", "github_pat_"}, "_", 20, 0},
	{"gitlab_token", []string{"glpat-", "gldt-", "glrt-"}, "_-.", 20, 0},
	{"slack_token", []string{"xoxb-", "xoxp-", "xoxo-", "xoxr-", "xoxa-", "xoxs-", "xoxe-", "xoxe.", "xapp-"}, "-.", 10, 0},
	{"slack_webhook", []string{"https://hooks.slack.com/services/"}, "/", 20, 0},
	{"stripe_key", []string{"sk_live_", "sk_test_", "rk_live_", "rk_test_", "whsec_"}, "+/=", 20, 0},
	{"google_key", []string{"AIza"}, "_-", 35, 35},
	{"google_key", []string{"AQ."}, "_-", 40, 200},
	{"google_secret", []string{"GOCSPX-"}, "_-", 20, 0},
	{"google_token", []string{"ya29."}, "_-.", 20, 0},
	{"npm_token", []string{"npm_"}, "", 36, 0},
	{"pypi_token", []string{"pypi-"}, "_-", 50, 0},
	{"huggingface_token", []string{"hf_"}, "", 30, 0},
	{"sendgrid_key", []string{"SG."}, "_-.", 40, 0},
	{"digitalocean_token", []string{"dop_v1_", "doo_v1_", "dor_v1_"}, "", 40, 0},
}

func (t token) find(text, prefix string) []Match {
	var out []Match
	for from := 0; ; {
		at := strings.Index(text[from:], prefix)
		if at < 0 {
			return out
		}
		start := from + at
		from = start + len(prefix)
		if start > 0 && alnum(text[start-1]) {
			continue
		}
		end := from
		for end < len(text) && (t.max == 0 || end-from <= t.max) && (alnum(text[end]) || strings.IndexByte(t.chars, text[end]) >= 0) {
			end++
		}
		n := end - from
		good := n >= t.min && (t.max == 0 || n <= t.max)
		if t.name == "openai_key" && !strings.ContainsAny(text[from:end], "0123456789") {
			good = false // Its start is so short that names in style sheets have it too.
		}
		if good {
			out = append(out, Match{Name: t.name, Start: start, End: end})
		}
		if good || t.max == 0 { // Otherwise what starts in between is no better.
			from = end
		}
	}
}

// webTokens finds JSON web tokens: three pieces in Base64, of which the first
// two are objects.
func webTokens(text string) []Match {
	piece := func(i int) int {
		for i < len(text) && (alnum(text[i]) || text[i] == '_' || text[i] == '-') {
			i++
		}
		return i
	}
	var out []Match
	for from := 0; ; {
		at := strings.Index(text[from:], "eyJ")
		if at < 0 {
			return out
		}
		start := from + at
		from = start + 3
		if start > 0 && alnum(text[start-1]) {
			continue
		}
		from = piece(start) // whatever starts in between ends there as well
		if from-start < 10 || !strings.HasPrefix(text[from:], ".eyJ") {
			continue
		}
		end := piece(from + 1)
		if end-from < 10 || end == len(text) || text[end] != '.' {
			continue
		}
		end = piece(end + 1)
		out = append(out, Match{Name: "jwt", Start: start, End: end})
		from = end
	}
}

// privateKeys finds blocks in the PEM format. Line breaks can be written as \n,
// and the end can be missing.
func privateKeys(text string) []Match {
	const begin, end, dashes = "-----BEGIN ", "-----END ", "-----"
	var out []Match
	for from := 0; ; {
		at := strings.Index(text[from:], begin)
		if at < 0 {
			return out
		}
		start := from + at
		from = start + len(begin)
		label, _, ok := strings.Cut(text[from:min(from+60, len(text))], dashes)
		if !ok || !strings.HasSuffix(label, "PRIVATE KEY") && !strings.HasSuffix(label, "PRIVATE KEY BLOCK") {
			continue
		}
		from += len(label) + len(dashes)
		body, i, chars := pemBody(text, from)
		closed := strings.HasPrefix(text[i:], end)
		if !closed && chars < 16 { // somebody writes about keys
			continue
		}
		if !closed {
			i = body
		} else {
			i += len(end)
			if n := strings.Index(text[i:min(i+60, len(text))], dashes); n >= 0 {
				i += n + len(dashes)
			}
		}
		out = append(out, Match{Name: "private_key", Start: start, End: i})
		from = i
	}
}

// pemBody returns where the body of a block ends that starts at i, without and
// with the line breaks behind it, and how many characters of the key it has.
func pemBody(text string, i int) (end, next, chars int) {
	end = i
	for {
		// Line breaks, real ones and written ones, and what quotes add to them.
		for i < len(text) {
			if strings.IndexByte(" \t\r\n", text[i]) >= 0 {
				i++
			} else if text[i] == '\\' && i+1 < len(text) && strings.IndexByte("nr\n\\", text[i+1]) >= 0 {
				i++
				if text[i] != '\\' {
					i++
				}
			} else {
				break
			}
		}
		word := i
		for word < len(text) && (alnum(text[word]) || strings.IndexByte("+/=", text[word]) >= 0) {
			word++
		}
		atEnd := word == len(text)
		switch {
		case word == i:
			return end, i, chars
		case word-i >= 16, atEnd && strings.ContainsAny(text[end:i], "\r\n\\"), !atEnd && strings.IndexByte("\r\n\\\"'", text[word]) >= 0, strings.HasPrefix(text[word:], "-----"):
			chars += word - i
			i, end = word, word
		default:
			// A header such as "DEK-Info: AES-128-CBC,…"
			line := text[i:min(i+1024, len(text))]
			if n := strings.IndexAny(line, "\n\\"); n >= 0 {
				line = line[:n]
			}
			name, _, ok := strings.Cut(line, ": ")
			if !ok || strings.ContainsFunc(name, func(r rune) bool { return r != '-' && (r > 'z' || !alnum(byte(r))) }) {
				return end, i, chars
			}
			i += len(line)
		}
	}
}
