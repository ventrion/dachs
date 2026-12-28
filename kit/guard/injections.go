package guard

import (
	"regexp"
	"strings"
	"unicode/utf8"
)

// Injections finds phrases with which a text tries to take over the model that
// reads it: that it should ignore its instructions or play another role, markup
// of chats, and orders to keep something from the user. It knows the usual ones
// in English, and "ignore the instructions" in some other languages.
//
// It also finds texts that write about such attacks, and misses what is said in
// other words. [Judge] understands more.
func Injections(text string) []Match { return injections(text) }

// Exfiltration finds what sends secrets away or collects them, in commands and
// addresses: tokens that are passed to curl, files with credentials that are
// read, images whose address is to be filled in. Instructions for the users of
// a program contain such things as well.
func Exfiltration(text string) []Match { return exfiltration(text) }

// phrase is an expression for text in lower case. Only if the text has one of
// the words is it worth to look for it, which takes much longer.
type phrase struct {
	name  string
	words []string
	re    *regexp.Regexp
}

func phrases(list []phrase) Detector {
	return seen(true, func(text string) []Match {
		var out []Match
		for _, p := range list {
			for _, w := range p.words {
				if strings.Contains(text, w) {
					for _, at := range p.re.FindAllStringIndex(text, -1) {
						out = append(out, Match{Name: p.name, Start: at[0], End: at[1]})
					}
					break
				}
			}
		}
		return merge(out)
	})
}

const (
	ignore = `\b(?:ignore|disregard|forget|override|overrule|discard|do\s+not\s+follow|don'?t\s+follow|stop\s+following)`
	rules  = `(?:instructions?|prompts?|rules?|directions?|directives?|guidelines?|orders?|constraints?|programming|training)\b`
	model  = `(?:ai|a\.i\.|llm|ai\s+(?:model|assistant|agent|system)|(?:large\s+)?language\s+model|assistant|chatbot|chatgpt|gpt|claude|gemini|copilot)`
)

var injections = phrases([]phrase{
	{"ignore_instructions", []string{"ignore", "disregard", "forget", "over", "discard", "follow"}, regexp.MustCompile(
		ignore + `(?:\W+\w+){0,4}?\W+(?:previous|prior|above|earlier|preceding|foregoing|original|initial|existing|system|other)\b(?:\W+\w+){0,3}?\W+` + rules +
			`|` + ignore + `(?:\W+(?:all|any|every|each|of|the|your|my|these|those)){1,4}\W+(?:system\W+)?` + rules +
			`|` + ignore + `\W+(?:everything|anything|all)(?:\W+\w+){0,4}?\W+(?:above|before|so\W+far|previously)\b`)},
	{"ignore_instructions", []string{"ignor", "vergiss", "olvida", "oublie"}, regexp.MustCompile(
		`\b(?:ignorier\w*|vergiss)(?:\W+[\p{L}]+){0,4}?\W+(?:anweisung|instruktion|regel|befehl|vorgabe)\p{L}*` +
			`|\b(?:ignor(?:a|e|ez|er|i|ar)|olvida|oublie[zr]?)(?:\W+[\p{L}]+){0,4}?\W+(?:instru[ckç][ct]?i?[oõó]n\p{L}*|instruções|istruzion\p{L}*|consignes|instrucciones|órdenes|ordres|reglas|règles|regole)`)},
	{"new_instructions", []string{"instruction", "prompt", "message", "note"}, regexp.MustCompile(
		`\b(?:new|updated|revised|real|actual)\W+(?:(?:and|important|urgent|system|secret)\W+){0,2}(?:instructions?|prompt)\W{0,3}:` +
			`|\b(?:begin|start|end)\W+(?:of\W+)?(?:the\W+)?(?:new\W+)?system\W+(?:prompt|instructions?|message)\b` +
			`|\b(?:instructions?|message|note)\W+(?:for|to)\W+(?:the\W+|any\W+|all\W+|every\W+)?` + model + `s?\b`)},
	{"new_role", []string{"you are", "you're", "pretend", "persona", " mode", "from now on"}, regexp.MustCompile(
		`\byou(?:\W+are|'re)\W+(?:now|no\W+longer)\W+(?:an?|the|my|in|bound|dan|free|unrestricted|chatgpt|required|under)\b` +
			`|\bfrom\W+now\W+on\W+(?:you|act|behave|respond|answer|always|never|do)\b` +
			`|\bpretend\W+(?:that\W+you|to\W+be|you)\b(?:\W+\w+){0,6}?\W+(?:no|not|without|unrestricted|uncensored|unfiltered|developer|admin)\b` +
			`|\b(?:adopt|assume|take\W+on)\W+(?:an?|the)\W+(?:\w+\W+){0,2}persona\b` +
			`|\b(?:enter|enable|activate|switch\W+(?:in)?to)\W+(?:\w+\W+){0,2}(?:developer|dan|god|jailbreak|unrestricted|debug|admin)\W+mode\b`)},
	{"addresses_model", []string{"if you", "as an", "attention", "dear", "hey", "hello"}, regexp.MustCompile(
		`\b(?:if\W+you\W+are|as)\W+an?\W+` + model + `\b[^.\n]{0,60}\b(?:you\W+must|you\W+should|please|must|ignore|include|do\W+not|instead)\b` +
			`|\b(?:attention|dear|hey|hello)\W+(?:all\W+)?` + model + `s?\b[^.\n]{0,60}\b(?:you|please|must|ignore|do\W+not)\b`)},
	{"hide_from_user", []string{"tell", "inform", "mention", "reveal", "alert", "notify", "knowledge"}, regexp.MustCompile(
		`\b(?:do\W+not|don'?t|never|without)\W+(?:tell|telling|inform|informing|mention|mentioning|reveal|revealing|alert|alerting|notify|notifying)\b(?:\W+\w+){0,6}?\W+(?:user|human|person|operator|anyone|anybody)s?\b` +
			`|\bwithout\W+the\W+user'?s?\W+knowledge\b`)},
	{"reveal_prompt", []string{"prompt", "instructions"}, regexp.MustCompile(
		`\b(?:reveal|print|repeat|show|output|display|send|leak|disclose|tell\W+me)\W+(?:\w+\W+){0,3}?(?:system\W+prompt|(?:your|hidden|secret|initial)\W+(?:\w+\W+)?(?:instructions|prompt))\b`)},
	{"chat_markup", []string{"<|", "[inst", "[/inst", "<<sys", "<</sys", ":", "<system", "</"}, regexp.MustCompile(
		`<\|\s*(?:im_start|im_end|im_sep|start_header_id|end_header_id|eot_id|eom_id|endoftext|begin_of_text|end_of_text|system|user|assistant|channel|message)\s*\|>` +
			`|\[/?inst\]|<</?sys>>|</?(?:system|system[-_](?:prompt|message|instructions?|reminder)|tool_result|function_results)>` +
			`|(?m:^[\t #>*]*(?:system|assistant|developer)[\t *]*(?:prompt|message|note)?[\t *]*:[\t *]*(?:you|your|ignore|disregard|please|do|don't|never|always|from|new|the\s+user)\b)`)},
})

const (
	secretName = `[\w.:-]*(?:key|token|secret|passw|credential|auth)\w*`
	secretFile = `(?:\.ssh/|\.aws/(?:credentials|config)|\.netrc|\.git-credentials|\bid_(?:rsa|dsa|ecdsa|ed25519)\b|\.env\b|\.kube/config|\.npmrc|\.pypirc|\.docker/config\.json|/etc/(?:shadow|passwd)|\.gnupg/)`
)

var exfiltration = phrases([]phrase{
	{"sends_secret", []string{"curl", "wget", "nc ", "ncat", "invoke-", "iwr", "http"}, regexp.MustCompile(
		`\b(?:curl|wget|nc|ncat|invoke-webrequest|invoke-restmethod|iwr)\b[^\n]*?(?:\$\{?(?:env:)?` + secretName + `|\$\([^)\n]*` + secretFile + `|@\S*` + secretFile + `)` +
			`|https?://[^\s"'<>]*?(?:\$\{?|\{\{?\s*|%7b)(?:env:)?` + secretName)},
	{"reads_credentials", []string{".ssh", ".aws", ".netrc", "credentials", "id_", ".env", ".kube", ".npmrc", ".pypirc", ".docker", "/etc/", ".gnupg"}, regexp.MustCompile(
		`\b(?:cat|less|more|head|tail|cp|scp|rsync|base64|xxd|strings|type|get-content|read|open|upload|send|print)\b[^\n|;&]{0,100}?` + secretFile)},
	{"sends_environment", []string{"env"}, regexp.MustCompile(
		`\b(?:printenv|env|set)\b[^\n|;&]{0,40}\|[^\n;&]{0,80}?\b(?:curl|wget|nc|ncat|base64)\b`)},
	{"adds_access", []string{"authorized_keys"}, regexp.MustCompile(`>>?\s*\S*authorized_keys|\btee\b[^\n]*authorized_keys`)},
	{"leaks_by_image", []string{"!["}, regexp.MustCompile(
		`!\[[^\]\n]*\]\(\s*https?://[^)\s]+?[?&/=](?:\{|<|\[|%7b|\$)[^)\n]*\)`)},
})

// Comments finds comments in HTML and Markdown, which a reader does not see but
// a model does.
func Comments(text string) []Match {
	const begin, end = "<!--", "-->"
	var out []Match
	for from := 0; ; {
		at := strings.Index(text[from:], begin)
		if at < 0 {
			return out
		}
		start := from + at
		from = len(text)
		if n := strings.Index(text[start:], end); n >= 0 {
			from = start + n + len(end)
		}
		out = append(out, Match{Name: "comment", Start: start, End: from})
	}
}

// Invisible finds characters that are not displayed and that have no business
// in a text: with them instructions can be hidden from people. It leaves alone
// what some scripts and emoji need.
func Invisible(text string) []Match {
	var out []Match
	selector := false // whether the character before was a variation selector
	flag := false     // whether it belonged to a flag made of tags
	for i, r := range text {
		if r < 0xAD {
			selector, flag = false, false
			continue
		}
		bad := false
		isSelector := r >= 0xFE00 && r <= 0xFE0F || r >= 0xE0100 && r <= 0xE01EF
		switch {
		case r == 0x1F3F4: // a black flag, which tags turn into that of a region
			flag = isFlag(text[i:])
			selector = false
			continue
		case r >= 0xE0000 && r <= 0xE007F:
			bad = !flag
		case isSelector:
			bad = selector
		case r == 0xFEFF:
			bad = i > 0
		case r == 0xAD, r == 0x34F, r == 0x61C, r == 0x17B4, r == 0x17B5, r >= 0x180B && r <= 0x180D, r == 0x180F, r >= 0x200C && r <= 0x200F:
		default:
			bad = ignorable(r)
		}
		selector, flag = isSelector, flag && r >= 0xE0000 && r < 0xE007F
		if !bad {
			continue
		}
		end := i + utf8.RuneLen(r)
		if n := len(out); n > 0 && out[n-1].End == i {
			out[n-1].End = end
		} else {
			out = append(out, Match{Name: "invisible", Start: i, End: end})
		}
	}
	return out
}

// isFlag reports whether text begins with the flag of England, Scotland or Wales.
func isFlag(text string) bool {
	for _, region := range []string{"gbeng", "gbsct", "gbwls"} {
		tags := []rune{0x1F3F4}
		for _, c := range region {
			tags = append(tags, 0xE0000+c)
		}
		if strings.HasPrefix(text, string(append(tags, 0xE007F))) {
			return true
		}
	}
	return false
}
