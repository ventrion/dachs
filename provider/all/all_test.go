package all

import (
	"slices"
	"testing"

	"github.com/vinzenz/dachs/embedding"
	"github.com/vinzenz/dachs/imagegen"
	"github.com/vinzenz/dachs/llm"
	"github.com/vinzenz/dachs/transcribe"
)

func TestProviders(t *testing.T) {
	for _, x := range []struct {
		kind      string
		got, want []string
	}{
		{"llm", llm.Providers(), []string{"anthropic", "bedrock", "cohere", "deepseek", "google", "groq", "mistral", "ollama", "openai", "openrouter", "xai"}},
		{"llm", llm.Providers(), []string{"cloudflare-decisions", "google-decisions", "ollama-decisions", "openai-decisions", "openrouter-decisions", "systemone", "typesafe"}},
		{"embedding", embedding.Providers(), []string{"bedrock", "cloudflare", "cohere", "google", "mistral", "ollama", "openai", "openrouter", "voyage"}},
		{"imagegen", imagegen.Providers(), []string{"cloudflare", "google", "openai", "openrouter", "xai"}},
		{"transcribe", transcribe.Providers(), []string{"azure", "cohere", "deepgram", "elevenlabs", "fishaudio", "google", "groq", "mistral", "openai"}},
	} {
		for _, name := range x.want {
			if !slices.Contains(x.got, name) {
				t.Errorf("%s: %s is missing in %v", x.kind, name, x.got)
			}
		}
	}
}
