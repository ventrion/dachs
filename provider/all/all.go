// Package all makes every provider available to llm.Open, embedding.Open,
// imagegen.Open and transcribe.Open.
//
//	import _ "github.com/vinzenz/dachs/provider/all"
//
// Import single providers instead if the program needs only some.
package all

import (
	_ "github.com/vinzenz/dachs/provider/anthropic"
	_ "github.com/vinzenz/dachs/provider/bedrock"
	_ "github.com/vinzenz/dachs/provider/cohere"
	_ "github.com/vinzenz/dachs/provider/compat"
	_ "github.com/vinzenz/dachs/provider/deepgram"
	_ "github.com/vinzenz/dachs/provider/elevenlabs"
	_ "github.com/vinzenz/dachs/provider/fishaudio"
	_ "github.com/vinzenz/dachs/provider/google"
	_ "github.com/vinzenz/dachs/provider/groq"
	_ "github.com/vinzenz/dachs/provider/mistral"
	_ "github.com/vinzenz/dachs/provider/openai"
	_ "github.com/vinzenz/dachs/provider/openrouter"
	_ "github.com/vinzenz/dachs/provider/systemone"
	_ "github.com/vinzenz/dachs/provider/voyage"
	_ "github.com/vinzenz/dachs/provider/xai"
)
