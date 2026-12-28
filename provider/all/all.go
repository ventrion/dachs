// Package all makes every provider available to llm.Open, embedding.Open,
// imagegen.Open and transcribe.Open.
//
//	import _ "github.com/ventrion/dachs/provider/all"
//
// Import single providers instead if the program needs only some.
package all

import (
	_ "github.com/ventrion/dachs/provider/anthropic"
	_ "github.com/ventrion/dachs/provider/bedrock"
	_ "github.com/ventrion/dachs/provider/cohere"
	_ "github.com/ventrion/dachs/provider/compat"
	_ "github.com/ventrion/dachs/provider/deepgram"
	_ "github.com/ventrion/dachs/provider/elevenlabs"
	_ "github.com/ventrion/dachs/provider/fishaudio"
	_ "github.com/ventrion/dachs/provider/google"
	_ "github.com/ventrion/dachs/provider/groq"
	_ "github.com/ventrion/dachs/provider/mistral"
	_ "github.com/ventrion/dachs/provider/openai"
	_ "github.com/ventrion/dachs/provider/openrouter"
	_ "github.com/ventrion/dachs/provider/systemone"
	_ "github.com/ventrion/dachs/provider/voyage"
	_ "github.com/ventrion/dachs/provider/xai"
)
