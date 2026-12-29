// Package live tries real services, which costs a few cents. It does nothing
// unless DACHS_LIVE is set, and leaves out providers without a key:
//
//	DACHS_LIVE=1 ANTHROPIC_API_KEY=… go test -v ./internal/live
//
// DACHS_LIVE_MODELS replaces the models for chats, separated by spaces.
package live

import (
	"bytes"
	"cmp"
	"context"
	"errors"
	"image"
	"image/color"
	"image/draw"
	"image/png"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/embedding"
	"github.com/ventrion/dachs/imagegen"
	"github.com/ventrion/dachs/llm"
	_ "github.com/ventrion/dachs/provider/all"
	"github.com/ventrion/dachs/provider/anthropic"
	"github.com/ventrion/dachs/provider/compat"
	"github.com/ventrion/dachs/provider/openai"
	"github.com/ventrion/dachs/tool"
)

var models = cmp.Or(os.Getenv("DACHS_LIVE_MODELS"), "anthropic:claude-haiku-5-5 "+
	"azure:gpt-6-luna azure:gpt-6.1-sol azure:gpt-5.6-sol "+
	"openrouter:google/gemini-3.5-flash-lite openrouter:anthropic/claude-haiku-5.5")

var keys = map[string]string{"anthropic": "ANTHROPIC_API_KEY", "azure": "AZURE_OPENAI_API_KEY", "openrouter": "OPENROUTER_API_KEY", "openai": "OPENAI_API_KEY", "google": "GEMINI_API_KEY"}

func need(t *testing.T, provider string) context.Context {
	t.Helper()
	if os.Getenv("DACHS_LIVE") == "" {
		t.Skip("DACHS_LIVE is not set")
	}
	provider, _, _ = strings.Cut(provider, "-")
	if k := keys[provider]; k != "" && os.Getenv(k) == "" {
		t.Skip(k + " is not set")
	}
	ctx, cancel := context.WithTimeout(t.Context(), 90*time.Second)
	t.Cleanup(cancel)
	return ctx
}

func open(t *testing.T, id string) llm.Model {
	t.Helper()
	m, err := llm.Open(id)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func square() *llm.File {
	m := image.NewRGBA(image.Rect(0, 0, 128, 128))
	draw.Draw(m, m.Bounds(), image.NewUniform(color.RGBA{220, 0, 0, 255}), image.Point{}, draw.Src)
	var b bytes.Buffer
	png.Encode(&b, m)
	return llm.Data(b.Bytes(), "image/png")
}

type place struct {
	City string `json:"city" description:"Name of the city in English"`
}

type comparison struct {
	Warmest string  `json:"warmest" description:"The city where it is warmest"`
	Celsius float64 `json:"celsius" description:"The temperature there"`
	Note    *string `json:"note,omitempty" description:"Anything unusual, if there is something"`
}

func must[T any](v T, err error) func(*testing.T) T {
	return func(t *testing.T) T {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
		return v
	}
}

func TestChat(t *testing.T) {
	limit := agent.Settings(llm.Settings{MaxTokens: 3000})
	for _, id := range strings.Fields(models) {
		t.Run(id, func(t *testing.T) {
			need(t, strings.Split(id, ":")[0])
			t.Parallel()
			m := open(t, id)
			weather := tool.New("weather", "Current weather in a city, in degrees Celsius.", func(_ context.Context, in place) (float64, error) {
				c, ok := map[string]float64{"Oslo": -4, "Rome": 13, "Cairo": 21}[in.City]
				if !ok {
					return 0, llm.Retryf("no station in %q", in.City)
				}
				return c, nil
			})

			t.Run("tools and typed output", func(t *testing.T) {
				a := must(agent.New[comparison](m, limit, agent.Tools(weather)))(t)
				res := must(a.Run(need(t, ""), "Where is it warmest: Oslo, Rome or Cairo?"))(t)
				if res.Output.Warmest != "Cairo" || res.Output.Celsius != 21 || res.Usage.ToolCalls < 3 {
					t.Errorf("%+v %v", res.Output, res.Usage)
				}
				t.Log(res.Response().Model, res.Usage)
			})
			for _, mode := range []llm.OutputMode{llm.OutputTool, llm.OutputNative, llm.OutputPrompted} {
				t.Run("output "+string(mode), func(t *testing.T) {
					a := must(agent.New[comparison](m, limit, agent.OutputMode(mode)))(t)
					res, err := a.Run(need(t, ""), "Oslo has -4 degrees, Rome 13. Where is it warmest?")
					if errors.Is(err, llm.ErrUnsupported) {
						t.Skip(err)
					}
					if err != nil || res.Output.Warmest != "Rome" || res.Output.Celsius != 13 {
						t.Errorf("%+v %v", res, err)
					}
				})
			}
			t.Run("stream and continue", func(t *testing.T) {
				ctx := need(t, "")
				a := must(agent.New[string](m, limit, agent.Tools(weather)))(t)
				s := a.Stream(ctx, "My name is Grimbart. Look up the weather in Oslo and then tell me about it in three sentences.")
				n, all := 0, ""
				for text := range s.Text() {
					n, all = n+1, all+text
				}
				res := must(s.Result())(t)
				if n < 2 || !strings.Contains(all, res.Output) || !strings.Contains(all, "4") || res.Usage.OutputTokens == 0 {
					t.Errorf("%d pieces: %q, %q, %v", n, all, res.Output, res.Usage)
				}
				res = must(a.Run(ctx, "What is my name? Only the name.", agent.Continue(res.Conversation)))(t)
				if !strings.Contains(res.Output, "Grimbart") {
					t.Error(res.Output)
				}
			})
			t.Run("thinking", func(t *testing.T) {
				ctx := need(t, "")
				a := must(agent.New[string](m, agent.Settings(llm.Settings{MaxTokens: 6000}), agent.Thinking(llm.EffortLow), agent.Tools(weather)))(t)
				res := must(a.Run(ctx, "How many degrees warmer is it in Cairo than in Oslo? Look both up. Then multiply the difference by 17. Answer with the product only."))(t)
				if !strings.Contains(res.Output, "425") {
					t.Error(res.Output)
				}
				t.Logf("%v, %d characters of thoughts", res.Usage, len(res.Response().Thinking()))
				must(a.Run(ctx, "Thanks. Say bye.", agent.Continue(res.Conversation)))(t) // takes its own thoughts back
			})
			t.Run("image", func(t *testing.T) {
				a := must(agent.New[string](m, limit))(t)
				res := must(a.Run(need(t, ""), "Which colour is this? One word.", agent.Attach(square())))(t)
				if !strings.Contains(strings.ToLower(res.Output), "red") {
					t.Error(res.Output)
				}
			})
			t.Run("cut off", func(t *testing.T) {
				a := must(agent.New[comparison](m, agent.Settings(llm.Settings{MaxTokens: 16}), agent.OutputRetries(0)))(t)
				if res, err := a.Run(need(t, ""), "Oslo has -4 degrees, Rome 13. Where is it warmest? Add a long note."); err == nil {
					t.Errorf("%+v", res.Output)
				} else if _, ok := errors.AsType[*llm.APIError](err); ok {
					t.Error(err) // refused, so nothing was cut off
				}
			})
		})
	}
}

// Failures must be of the right kind.
func TestErrors(t *testing.T) {
	azure := func(a compat.Azure) openai.Client {
		c, _ := a.Client()
		return c
	}
	for _, c := range []struct {
		name, provider string
		model          func() llm.Model
		want           error
	}{
		{"anthropic key", "anthropic", func() llm.Model { return anthropic.Client{Key: "wrong"}.Model("claude-haiku-5-5") }, llm.ErrAuth},
		{"anthropic model", "anthropic", func() llm.Model { return anthropic.New("claude-nothing") }, llm.ErrNotFound},
		{"azure key", "azure", func() llm.Model { return azure(compat.Azure{Key: "wrong"}).Chat("gpt-6-luna") }, llm.ErrAuth},
		{"azure model", "azure", func() llm.Model { return azure(compat.Azure{}).Chat("gpt-nothing") }, llm.ErrNotFound},
	} {
		t.Run(c.name, func(t *testing.T) {
			ctx := need(t, c.provider)
			_, err := c.model().Generate(ctx, &llm.Prompt{Messages: llm.History{llm.UserText("Hi")}})
			if !errors.Is(err, c.want) {
				t.Errorf("not %v: %v", c.want, err)
			}
			t.Log(err)
		})
	}
}

type triage struct {
	_      struct{} `description:"Triage a support ticket."`
	Urgent bool     `json:"urgent" description:"Does this need a reply within the hour?"`
	Team   string   `json:"team" enum:"billing,technical,sales" description:"Which team owns it?"`
}

func TestDecisions(t *testing.T) {
	for _, name := range strings.Fields(cmp.Or(os.Getenv("DACHS_LIVE_DECISIONS"), "typesafe/jev-1.16 google/gemini-decision-2 nvidia/nemotron-3.5-decision-8b levanto/sage2")) {
		t.Run(name, func(t *testing.T) {
			ctx := need(t, "openrouter")
			a := must(agent.New[triage](open(t, "openrouter-decisions:"+name), agent.Instructions("You sort the mail of an online store.")))(t)
			res := must(a.Run(ctx, "I was charged twice for one order! Please pay it back."))(t)
			if res.Output.Team != "billing" || res.Response().Certainty == nil {
				t.Errorf("%+v", res.Output)
			}
			t.Logf("%+v %+v %v", res.Output, res.Response().Certainty, res.Usage)
		})
	}
}

func TestImages(t *testing.T) {
	for _, name := range strings.Fields(cmp.Or(os.Getenv("DACHS_LIVE_IMAGES"), "google/gemini-3.1-flash-lite-image")) {
		t.Run(name, func(t *testing.T) {
			ctx := need(t, "openrouter")
			m := must(imagegen.Open("openrouter:" + name))(t)
			res := must(m.Images(ctx, &imagegen.Request{Prompt: "A plain flat icon of a badger on a white background", AspectRatio: "1:1"}))(t)
			if len(res.Images) == 0 {
				t.Fatal("no image")
			}
			f := res.Images[0]
			t.Log(f.MediaType, len(f.Data), res.Usage)
			if dir := os.Getenv("DACHS_LIVE_FILES"); dir != "" {
				os.WriteFile(dir+"/"+strings.ReplaceAll(name, "/", "_")+"."+f.Extension(), f.Data, 0o644)
			}
			edited := must(m.Images(ctx, &imagegen.Request{Prompt: "Make this square blue", Input: []*llm.File{square()}}))(t)
			t.Log(edited.Images[0].MediaType, len(edited.Images[0].Data), edited.Usage)
		})
	}
}

func TestEmbeddings(t *testing.T) {
	ctx := need(t, "openrouter")
	m := must(embedding.Open("openrouter:cohere/embed-5-fast"))(t)
	docs := must(embedding.Documents(ctx, m, "The badger digs a den.", "Interest rates have risen."))(t)
	q := must(embedding.Query(ctx, m, "animals in the forest"))(t)
	if a, b := embedding.Cosine(q, docs[0]), embedding.Cosine(q, docs[1]); a <= b {
		t.Error(a, b)
	}
}
