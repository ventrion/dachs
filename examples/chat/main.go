// Chat is a web page to talk with an agent. The conversations are kept on the
// server, so they survive a restart and can be searched by the agent.
//
//	go run ./examples/chat   # then open http://127.0.0.1:7932
package main

import (
	"cmp"
	"log"
	"net/http"
	"os"

	"github.com/vinzenz/dachs/agent"
	"github.com/vinzenz/dachs/chat"
	"github.com/vinzenz/dachs/kit/compact"
	"github.com/vinzenz/dachs/kit/memory"
	"github.com/vinzenz/dachs/kit/remind"
	"github.com/vinzenz/dachs/llm"
	_ "github.com/vinzenz/dachs/provider/all"
	"github.com/vinzenz/dachs/store"
	"github.com/vinzenz/dachs/ui"
	"github.com/vinzenz/dachs/ui/web"
)

func handler(model llm.Model, data store.Store) (http.Handler, error) {
	chats := &chat.Store{Data: store.Sub(data, "chats")}
	a, err := agent.New[string](model,
		agent.Name("Ada"),
		agent.Instructions("You are a friendly assistant."),
		remind.Time(remind.Clock{}),    // tells the model what time it is
		compact.Auto(compact.Config{}), // so that chats can go on for ever
		memory.Notes(memory.Config{Book: memory.Book{Store: store.Sub(data, "notes")}}),
	)
	if err != nil {
		return nil, err
	}
	return web.Handler(a, web.Options{Options: ui.Options{Chats: chats}}), nil
}

func main() {
	model, err := llm.Open(cmp.Or(os.Getenv("DACHS_MODEL"), "anthropic:claude-sonnet-5-6"))
	if err != nil {
		log.Fatal(err)
	}
	h, err := handler(model, store.Dir("chat-data"))
	if err != nil {
		log.Fatal(err)
	}
	log.Print("http://127.0.0.1:7932")
	log.Fatal(http.ListenAndServe("127.0.0.1:7932", h))
}
