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

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/chat"
	"github.com/ventrion/dachs/kit/compact"
	"github.com/ventrion/dachs/kit/memory"
	"github.com/ventrion/dachs/kit/remind"
	"github.com/ventrion/dachs/llm"
	_ "github.com/ventrion/dachs/provider/all"
	"github.com/ventrion/dachs/store"
	"github.com/ventrion/dachs/ui"
	"github.com/ventrion/dachs/ui/web"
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
