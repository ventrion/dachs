// Voice is a waiter to talk to in the browser. It answers questions about free
// tables and takes reservations.
//
//	cd realtime && OPENAI_API_KEY=… go run ./examples/voice   # then open http://127.0.0.1:7933
package main

import (
	"context"
	"embed"
	"fmt"
	"io/fs"
	"log"
	"net/http"
	"strings"
	"sync"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/llm"
	"github.com/ventrion/dachs/realtime"
	"github.com/ventrion/dachs/tool"
)

//go:embed page
var page embed.FS

// Restaurant knows who comes when.
type Restaurant struct {
	Tables int

	mu    sync.Mutex
	guest map[string][]string // by day
}

type Day struct {
	Day string `json:"day" description:"A day of the week, in English"`
}

func (r *Restaurant) free(day string) int { return r.Tables - len(r.guest[strings.ToLower(day)]) }

// Free says how many tables are left.
func (r *Restaurant) Free(_ context.Context, in Day) (int, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.free(in.Day), nil
}

type Reservation struct {
	Day
	Name string `json:"name" description:"The name of the guest"`
}

// Reserve keeps a table for somebody.
func (r *Restaurant) Reserve(_ context.Context, in Reservation) (string, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.free(in.Day.Day) <= 0 {
		return "", llm.Failf("There is no table left on %s.", in.Day.Day)
	}
	if r.guest == nil {
		r.guest = map[string][]string{}
	}
	day := strings.ToLower(in.Day.Day)
	r.guest[day] = append(r.guest[day], in.Name)
	return fmt.Sprintf("Reserved for %s on %s.", in.Name, in.Day.Day), nil
}

func handler(m realtime.Model, r *Restaurant) (http.Handler, error) {
	waiter, err := agent.New[string](nil, // the model comes with each conversation
		agent.Instructions("You are the waiter of the restaurant Dachsbau, on the telephone. Answer in one or two sentences, in the language of the guest."),
		agent.Tools(
			tool.New("free_tables", "How many tables are free on a day.", r.Free),
			tool.New("reserve", "Reserves a table.", r.Reserve),
		),
		realtime.Configure(realtime.Options{Turns: realtime.Turns{Semantic: true}}),
	)
	if err != nil {
		return nil, err
	}
	files, err := fs.Sub(page, "page")
	if err != nil {
		return nil, err
	}
	mux := http.NewServeMux()
	mux.Handle("GET /", http.FileServerFS(files))
	mux.HandleFunc("GET /talk", func(w http.ResponseWriter, r *http.Request) {
		line, err := realtime.AcceptBrowser(w, r)
		if err != nil {
			return // the answer has been sent
		}
		if err := talk(r.Context(), waiter, m, line); err != nil {
			log.Print(err)
		}
	})
	return mux, nil
}

func talk(ctx context.Context, waiter *agent.Agent[string], m realtime.Model, line *realtime.Line) error {
	defer line.Close()
	s, err := realtime.Connect(ctx, waiter, m)
	if err != nil {
		line.Send(ctx, message{Who: "trouble", Text: "The waiter is not available."})
		return err
	}
	defer s.Close()
	var showing sync.WaitGroup
	showing.Go(func() {
		for ev := range s.Events() {
			if m := show(ev); m != nil {
				line.Send(ctx, m) // the page may be gone, which Join notices
			}
		}
	})
	err = s.Join(ctx, line)
	showing.Wait()
	return err
}

// message is a line for the page.
type message struct {
	Who  string `json:"who"`
	Text string `json:"text"`
	// Draft says that a better version of the text will follow.
	Draft bool `json:"draft,omitzero"`
}

func show(ev agent.Event) *message {
	switch ev := ev.(type) {
	case *realtime.Heard:
		return &message{Who: "you", Text: ev.Text, Draft: !ev.Final}
	case *realtime.Said:
		text := ev.Text
		if ev.Interrupted {
			text += " …"
		}
		return &message{Who: "waiter", Text: text}
	case *agent.ToolFinished:
		return &message{Who: "tool", Text: ev.Result.Tool + ": " + ev.Result.Text}
	case *realtime.Trouble:
		log.Print(ev.Err)
		return &message{Who: "trouble", Text: "Something went wrong. Please say that again."}
	}
	return nil
}

func main() {
	// realtime.Gemini, realtime.XAI and the others work as well.
	h, err := handler(realtime.OpenAI{Voice: "marin", NoiseReduction: "far_field"}, &Restaurant{Tables: 3})
	if err != nil {
		log.Fatal(err)
	}
	log.Print("http://127.0.0.1:7933")
	log.Fatal(http.ListenAndServe("127.0.0.1:7933", h))
}
