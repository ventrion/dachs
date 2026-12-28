package a2a

import (
	"context"
	"errors"
	"fmt"
	"io"
	"iter"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/ventrion/dachs/agenttest"
	"github.com/ventrion/dachs/chat"
	"github.com/ventrion/dachs/internal/safehttp"
	"github.com/ventrion/dachs/store"
)

// Several servers share the store.
func TestOtherServers(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		m, release := waiting()
		data := &store.Memory{}
		o := Options{Tasks: data, Chats: &chat.Store{Data: data}}
		one, two := serve(t, build[string](t, m), o), serve(t, build[string](t, m), o)
		two.names = one.names

		f := one.open(t.Context(), "SendStreamingMessage", saying("Hi"))
		f.expect(started("Hi"))
		two.call("GetTask", `{"id":"$task"}`, working("$task"))
		two.call("SendMessage", reply("$task", `{"text":"Hi"}`), "! -32004 The agent is still working on the task "+one.names["$task"]+"; wait for it, or cancel it")
		two.call("SendMessage", `{"message":{"role":"ROLE_USER","contextId":"$context","parts":[{"text":"Hi"}],"messageId":"m"}}`,
			"! -32004 The agent is still working on the task "+one.names["$task"]+"; wait for it, or cancel it")
		time.Sleep(5 * time.Minute) // it can take long
		two.call("ListTasks", `{"contextId":"$context"}`, `{"tasks":[{"id":"$task","contextId":"$context","status":{"state":"TASK_STATE_WORKING","timestamp":"*"}}],"nextPageToken":"","pageSize":50,"totalSize":1}`)
		g := two.open(t.Context(), "SubscribeToTask", `{"id":"$task"}`)
		g.expect(`{"task":` + working("$task") + `}`)
		time.Sleep(time.Minute)
		release <- "Hello."
		f.expect(chunk("Hello.", "first") + chunk("", "last") + status("TASK_STATE_COMPLETED"))
		g.expect(chunk("Hello.", "whole") + status("TASK_STATE_COMPLETED"))
		g.end()

		// Somebody follows and leaves.
		clear(one.names)
		f = one.open(t.Context(), "SendStreamingMessage", saying("Hi"))
		f.expect(started("Hi"))
		ctx, cancel := context.WithCancel(t.Context())
		g = two.open(ctx, "SubscribeToTask", `{"id":"$task"}`)
		g.expect(`{"task":` + working("$task") + `}`)
		cancel()
		g.end()

		two.call("CancelTask", `{"id":"$task"}`, `{"id":"$task","contextId":"$context","history":"*","status":{"state":"TASK_STATE_CANCELED","timestamp":"*"}}`)
		f.expect(status("TASK_STATE_CANCELED"))
		two.call("CancelTask", `{"id":"$task"}`, "! -32002 The task has already ended")
	})
}

// A server that is gone does not end its tasks.
func TestLostTasks(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		data := &store.Memory{}
		a := build[string](t, agenttest.Func(agenttest.Text("Fine.")))
		w := serve(t, a, Options{Tasks: data, Chats: &chat.Store{Data: data}})
		for id, age := range map[string]time.Duration{"new": 0, "old": time.Hour, "older": 2 * time.Hour, "swept": 3 * time.Hour} {
			if _, err := store.Save(t.Context(), data, store.Key(taskPrefix, "", id), &Task{ID: id, ContextID: "c", Status: Status{State: Working, Time: time.Now().Add(-age)}}, ""); err != nil {
				t.Fatal(err)
			}
		}
		// It does not react any more.
		if _, err := store.Save(t.Context(), data, store.Key(leasePrefix, "", "older"), lease{Until: time.Now().Add(10 * time.Second)}, ""); err != nil {
			t.Fatal(err)
		}
		lost := func(id string) string {
			return `{"id":"` + id + `","contextId":"c",%s"status":{"state":"TASK_STATE_FAILED","timestamp":"*","message":{"messageId":"*","role":"ROLE_AGENT","taskId":"` + id + `","contextId":"c","parts":[{"text":"The agent has stopped working on this task."}]}}}`
		}
		w.call("GetTask", `{"id":"old"}`, fmt.Sprintf(lost("old"), ""))
		w.call("GetTask", `{"id":"older"}`, `{"id":"older","contextId":"c","status":{"state":"TASK_STATE_WORKING","timestamp":"*"}}`)
		w.call("CancelTask", `{"id":"older"}`, "! -32002 The task has already ended")
		w.call("GetTask", `{"id":"new"}`, `{"id":"new","contextId":"c","status":{"state":"TASK_STATE_WORKING","timestamp":"*"}}`)
		w.call("CancelTask", `{"id":"new"}`, `{"id":"new","contextId":"c","status":{"state":"TASK_STATE_WORKING","timestamp":"*"}}`) // nobody listens

		if n, err := w.s.Sweep(t.Context(), 2*time.Hour); n != 0 || err != nil { // it only notices that the last one is lost
			t.Errorf("Sweep: %d, %v", n, err)
		}
		w.call("GetTask", `{"id":"swept"}`, fmt.Sprintf(lost("swept"), ""))
		time.Sleep(3 * time.Hour)
		w.call("SendMessage", saying("Hi"), `{"task":`+done("Hi", "Fine.")+`}`)
		if n, err := w.s.Sweep(t.Context(), 2*time.Hour); n != 3 || err != nil {
			t.Errorf("Sweep: %d, %v", n, err)
		}
		w.call("GetTask", `{"id":"old"}`, "! -32001 Task not found")
		w.call("GetTask", `{"id":"$task"}`, done("Hi", "Fine."))
	})
}

func TestShutdown(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		m, release := waiting()
		w := serve(t, build[string](t, m), Options{})
		all := make(chan string)
		for range 2 {
			f := w.open(t.Context(), "SendStreamingMessage", saying("Hi"))
			go func() {
				text := ""
				for x := f.next(); x != ""; x = f.next() {
					text += x
				}
				all <- text
			}()
		}
		stopped := make(chan error)
		go func() {
			ctx, cancel := context.WithTimeout(t.Context(), time.Minute)
			defer cancel()
			stopped <- w.s.Shutdown(ctx)
		}()
		time.Sleep(time.Second)
		if resp := w.do(w.request(t.Context(), `{"jsonrpc":"2.0","id":1,"method":"SendMessage","params":`+saying("Hi")+`}`)); resp.StatusCode != http.StatusServiceUnavailable {
			t.Errorf("a new task: %s", resp.Status)
		}
		release <- "Hello."
		if got := <-all; !strings.Contains(got, "TASK_STATE_COMPLETED") {
			t.Error(got)
		}
		if err := <-stopped; !errors.Is(err, context.DeadlineExceeded) {
			t.Error(err)
		}
		if got := <-all; !strings.Contains(got, "TASK_STATE_FAILED") || !strings.Contains(got, "The agent was stopped before it had finished.") {
			t.Error(got)
		}
		if err := w.s.Shutdown(t.Context()); err != nil {
			t.Error(err)
		}
	})
}

// faulty is a store that fails if told to.
type faulty struct {
	store.Memory
	mu  sync.Mutex
	bad func(method, key string) error
}

func (f *faulty) fails(method, key string) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.bad == nil {
		return nil
	}
	return f.bad(method, key)
}

func (f *faulty) set(bad func(method, key string) error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.bad = bad
}

func (f *faulty) Get(ctx context.Context, key string) (store.Item, error) {
	if err := f.fails("get", key); err != nil {
		return store.Item{}, err
	}
	return f.Memory.Get(ctx, key)
}

func (f *faulty) Put(ctx context.Context, key string, value []byte, revision string) (string, error) {
	if err := f.fails("put", key); err != nil {
		return "", err
	}
	return f.Memory.Put(ctx, key, value, revision)
}

func (f *faulty) Delete(ctx context.Context, key, revision string) error {
	if err := f.fails("delete", key); err != nil {
		return err
	}
	return f.Memory.Delete(ctx, key, revision)
}

func (f *faulty) List(ctx context.Context, q store.Query) iter.Seq2[store.Item, error] {
	return func(yield func(store.Item, error) bool) {
		if err := f.fails("list", q.Prefix); err != nil {
			yield(store.Item{}, err)
			return
		}
		f.Memory.List(ctx, q)(yield)
	}
}

func TestBrokenStore(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		data := &faulty{}
		var logged []string
		var mu sync.Mutex
		push := &http.Client{Transport: direct{http.HandlerFunc(func(http.ResponseWriter, *http.Request) {})}}
		w := serve(t, remover(t, agenttest.Func(agenttest.Call("delete", `{"file":"a.txt"}`))), Options{Tasks: data, Chats: &chat.Store{Data: data}, Push: true, PushClient: push, ErrorText: func(err error) string {
			mu.Lock()
			defer mu.Unlock()
			logged = append(logged, err.Error())
			return "Something went wrong."
		}})
		w.call("SendMessage", saying("Hi"), `{"task":{"id":"$task","contextId":"$context","history":"*","status":"*"}}`)
		on := func(method, prefix string) func(string, string) error {
			return func(m, key string) error {
				if m == method && strings.HasPrefix(key, prefix) {
					return errors.New("the disk is full")
				}
				return nil
			}
		}
		const broken = "! -32603 Something went wrong."
		withPush := strings.TrimSuffix(saying("Hi"), "}") + `,"configuration":{"taskPushNotificationConfig":{"url":"https://client.example.com"}}}`
		for _, x := range []struct{ method, prefix, call, params string }{
			{"get", taskPrefix, "GetTask", `{"id":"$task"}`},
			{"get", taskPrefix, "CancelTask", `{"id":"$task"}`},
			{"get", taskPrefix, "ListTasks", `{"contextId":"$context"}`},
			{"list", taskPrefix, "ListTasks", `{"contextId":"$context"}`},
			{"put", taskPrefix, "CancelTask", `{"id":"$task"}`},
			{"put", taskPrefix, "SendMessage", saying("Hi")},
			{"put", pushPrefix, "SendMessage", withPush},
			{"get", pushPrefix, "ListTaskPushNotificationConfigs", `{"taskId":"$task"}`},
			{"get", pushPrefix, "GetTaskPushNotificationConfig", `{"taskId":"$task"}`},
			{"get", pushPrefix, "DeleteTaskPushNotificationConfig", `{"taskId":"$task"}`},
			{"get", taskPrefix, "SendMessage", reply("$task", `{"text":"no"}`)},
			{"get", "chat/", "SendMessage", reply("$task", `{"text":"no"}`)},
			{"get", "chat/", "SendMessage", `{"message":{"role":"ROLE_USER","contextId":"$context","parts":[{"text":"Hi"}],"messageId":"m"}}`},
			{"get", taskPrefix, "SendMessage", `{"message":{"role":"ROLE_USER","contextId":"$context","parts":[{"text":"Hi"}],"messageId":"m"}}`},
			{"get", contextPrefix, "SendMessage", `{"message":{"role":"ROLE_USER","contextId":"$context","parts":[{"text":"Hi"}],"messageId":"m"}}`},
			{"put", contextPrefix, "SendMessage", `{"message":{"role":"ROLE_USER","contextId":"$context","parts":[{"text":"Hi"}],"messageId":"m"}}`},
		} {
			synctest.Wait() // for what the call before has left in the background
			data.set(on(x.method, x.prefix))
			w.call(x.call, x.params, broken)
		}
		data.set(nil)
		w.call("GetTask", `{"id":"$task"}`, `{"id":"$task","contextId":"$context","history":"*","status":{"state":"TASK_STATE_INPUT_REQUIRED","timestamp":"*","message":"*"}}`)

		for _, x := range []struct{ method, prefix string }{{"list", taskPrefix}, {"delete", taskPrefix}, {"delete", pushPrefix}} {
			data.set(on(x.method, x.prefix))
			if _, err := w.s.Sweep(t.Context(), 0); err == nil || !strings.Contains(err.Error(), "the disk is full") {
				t.Errorf("Sweep without %s: %v", x.method, err)
			}
		}
		if n := len(logged); n != 16 {
			t.Errorf("logged %d errors: %q", n, logged)
		}

		// While the agent works, others only see that it does not end.
		data.set(nil)
		clear(w.names)
		w.call("SendMessage", withPush, `{"task":{"id":"$task","contextId":"$context","history":"*","status":"*"}}`)
		synctest.Wait()
		n := 0
		data.set(func(m, key string) error {
			if m == "put" && strings.HasPrefix(key, taskPrefix) {
				if n++; n == 2 {
					return errors.New("the disk is full again")
				}
			}
			return on("get", pushPrefix)(m, key)
		})
		w.call("SendMessage", reply("$task", `{"text":"no"}`), `{"task":{"id":"$task","contextId":"$context","history":"*","status":"*"}}`)
		synctest.Wait()
		mu.Lock()
		if all := strings.Join(logged[16:], " "); all != "the disk is full again the disk is full" {
			t.Errorf("logged %q", all)
		}
		mu.Unlock()
		data.set(nil)
		w.call("GetTask", `{"id":"$task","historyLength":0}`, `{"id":"$task","contextId":"$context","status":{"state":"TASK_STATE_WORKING","timestamp":"*"}}`)
		time.Sleep(2 * time.Minute)
		data.set(on("get", leasePrefix))
		w.call("GetTask", `{"id":"$task","historyLength":0}`, broken)
		data.set(nil)
		w.call("GetTask", `{"id":"$task","historyLength":0}`, `{"id":"$task","contextId":"$context","status":{"state":"TASK_STATE_FAILED","timestamp":"*","message":"*"}}`)
	})
}

// Another server believes that this one is gone.
func TestTakenOver(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		m, release := waiting()
		data := &faulty{}
		data.set(func(method, key string) error {
			if method == "put" && strings.HasPrefix(key, leasePrefix) {
				return errors.New("broken")
			}
			return nil
		})
		o := Options{Tasks: data}
		one, two := serve(t, build[string](t, m), o), serve(t, build[string](t, m), o)
		two.names = one.names
		f := one.open(t.Context(), "SendStreamingMessage", saying("Hi"))
		f.expect(started("Hi"))
		time.Sleep(2 * time.Minute)
		failed := `{"id":"$task","contextId":"$context","history":"*","status":{"state":"TASK_STATE_FAILED","timestamp":"*","message":"*"}}`
		two.call("GetTask", `{"id":"$task"}`, failed)
		release <- "Hello."
		f.expect(chunk("Hello.", "first") + chunk("", "last") + status("TASK_STATE_COMPLETED"))
		one.call("GetTask", `{"id":"$task"}`, failed)
	})
}

// receiver collects notifications.
type receiver struct {
	mu   sync.Mutex
	got  []string
	fail func(r *http.Request) int
}

func (r *receiver) ServeHTTP(w http.ResponseWriter, in *http.Request) {
	data, _ := io.ReadAll(in.Body)
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.fail != nil {
		if status := r.fail(in); status != 0 {
			r.got = append(r.got, fmt.Sprintf("%s %d", in.URL, status))
			w.WriteHeader(status)
			return
		}
	}
	r.got = append(r.got, fmt.Sprintf("%s|%s|%s|%s|%s", in.URL, in.Header.Get("Authorization"), in.Header.Get("X-A2A-Notification-Token"), in.Header.Get("Content-Type"), data))
}

func (r *receiver) take() []string {
	r.mu.Lock()
	defer r.mu.Unlock()
	got := r.got
	r.got = nil
	return got
}

func TestPush(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		in := &receiver{}
		m := whole(agenttest.Call("delete", `{"file":"a.txt"}`), agenttest.Text("Done."))
		w := serve(t, remover(t, m), Options{Push: true, PushClient: &http.Client{Transport: direct{in}}})
		w.call("SendMessage", strings.TrimSuffix(saying("Hi"), "}")+`,"configuration":{"taskPushNotificationConfig":{
			"url":"https://client.example.com/webhook/a2a-notifications","authentication":{"scheme":"Bearer","credentials":"secure-client-token-for-task-aaa"}}}}`,
			`{"task":{"id":"$task","contextId":"$context","history":"*","status":"*"}}`)
		synctest.Wait()
		got := in.take()
		prefix := "https://client.example.com/webhook/a2a-notifications|Bearer secure-client-token-for-task-aaa||application/a2a+json|"
		if len(got) != 1 || !strings.HasPrefix(got[0], prefix) || !strings.Contains(got[0], "TASK_STATE_INPUT_REQUIRED") {
			t.Fatalf("got %q", got)
		}

		w.call("CreateTaskPushNotificationConfig", `{"taskId":"$task","id":"mine","url":"http://client.example.com/2","token":"secret"}`,
			`{"taskId":"$task","id":"mine","url":"http://client.example.com/2","token":"secret"}`)
		w.call("CreateTaskPushNotificationConfig", `{"taskId":"$task","id":"mine","url":"https://client.example.com/3","token":"secret"}`,
			`{"taskId":"$task","id":"mine","url":"https://client.example.com/3","token":"secret"}`)
		first := `{"taskId":"$task","id":"$first","url":"https://client.example.com/webhook/a2a-notifications","authentication":{"scheme":"Bearer","credentials":"secure-client-token-for-task-aaa"}}`
		w.call("ListTaskPushNotificationConfigs", `{"taskId":"$task"}`, `{"nextPageToken":"","configs":[`+first+`,{"taskId":"$task","id":"mine","url":"https://client.example.com/3","token":"secret"}]}`)
		w.call("GetTaskPushNotificationConfig", `{"taskId":"$task","id":"$first"}`, first)
		w.call("GetTaskPushNotificationConfig", `{"taskId":"$task","id":"other"}`, "! -32001 Push notification configuration not found")
		w.call("GetTaskPushNotificationConfig", `{"taskId":"other","id":"mine"}`, "! -32001 Task not found")
		w.call("ListTaskPushNotificationConfigs", `{"taskId":5}`, `{"jsonrpc":"2.0","id":1,"error":{"code":-32602,"message":"*"}}`)
		w.call("DeleteTaskPushNotificationConfig", `{"taskId":"$task","id":"$first"}`, `{}`)
		w.call("DeleteTaskPushNotificationConfig", `{"taskId":"$task","id":"$first"}`, `{}`)

		w.call("SendMessage", reply("$task", `{"text":"yes"}`), `{"task":{"id":"$task","contextId":"$context","history":"*","artifacts":"*","status":"*"}}`)
		synctest.Wait()
		got = in.take()
		if len(got) != 2 {
			t.Fatalf("got %q", got)
		}
		for i, want := range []string{chunk("Done.", "whole"), status("TASK_STATE_COMPLETED")} {
			body, ok := strings.CutPrefix(got[i], "https://client.example.com/3||secret|application/a2a+json|")
			if !ok {
				t.Errorf("got %s", got[i])
			}
			w.compare(`{"jsonrpc":"2.0","id":1,"result":`+body+`}`, want)
		}

		for params, want := range map[string]string{
			`"url":"ftp://x"`: "url: Not an address that notifications can be sent to",
			`"url":"https://user:password@example.com"`: "url: Not an address that notifications can be sent to",
			`"url":"https://"`:                          "url: Not an address that notifications can be sent to",
			`"url":":"`:                                 "url: Not an address that notifications can be sent to",
			`"url":"https://x","token":"a\nb"`:          "token: It cannot be sent in a header",
			`"url":"https://x","authentication":{"scheme":"Bearer a","credentials":"b"}`: "authentication: It cannot be sent in a header",
			`"url":"https://x","authentication":{"scheme":""}`:                           "authentication: It cannot be sent in a header",
			`"url":"https://x","id":"` + strings.Repeat("x", 300) + `"`:                  "id: It is too long",
		} {
			w.call("CreateTaskPushNotificationConfig", `{"taskId":"$task",`+params+`}`, "! -32602 Invalid parameters: "+want)
		}
		w.call("CreateTaskPushNotificationConfig", `{"taskId":"none","url":"https://x"}`, "! -32001 Task not found")
		for range 9 {
			w.call("CreateTaskPushNotificationConfig", `{"taskId":"$task","url":"https://x"}`, `{"taskId":"$task","url":"https://x","id":"*"}`)
		}
		w.call("CreateTaskPushNotificationConfig", `{"taskId":"$task","url":"https://x"}`, "! -32602 Invalid parameters: taskId: There can only be 10 addresses for a task")
	})
}

func TestPushThatFails(t *testing.T) {
	synctest.Test(t, func(t *testing.T) {
		in := &receiver{}
		tries := 0
		in.fail = func(r *http.Request) int {
			switch r.URL.Host {
			case "down":
				return http.StatusBadGateway
			case "gone":
				return http.StatusNotFound
			case "slow":
				if tries++; tries < 3 {
					return http.StatusTooManyRequests
				}
			}
			return 0
		}
		m := whole(agenttest.Call("delete", `{"file":"a.txt"}`), agenttest.Text("Done."))
		w := serve(t, remover(t, m), Options{Push: true, PushClient: &http.Client{Transport: direct{in}}})
		w.call("SendMessage", saying("Hi"), `{"task":{"id":"$task","contextId":"$context","history":"*","status":"*"}}`)
		synctest.Wait() // or its last update can go to the new addresses
		for _, host := range []string{"down", "gone", "slow"} {
			w.call("CreateTaskPushNotificationConfig", `{"taskId":"$task","url":"https://`+host+`/"}`, `{"taskId":"$task","url":"https://`+host+`/","id":"*"}`)
		}
		w.call("SendMessage", reply("$task", `{"text":"yes"}`), `{"task":{"id":"$task","contextId":"$context","history":"*","artifacts":"*","status":"*"}}`)
		time.Sleep(time.Minute)
		count := map[string]int{}
		for _, x := range in.take() {
			x, _, _ = strings.Cut(x, "|")
			count[x]++
		}
		if got := fmt.Sprint(count); got != "map[https://down/ 502:3 https://gone/ 404:1 https://slow/:2 https://slow/ 429:2]" {
			t.Error(got)
		}

		// Stopping the server ends the attempts.
		w.call("SendMessage", `{"message":{"role":"ROLE_USER","contextId":"$context","parts":[{"text":"Hi"}],"messageId":"m"},"configuration":{"taskPushNotificationConfig":{"url":"https://down/"}}}`, `{"task":"*"}`)
		ctx, cancel := context.WithTimeout(t.Context(), 500*time.Millisecond)
		defer cancel()
		if err := w.s.Shutdown(ctx); !errors.Is(err, context.DeadlineExceeded) {
			t.Error(err)
		}
		if got := in.take(); len(got) != 1 {
			t.Errorf("got %q", got)
		}
	})
}

// Without a client of its own, the server does not reach private networks.
func TestPushToPrivateNetworks(t *testing.T) {
	private := httptest.NewTLSServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) { t.Error("the server was reached") }))
	defer private.Close()
	logged := make(chan error, 1)
	w := serve(t, build[string](t, agenttest.Func(agenttest.Text("Hi."))), Options{Push: true, ErrorText: func(err error) string { logged <- err; return "" }})
	with := func(url string) string {
		return strings.TrimSuffix(saying("Hi"), "}") + `,"configuration":{"taskPushNotificationConfig":{"url":"` + url + `"}}}`
	}
	w.call("SendMessage", with("http://example.com"), "! -32602 Invalid parameters: url: Not an address that notifications can be sent to")
	w.call("SendMessage", with(private.URL), `{"task":`+done("Hi", "Hi.")+`}`)
	if err := <-logged; !errors.Is(err, safehttp.ErrBlocked) {
		t.Error(err)
	}
	r, _ := http.NewRequest("POST", "https://example.com", nil)
	if err := publicClient.CheckRedirect(r, nil); !errors.Is(err, http.ErrUseLastResponse) {
		t.Error(err)
	}
}
