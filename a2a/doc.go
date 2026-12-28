// Package a2a connects agents over the network with the Agent2Agent protocol. It
// implements version 1.0 with the JSON-RPC binding. See https://a2a-protocol.org.
//
// # An agent for others
//
//	server := a2a.New(assistant, a2a.Options{
//		URL:   "https://example.com",
//		Chats: &chat.Store{Data: data},
//		Tasks: data,
//		Owner: func(r *http.Request) (string, error) { … },
//	})
//	http.Handle("/", server)
//	…
//	server.Shutdown(ctx)
//
// Every message begins a [Task], which goes on when the client has gone: the
// client can ask for it, follow it, cancel it, or be notified. The output of the
// agent becomes an artifact with the ID "output". If it is text, it is sent
// while it is written. What the agent says before it uses its tools becomes the
// message of a status update. Tool calls and thoughts are not shown.
//
// Tasks with the same context ID are one conversation, which is a chat of
// package chat. It has one task at a time.
//
// If the run pauses, the task is [InputRequired], and the next message for it is
// the answer; see [Question] for what is sent. This includes tools that need an
// approval, so the client decides about them. If that is not for the client to
// decide, use [agent.OnPaused] to ask somebody else. A text approves a call only
// if it consists of "yes", "approve" or "approved". [AuthRequired] is never used.
//
// # The agent of somebody else
//
//	travel := &a2a.Client{URL: "https://travel.example.com", Header: http.Header{"Authorization": {"Bearer " + token}}}
//	card, err := travel.Describe(ctx)
//	…
//	assistant, err := agent.New[string](model, agent.Tools(travel.Tool("travel_agent", card.String())))
//
// Without a model in between, use [Client.Send] or [Client.Stream]:
//
//	u, err := travel.Send(ctx, &a2a.Request{Message: a2a.Message{Parts: []a2a.Part{{Text: "Book a flight."}}}})
//	fmt.Println(u.Task.Text())
//
// What other agents say, including their cards, comes from outside, and may try
// to make a model do things.
package a2a
