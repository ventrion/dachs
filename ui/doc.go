// Package ui has what the protocols between a chat in the browser and an agent
// have in common. The packages below it are ready to use: ui/vercel for the
// Vercel AI SDK, ui/agui for AG-UI, and ui/web, which is a complete chat page.
// Use this one directly to serve a protocol of your own:
//
//	var o = ui.Options{Chats: chats, Owner: signedIn}
//
//	func serve(w http.ResponseWriter, r *http.Request) {
//		var in struct{ Chat, Text string }
//		if err := o.Read(w, r, &in); err != nil {
//			o.Fail(w, err)
//			return
//		}
//		turn := &ui.Turn{Chat: in.Chat, Messages: llm.History{llm.UserText(in.Text)}}
//		run, err := o.Start(r, turn)
//		if err != nil {
//			o.Fail(w, err)
//			return
//		}
//		out := o.SSE(w)
//		defer out.Close()
//		for ev := range o.Events(turn, assistant.Stream(o.Context(r), "", run)) {
//			switch ev := ev.(type) {
//			case *llm.PartDelta:
//				if out.Send(map[string]string{"text": ev.Text}) != nil {
//					return
//				}
//			case *ui.End:
//				...
//			}
//		}
//	}
//
// # What a malicious client can do
//
// Everything in a request is written by whoever sends it. This package assumes
// that the application knows who that is: put the handler behind your
// authentication, and have [Options.Owner] return the user. Then there are two
// ways to keep a conversation.
//
// With [Options.Chats] the server keeps it. Of what the client sends, only its
// new message, the answers to calls that are really pending, and the results of
// tools that are marked as [tool.External] are used. The rest is ignored. So let
// a tool whose result comes from a job on the server return [tool.AwaitResult],
// and do not mark it as external.
//
// Without it the client sends the whole conversation with every request, which
// is how both protocols work by default, and can invent any part of it: answers
// the model never gave, results no tool has returned. It can also repeat an
// old request. The model may believe all of that, so
//
//   - never let a tool rely on something that only the conversation says. A tool
//     that changes something checks the permissions of the user itself;
//   - keep the chats on the server if the model guards something from the user,
//     or if running an approved tool twice does harm.
//
// What such a client cannot do: have a tool run that the model has not called.
// Calls left open in a forged conversation are closed instead of executed, and
// an approval is only accepted together with a signature this server has given
// out for exactly that call, see [Options.Secret]. Neither can it speak with the
// authority of the application. System messages are dropped unless
// [Options.AllowSystem] is set, and so is everything a provider would resolve
// with the application's credentials: IDs of stored responses and files, the
// state of native tools, and URLs like gs:// or s3://; see [Options.AllowFile].
//
// [agent.SystemPrompt] is a part of the conversation that is not sent to the
// client. If the client holds the conversation, it is added again to each
// request.
//
// A web site the user happens to visit can also send requests, with the user's
// cookies. Only requests with the content type application/json are accepted,
// which browsers do not send to another site without asking it first. Do not
// allow foreign origins in a CORS configuration without thinking of this.
package ui
