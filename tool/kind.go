package tool

// Kind says what calls of a tool do to the world. Those who decide about calls
// or show them to people use it: planning first, permissions, editors.
type Kind string

// The kinds of tools. Only the first four are harmless.
const (
	// Reads is for tools that look something up: files, databases, the time.
	Reads Kind = "read"
	// Searches is for tools that look for something.
	Searches Kind = "search"
	// Fetches is for tools that get something from the internet.
	Fetches Kind = "fetch"
	// Thinks is for tools with which a model takes notes, plans or asks. They
	// change nothing outside of the conversation.
	Thinks Kind = "think"
	// Edits is for tools that write, move or delete files.
	Edits Kind = "edit"
	// Executes is for tools that run a command. By convention the command is in
	// the argument "command", and the exit code, once there is one, in the
	// Meta of the [Result] as the int "exit_code".
	Executes Kind = "execute"
)

// Harmless reports whether calls leave everything as it is. A tool that does not
// say what it does is not harmless.
func (k Kind) Harmless() bool {
	switch k {
	case Reads, Searches, Fetches, Thinks:
		return true
	}
	return false
}

// OfKind sets the kind of a tool.
func OfKind(k Kind) Option { return func(t *Tool) { t.Kind = k } }
