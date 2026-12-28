package acp

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"maps"
	"slices"
	"sync"
	"time"
	"uuid"

	"github.com/ventrion/dachs/agent"
	"github.com/ventrion/dachs/chat"
	"github.com/ventrion/dachs/internal/jsonrpc"
	"github.com/ventrion/dachs/internal/jsonx"
)

// Session is a conversation in an editor.
type Session struct {
	ID string
	// Dir is the absolute path of the directory the user works in, and Dirs are
	// further ones that belong to the project.
	Dir  string
	Dirs []string

	// Settings are what the user can choose in the editor while the session
	// lasts. Set them in [Options.Open].
	Settings []Setting
	// Commands are offered to the user, who calls them by writing /name. Set them
	// in [Options.Open].
	Commands []Command

	server *server
	ctx    context.Context
	cancel context.CancelFunc
	// options are those of every run, apart from those of settings.
	options []agent.Option

	storing sync.Mutex // held while the chat is saved for the first time; taken before mu
	stored  bool       // whether the chat is in the store
	title   string     // until then

	mu       sync.Mutex
	chosen   map[string]string  // values of settings that are not the first
	turn     context.CancelFunc // stops the current turn
	turnDone chan struct{}
	cleanup  []func()
	known    bool // whether the editor knows the session
	closed   bool
	kinds    map[string]string // of tools that were called, by name

	// What follows belongs to whoever has the turn.
	chat         *chat.Chat
	conversation agent.Conversation        // without a chat
	calls        map[string]*shownCall     // tool calls without a result, by their ID in the run
	used         map[string]bool           // IDs of tool calls that the editor knows
	remembered   map[string]agent.Decision // by scope
}

// Setting is something the user can choose, such as the model, how much it
// thinks, or whether the agent may change files.
type Setting struct {
	ID          string
	Name        string // for the user
	Description string
	// Category tells the editor what this is about: "mode" for what the agent may
	// do, "model", "model_config", "thought_level" or "speed".
	Category string
	// Values are what can be chosen. The first one applies until the user, or
	// [Session.Choose], chooses another.
	Values []Value
}

// Value is one of the values of a [Setting].
type Value struct {
	ID          string
	Name        string // for the user
	Description string
	// Options apply to the runs that begin while the value is chosen.
	Options []agent.Option
}

// Command is something the user can call by writing /name, maybe with more text
// behind it.
type Command struct {
	Name        string
	Description string
	// Hint says what to write behind the name. It is empty if there is nothing
	// to say.
	Hint string
	// Expand returns the prompt for the agent, with input being what the user has
	// written behind the name. If the prompt is empty the agent is not asked:
	// Expand has done everything itself, and maybe told the user with
	// [Session.Say]. Without Expand the agent gets what the user has written.
	Expand func(ctx context.Context, input string) (prompt string, err error)
}

// Cleanup calls fn when the session ends, or at once if it has. The function
// added last is called first.
func (s *Session) Cleanup(fn func()) {
	s.mu.Lock()
	ended := s.ctx.Err() != nil
	if !ended {
		s.cleanup = append(s.cleanup, fn)
	}
	s.mu.Unlock()
	if ended {
		fn()
	}
}

// Say shows a message to the user that is not part of the conversation. It does
// not work in [Options.Open], when the editor does not know the session yet.
func (s *Session) Say(text string) {
	s.update(messageChunk{"agent_message_chunk", uuid.NewV7().String(), textBlock(text)})
}

// Value returns the ID of the value that is chosen for a setting, or "" if there
// is no such setting.
func (s *Session) Value(setting string) string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.value(setting)
}

func (s *Session) value(setting string) string {
	if v, ok := s.chosen[setting]; ok {
		return v
	}
	for _, x := range s.Settings {
		if x.ID == setting {
			return x.Values[0].ID
		}
	}
	return ""
}

// Choose chooses a value for a setting, and shows it to the user. For example, an
// agent that has presented its plan can go on in another mode. The options of
// the value apply to runs that begin afterwards.
func (s *Session) Choose(ctx context.Context, setting, value string) error {
	if err := s.choose(ctx, setting, value); err != nil {
		return fmt.Errorf("acp: %w", err)
	}
	s.mu.Lock()
	known := s.known
	s.mu.Unlock()
	if known {
		s.tellSettings(true)
	}
	return nil
}

func (s *Session) choose(ctx context.Context, setting, value string) error {
	if s.find(setting, value) == nil {
		return invalid("There is no value %q for the setting %q", value, setting)
	}
	s.mu.Lock()
	s.chosen[setting] = value
	s.mu.Unlock()
	return s.save(ctx)
}

func (s *Session) find(setting, value string) *Value {
	for _, x := range s.Settings {
		if x.ID != setting {
			continue
		}
		for i := range x.Values {
			if x.Values[i].ID == value {
				return &x.Values[i]
			}
		}
	}
	return nil
}

// check finds mistakes in what the application has set.
func (s *Session) check() error {
	ids := map[string]bool{}
	for _, x := range s.Settings {
		if x.ID == "" || ids[x.ID] || len(x.Values) == 0 {
			return fmt.Errorf("acp: the setting %q has no ID, one that is in use, or no values", x.ID)
		}
		ids[x.ID] = true
		values := map[string]bool{}
		for _, v := range x.Values {
			if v.ID == "" || values[v.ID] {
				return fmt.Errorf("acp: a value of the setting %q has no ID or one that is in use", x.ID)
			}
			values[v.ID] = true
		}
	}
	return nil
}

// mode returns the index of the setting that is the mode, or -1.
func (s *Session) mode() int {
	return slices.IndexFunc(s.Settings, func(x Setting) bool { return x.Category == "mode" })
}

// state returns the settings for the editor.
func (s *Session) state() *sessionResponse {
	s.mu.Lock()
	defer s.mu.Unlock()
	out := &sessionResponse{}
	for _, x := range s.Settings {
		o := configOption{
			ID: x.ID, Name: cmp.Or(x.Name, x.ID), Description: x.Description, Category: x.Category,
			Type: "select", Current: jsonx.MustMarshal(s.value(x.ID)),
		}
		for _, v := range x.Values {
			o.Options = append(o.Options, configValue{Value: v.ID, Name: cmp.Or(v.Name, v.ID), Description: v.Description})
		}
		out.Options = append(out.Options, o)
	}
	if i := s.mode(); i >= 0 { // for editors that do not know settings yet
		out.Modes = &modes{Current: s.value(s.Settings[i].ID)}
		for _, v := range s.Settings[i].Values {
			out.Modes.Available = append(out.Modes.Available, mode{ID: v.ID, Name: cmp.Or(v.Name, v.ID), Description: v.Description})
		}
	}
	return out
}

func (s *Session) tellSettings(withMode bool) {
	s.update(map[string]any{"sessionUpdate": "config_option_update", "configOptions": s.state().Options})
	if withMode {
		s.tellMode()
	}
}

func (s *Session) tellMode() {
	if i := s.mode(); i >= 0 {
		s.update(map[string]string{"sessionUpdate": "current_mode_update", "currentModeId": s.Value(s.Settings[i].ID)})
	}
}

// announce tells the editor, which knows the session by now, what there is.
func (s *Session) announce() {
	s.mu.Lock()
	s.known = true
	s.mu.Unlock()
	if len(s.Commands) == 0 {
		return
	}
	type input struct {
		Hint string `json:"hint"`
	}
	type command struct {
		Name        string `json:"name"`
		Description string `json:"description"`
		Input       *input `json:"input,omitzero"`
	}
	var commands []command
	for _, c := range s.Commands {
		out := command{Name: c.Name, Description: c.Description}
		if c.Hint != "" {
			out.Input = &input{c.Hint}
		}
		commands = append(commands, out)
	}
	s.update(map[string]any{"sessionUpdate": "available_commands_update", "availableCommands": commands})
}

// update sends a session update. It fails only if the connection has ended, and
// then everything else ends too.
func (s *Session) update(u any) {
	s.server.conn.Notify(s.server.ctx, "session/update", map[string]any{"sessionId": s.ID, "update": u})
}

// begin starts a turn. The function it returns ends it.
func (s *Session) begin(ctx context.Context) (context.Context, func(), error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closed {
		return nil, nil, noSession(s.ID)
	}
	if s.turn != nil {
		return nil, nil, jsonrpc.Errorf(jsonrpc.CodeInvalidRequest, "The agent is still busy with the last prompt")
	}
	ctx, cancel := context.WithCancel(ctx)
	done := make(chan struct{})
	s.turn, s.turnDone = cancel, done
	return ctx, func() {
		cancel()
		s.mu.Lock()
		s.turn = nil
		s.mu.Unlock()
		close(done)
	}, nil
}

func (s *Session) cancelTurn() {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.turn != nil {
		s.turn()
	}
}

// close ends the session after its turn.
func (s *Session) close() {
	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		return
	}
	s.closed = true
	done := s.turnDone
	if s.turn != nil {
		s.turn()
	}
	s.mu.Unlock()
	if done != nil {
		<-done
	}
	s.cancel()
	s.mu.Lock()
	cleanup := s.cleanup
	s.cleanup = nil
	s.mu.Unlock()
	for _, fn := range slices.Backward(cleanup) {
		fn()
	}
}

// saved is what is stored of a session besides its conversation.
type saved struct {
	Dir      string            `json:"dir"`
	Dirs     []string          `json:"dirs,omitempty"`
	Settings map[string]string `json:"settings,omitempty"`
	Kinds    map[string]string `json:"kinds,omitempty"`
}

const savedKey = "acp"

func savedIn(i *chat.Info) saved {
	var out saved
	if jsonx.Convert(i.Meta[savedKey], &out) != nil {
		return saved{}
	}
	return out
}

func (s *Session) save(ctx context.Context) error {
	s.storing.Lock()
	defer s.storing.Unlock()
	if !s.stored {
		return nil // everything is saved with the first message
	}
	err := s.server.o.Chats.Update(ctx, s.server.o.Owner, s.ID, s.fill)
	if errors.Is(err, chat.ErrNotFound) {
		return nil // deleted by somebody else
	}
	return err
}

// fill puts what is to be saved into the metadata of the chat.
func (s *Session) fill(i *chat.Info) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if i.Meta == nil {
		i.Meta = map[string]any{}
	}
	i.Meta[savedKey] = saved{Dir: s.Dir, Dirs: s.Dirs, Settings: maps.Clone(s.chosen), Kinds: maps.Clone(s.kinds)}
	return nil
}

// store makes sure that the session has a chat which is stored.
func (s *Session) store(ctx context.Context, title string) error {
	if s.server.o.Chats == nil || s.chat != nil {
		return nil
	}
	s.storing.Lock()
	defer s.storing.Unlock()
	c := chat.New(s.server.o.Owner, s.ID)
	c.Title = cmp.Or(s.title, title)
	s.fill(&c.Info)
	if err := s.server.o.Chats.Save(ctx, c); err != nil {
		return err
	}
	s.chat, s.stored = c, true
	s.update(map[string]string{"sessionUpdate": "session_info_update", "title": c.Title, "updatedAt": time.Now().UTC().Format(time.RFC3339)})
	return nil
}

// retitle changes the title of a session that is not stored yet. For others it
// returns false.
func (s *Session) retitle(title string) bool {
	s.storing.Lock()
	defer s.storing.Unlock()
	if s.stored || s.server.o.Chats == nil {
		return false
	}
	s.title = title
	return true
}

// continued returns the option with which a run continues the conversation.
func (s *Session) continued() agent.Option {
	if s.chat != nil {
		return s.server.o.Chats.Continue(s.chat)
	}
	return agent.Continue(s.conversation)
}
