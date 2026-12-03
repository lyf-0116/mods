package main

import (
	"slices"

	"github.com/charmbracelet/mods/internal/proto"
)

// turnSpan is a contiguous range of messages that starts at a user message
// and contains that prompt together with the assistant and tool messages it
// produced before the next user prompt.
type turnSpan struct {
	start int
	end   int
}

// trimHistory builds a request-only view of messages that stays within the
// given character budget.
//
// Every system (and configured role) message is always kept, as is the
// newest user message. Older turns are dropped whole, starting from the
// oldest, so an assistant tool call and the tool results it triggered are
// always kept or dropped together.
//
// The input is never modified and the returned slice is independent of it,
// which lets the caller keep persisting the full conversation to the cache.
// A non-positive budget disables trimming and returns a full copy.
func trimHistory(messages []proto.Message, budget int64) []proto.Message {
	if budget <= 0 || messageSize(messages) <= budget {
		return cloneMessages(messages)
	}

	systemEnd := leadingSystemMessages(messages)
	turns := conversationTurns(messages, systemEnd)
	if len(turns) == 0 {
		return cloneMessages(messages)
	}

	used := messageSize(messages[:systemEnd])
	kept := make([]turnSpan, 0, len(turns))

	// The newest turn, which holds the current question, is always retained.
	newest := turns[len(turns)-1]
	kept = append(kept, newest)
	used += turnSize(messages, newest)

	// Add older turns from newest to oldest while they fit. Turns are never
	// skipped to make room for a smaller one: trimming removes a prefix of
	// the oldest rounds.
	for i := len(turns) - 2; i >= 0; i-- {
		turn := turns[i]
		size := turnSize(messages, turn)
		if used+size > budget {
			break
		}
		kept = append(kept, turn)
		used += size
	}

	slices.Reverse(kept)

	view := make([]proto.Message, 0, len(messages))
	view = append(view, messages[:systemEnd]...)
	for _, turn := range kept {
		view = append(view, messages[turn.start:turn.end]...)
	}
	return view
}

// leadingSystemMessages returns the number of consecutive system messages at
// the beginning of the conversation.
func leadingSystemMessages(messages []proto.Message) int {
	count := 0
	for count < len(messages) && messages[count].Role == proto.RoleSystem {
		count++
	}
	return count
}

// conversationTurns splits messages[from:] into turns anchored at user
// messages. Any assistant or tool messages following a user message belong
// to that turn until the next user message. Messages before the first user
// message are not part of any turn.
func conversationTurns(messages []proto.Message, from int) []turnSpan {
	var turns []turnSpan
	for i := from; i < len(messages); {
		if messages[i].Role != proto.RoleUser {
			i++
			continue
		}
		start := i
		i++
		for i < len(messages) && messages[i].Role != proto.RoleUser {
			i++
		}
		turns = append(turns, turnSpan{start: start, end: i})
	}
	return turns
}

func turnSize(messages []proto.Message, turn turnSpan) int64 {
	return messageSize(messages[turn.start:turn.end])
}

// messageSize approximates the character size of a conversation, including
// tool call names and arguments.
func messageSize(messages []proto.Message) int64 {
	var size int64
	for _, msg := range messages {
		size += int64(len(msg.Content))
		for _, call := range msg.ToolCalls {
			size += int64(len(call.ID))
			size += int64(len(call.Function.Name))
			size += int64(len(call.Function.Arguments))
		}
	}
	return size
}

func cloneMessages(messages []proto.Message) []proto.Message {
	return slices.Clone(messages)
}

// mergeConversation joins the full canonical conversation with the messages a
// stream produced on top of its request view. Streaming clients accumulate
// their response by appending to the request messages they were given, so
// everything after len(view) is this turn's new messages.
//
// Providers that do not expose accumulated messages (for example Google,
// whose Messages returns nil) keep the full assembled conversation instead
// of replacing it with an empty slice.
func mergeConversation(full, view, streamed []proto.Message) []proto.Message {
	if len(streamed) >= len(view) {
		added := streamed[len(view):]
		if len(added) == 0 {
			return full
		}
		merged := make([]proto.Message, 0, len(full)+len(added))
		merged = append(merged, full...)
		merged = append(merged, added...)
		return merged
	}

	if len(streamed) == 0 {
		return full
	}
	return streamed
}

// requestMessages returns the trimmed request view for the current attempt and
// remembers it so the stream completion can merge only the new turn back into
// the full conversation.
func (m *Mods) requestMessages(mod Model) []proto.Message {
	budget := m.trimBudget
	if budget <= 0 {
		budget = mod.MaxChars
	}
	if m.Config.NoLimit {
		// The user opted out of client-side input limits: send the full
		// conversation and let the API enforce its own window.
		budget = 0
	}
	m.trimBudget = budget
	m.requestView = trimHistory(m.messages, budget)
	return m.requestView
}

// mergeStreamMessages folds the stream's accumulated messages into the full
// canonical conversation that is persisted to the cache.
func (m *Mods) mergeStreamMessages(streamed []proto.Message) []proto.Message {
	return mergeConversation(m.messages, m.requestView, streamed)
}

// tightenTrimBudget records the overflow reported by a context-length error so
// the next retry assembles a tighter request view. Re-reading the cache on
// retry rebuilds the full history, but the carried budget makes trimming
// drop more of the oldest turns instead of undoing the reduction.
func (m *Mods) tightenTrimBudget(errMessage string, mod Model) {
	reduction := int64(contextLengthReduction(errMessage))
	if reduction <= 0 {
		return
	}
	budget := m.trimBudget
	if budget <= 0 {
		budget = mod.MaxChars
	}
	// Keep a floor of one character so the anchors (system messages and the
	// newest question) still go out when the reported overflow is huge.
	m.trimBudget = max(int64(1), budget-reduction)
}
