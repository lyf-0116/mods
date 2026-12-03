package main

import (
	"context"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/charmbracelet/mods/internal/cache"
	"github.com/charmbracelet/mods/internal/openai"
	"github.com/charmbracelet/mods/internal/proto"
	"github.com/charmbracelet/mods/internal/stream"
	openaiapi "github.com/openai/openai-go"
	"github.com/stretchr/testify/require"
)

func paddedContent(marker string, padding int) string {
	return marker + strings.Repeat("x", padding)
}

// assertToolPairsIntact verifies every assistant tool call has a matching
// tool result and every tool result references an existing call.
func assertToolPairsIntact(t *testing.T, messages []proto.Message) {
	t.Helper()
	calls := map[string]bool{}
	results := map[string]bool{}
	for _, msg := range messages {
		switch msg.Role {
		case proto.RoleAssistant:
			for _, call := range msg.ToolCalls {
				calls[call.ID] = true
			}
		case proto.RoleTool:
			for _, call := range msg.ToolCalls {
				results[call.ID] = true
			}
		}
	}
	require.Equal(t, calls, results, "tool call/result pairs must stay together")
}

func TestTrimHistory(t *testing.T) {
	system := proto.Message{Role: proto.RoleSystem, Content: "system prompt"}
	oldTurn := []proto.Message{
		{Role: proto.RoleUser, Content: paddedContent("OLD1_USER_", 100)},
		{Role: proto.RoleAssistant, Content: paddedContent("OLD1_ANSWER_", 20)},
	}
	middleTurn := []proto.Message{
		{Role: proto.RoleUser, Content: paddedContent("OLD2_USER_", 100)},
		{Role: proto.RoleAssistant, Content: paddedContent("OLD2_ANSWER_", 20)},
	}
	newest := proto.Message{Role: proto.RoleUser, Content: "NEWEST_QUESTION"}

	all := append([]proto.Message{system}, append(append([]proto.Message{}, oldTurn...), middleTurn...)...)
	all = append(all, newest)

	t.Run("non-positive budget keeps a full copy", func(t *testing.T) {
		for _, budget := range []int64{0, -1} {
			got := trimHistory(all, budget)
			require.Equal(t, all, got)
		}
	})

	t.Run("conversation fitting budget keeps everything", func(t *testing.T) {
		got := trimHistory(all, messageSize(all)+1)
		require.Equal(t, all, got)
	})

	t.Run("drops oldest whole turns and keeps newest question", func(t *testing.T) {
		// Budget fits system + newest turn + the middle turn, but not the
		// oldest turn.
		budget := messageSize([]proto.Message{system, newest}) + messageSize(middleTurn)
		got := trimHistory(all, budget)

		var contents []string
		for _, msg := range got {
			contents = append(contents, msg.Content)
		}
		joined := strings.Join(contents, "\n")
		require.Contains(t, joined, "system prompt")
		require.Contains(t, joined, "OLD2_USER_")
		require.Contains(t, joined, "NEWEST_QUESTION")
		require.NotContains(t, joined, "OLD1_USER_")
		require.NotContains(t, joined, "OLD1_ANSWER_")

		require.Equal(t, proto.RoleSystem, got[0].Role)
		require.Equal(t, proto.RoleUser, got[len(got)-1].Role)
		require.Equal(t, "NEWEST_QUESTION", got[len(got)-1].Content)

		// The canonical input is untouched.
		require.Len(t, all, 6)
		require.Contains(t, all[1].Content, "OLD1_USER_")
	})

	t.Run("tiny budget keeps only system and newest question", func(t *testing.T) {
		got := trimHistory(all, 1)
		require.Len(t, got, 2)
		require.Equal(t, proto.RoleSystem, got[0].Role)
		require.Equal(t, newest, got[1])
	})

	t.Run("tool calls and results are dropped or kept as pairs", func(t *testing.T) {
		toolTurn := []proto.Message{
			{Role: proto.RoleUser, Content: paddedContent("OLD_TOOL_USER_", 2000)},
			{
				Role:    proto.RoleAssistant,
				Content: "calling old tool",
				ToolCalls: []proto.ToolCall{{
					ID:       "old-call-id",
					Function: proto.Function{Name: "old_tool", Arguments: []byte(`{"query":"old"}`)},
				}},
			},
			{
				Role:    proto.RoleTool,
				Content: paddedContent("OLD_TOOL_RESULT_", 2000),
				ToolCalls: []proto.ToolCall{{
					ID:       "old-call-id",
					Function: proto.Function{Name: "old_tool", Arguments: []byte(`{"query":"old"}`)},
				}},
			},
		}
		recentTurn := []proto.Message{
			{Role: proto.RoleUser, Content: "RECENT_QUESTION"},
			{Role: proto.RoleAssistant, Content: "recent answer"},
		}
		latest := proto.Message{Role: proto.RoleUser, Content: "LATEST_QUESTION"}
		withTools := append([]proto.Message{system}, toolTurn...)
		withTools = append(withTools, recentTurn...)
		withTools = append(withTools, latest)

		t.Run("old tool pair dropped together", func(t *testing.T) {
			budget := messageSize([]proto.Message{system, latest}) + messageSize(recentTurn)
			got := trimHistory(withTools, budget)

			body := proto.Conversation(got).String()
			require.NotContains(t, body, "old-call-id")
			require.NotContains(t, body, "old_tool")
			require.NotContains(t, body, "OLD_TOOL_USER_")
			require.NotContains(t, body, "OLD_TOOL_RESULT_")
			require.Contains(t, body, "RECENT_QUESTION")
			require.Contains(t, body, "LATEST_QUESTION")
			assertToolPairsIntact(t, got)
		})

		t.Run("large budget keeps the complete tool pair", func(t *testing.T) {
			got := trimHistory(withTools, messageSize(withTools)+1)
			require.Equal(t, withTools, got)
			assertToolPairsIntact(t, got)
		})
	})

	t.Run("returned view is independent of the input", func(t *testing.T) {
		got := trimHistory(all, 1)
		got[0] = proto.Message{Role: proto.RoleUser, Content: "mutated"}
		require.Equal(t, proto.RoleSystem, all[0].Role)
		require.Equal(t, "system prompt", all[0].Content)
	})
}

func TestMergeConversation(t *testing.T) {
	full := []proto.Message{
		{Role: proto.RoleSystem, Content: "sys"},
		{Role: proto.RoleUser, Content: "old question"},
		{Role: proto.RoleAssistant, Content: "old answer"},
		{Role: proto.RoleUser, Content: "current question"},
	}
	view := []proto.Message{
		{Role: proto.RoleSystem, Content: "sys"},
		{Role: proto.RoleUser, Content: "current question"},
	}

	t.Run("appends only the new turn to the full conversation", func(t *testing.T) {
		streamed := append(cloneMessages(view), proto.Message{
			Role:    proto.RoleAssistant,
			Content: "new answer",
		})
		got := mergeConversation(full, view, streamed)
		require.Len(t, got, len(full)+1)
		require.Equal(t, "old question", got[1].Content)
		require.Equal(t, "new answer", got[len(got)-1].Content)
	})

	t.Run("keeps tool loop messages from the new turn", func(t *testing.T) {
		streamed := cloneMessages(view)
		streamed = append(streamed,
			proto.Message{
				Role:      proto.RoleAssistant,
				ToolCalls: []proto.ToolCall{{ID: "c1", Function: proto.Function{Name: "tool", Arguments: []byte("{}")}}},
			},
			proto.Message{
				Role:      proto.RoleTool,
				Content:   "tool result",
				ToolCalls: []proto.ToolCall{{ID: "c1", Function: proto.Function{Name: "tool", Arguments: []byte("{}")}}},
			},
			proto.Message{Role: proto.RoleAssistant, Content: "final answer"},
		)
		got := mergeConversation(full, view, streamed)
		require.Len(t, got, len(full)+3)
		assertToolPairsIntact(t, got)
		require.Equal(t, "final answer", got[len(got)-1].Content)
	})

	t.Run("provider without accumulated messages keeps full conversation", func(t *testing.T) {
		got := mergeConversation(full, view, nil)
		require.Equal(t, full, got)
	})

	t.Run("stream without new messages returns full", func(t *testing.T) {
		got := mergeConversation(full, view, cloneMessages(view))
		require.Equal(t, full, got)
	})

	t.Run("shorter non-empty reconstruction is preserved", func(t *testing.T) {
		streamed := []proto.Message{{Role: proto.RoleAssistant, Content: "partial"}}
		got := mergeConversation(full, view, streamed)
		require.Equal(t, streamed, got)
	})
}

func TestRequestMessagesBudgetState(t *testing.T) {
	t.Run("fresh attempt uses model max chars and remembers it", func(t *testing.T) {
		messages := []proto.Message{{Role: proto.RoleUser, Content: "hello"}}
		m := &Mods{Config: &Config{}, messages: messages}
		mod := Model{MaxChars: 12250}
		view := m.requestMessages(mod)
		require.Equal(t, int64(12250), m.trimBudget)
		require.Equal(t, messages, view)
	})

	t.Run("carried retry budget is not reset by reassembly", func(t *testing.T) {
		m := &Mods{Config: &Config{}, trimBudget: 59990}
		_ = m.requestMessages(Model{MaxChars: 12250})
		require.Equal(t, int64(59990), m.trimBudget)
	})

	t.Run("no limit disables trimming", func(t *testing.T) {
		messages := []proto.Message{{Role: proto.RoleUser, Content: strings.Repeat("z", 1000)}}
		m := &Mods{Config: &Config{NoLimit: true}, messages: messages}
		view := m.requestMessages(Model{MaxChars: 10})
		require.Equal(t, int64(0), m.trimBudget)
		require.Equal(t, messages, view)
	})

	t.Run("context length error tightens carried budget", func(t *testing.T) {
		m := &Mods{Config: &Config{}, trimBudget: 100000}
		// tokenErrMsg(current, max): message reports max=30000, current=40000.
		m.tightenTrimBudget(tokenErrMsg(40000, 30000), Model{MaxChars: 100000})
		require.Equal(t, int64(59990), m.trimBudget)
	})

	t.Run("tightening floors at one", func(t *testing.T) {
		m := &Mods{Config: &Config{}, trimBudget: 100}
		m.tightenTrimBudget(tokenErrMsg(40000, 30000), Model{MaxChars: 100})
		require.Equal(t, int64(1), m.trimBudget)
	})

	t.Run("unparseable error leaves budget untouched", func(t *testing.T) {
		m := &Mods{Config: &Config{}, trimBudget: 5000}
		m.tightenTrimBudget("something else", Model{MaxChars: 999})
		require.Equal(t, int64(5000), m.trimBudget)
	})

	t.Run("missing budget seeds from model max chars", func(t *testing.T) {
		m := &Mods{Config: &Config{}}
		// max=900, current=1000 -> reduction = 10 + 100*4 = 410.
		m.tightenTrimBudget(tokenErrMsg(1000, 900), Model{MaxChars: 5000})
		require.Equal(t, int64(4590), m.trimBudget)
	})
}

func TestContextLengthRetryCarriesBudget(t *testing.T) {
	apiErr := &openaiapi.Error{
		StatusCode: http.StatusBadRequest,
		Code:       "context_length_exceeded",
		Message:    tokenErrMsg(40000, 30000),
	}

	t.Run("retry message keeps cut prompt and tighter budget", func(t *testing.T) {
		m := &Mods{Config: &Config{MaxRetries: 5}, trimBudget: 100000}
		prompt := strings.Repeat("p", 50000)
		msg := m.handleRequestError(apiErr, Model{MaxChars: 100000}, prompt)

		retryInput, ok := msg.(completionInput)
		require.True(t, ok, "expected a retry completionInput, got %T", msg)
		require.Len(t, retryInput.content, 50000-40010)
		require.Equal(t, int64(59990), m.trimBudget)
	})

	t.Run("max retries exhausted returns the error", func(t *testing.T) {
		m := &Mods{Config: &Config{MaxRetries: 0}, trimBudget: 100000}
		msg := m.handleRequestError(apiErr, Model{MaxChars: 100000}, "prompt")
		_, ok := msg.(modsError)
		require.True(t, ok, "expected modsError after retries exhausted, got %T", msg)
		require.Equal(t, int64(59990), m.trimBudget)
	})
}

// TestRequestViewKeepsCacheIntact exercises the assembly and persistence
// path: the request view is trimmed, but m.messages stays full and the cache
// written after the turn contains every historical message.
func TestRequestViewKeepsCacheIntact(t *testing.T) {
	convCache, err := cache.NewConversations(t.TempDir())
	require.NoError(t, err)

	id := newConversationID()
	original := []proto.Message{
		{Role: proto.RoleSystem, Content: "you are a helpful assistant"},
		{Role: proto.RoleUser, Content: paddedContent("OLD_QUESTION_ONE_", 500)},
		{Role: proto.RoleAssistant, Content: paddedContent("OLD_ANSWER_ONE_", 500)},
		{Role: proto.RoleUser, Content: paddedContent("OLD_QUESTION_TWO_", 500)},
		{Role: proto.RoleAssistant, Content: paddedContent("OLD_ANSWER_TWO_", 500)},
	}
	require.NoError(t, convCache.Write(id, &original))

	m := &Mods{
		Config: &Config{cacheReadFromID: id},
		cache:  convCache,
	}
	require.NoError(t, m.setupStreamContext("brand new question", Model{MaxChars: 100000}))

	require.Len(t, m.messages, len(original)+1)
	require.Equal(t, original, m.messages[:len(original)])
	require.Equal(t, "brand new question", m.messages[len(m.messages)-1].Content)

	// A small budget forces the oldest rounds out of the request view.
	view := m.requestMessages(Model{MaxChars: 600})
	viewText := proto.Conversation(view).String()
	require.Contains(t, viewText, "brand new question")
	require.Contains(t, viewText, "you are a helpful assistant")
	require.NotContains(t, viewText, "OLD_QUESTION_ONE_")
	require.NotContains(t, viewText, "OLD_QUESTION_TWO_")

	// Trimming must not mutate the canonical conversation.
	require.Len(t, m.messages, len(original)+1)
	require.Equal(t, original, m.messages[:len(original)])

	// The stream accumulates the new answer on top of the view; the completion
	// merge folds only that new turn back into the full conversation.
	streamed := cloneMessages(view)
	streamed = append(streamed, proto.Message{Role: proto.RoleAssistant, Content: "brand new answer"})
	m.messages = m.mergeStreamMessages(streamed)

	// saveConversation writes &mods.messages through the same cache API.
	require.NoError(t, convCache.Write(id, &m.messages))

	var saved []proto.Message
	require.NoError(t, convCache.Read(id, &saved))
	require.Len(t, saved, len(original)+2)
	require.Equal(t, original, saved[:len(original)], "every cached historical message must survive")
	require.Equal(t, proto.RoleUser, saved[len(original)].Role)
	require.Equal(t, "brand new question", saved[len(original)].Content)
	require.Equal(t, proto.RoleAssistant, saved[len(saved)-1].Role)
	require.Equal(t, "brand new answer", saved[len(saved)-1].Content)
}

// TestTrimmedRequestIsAcceptedByServer sends the trimmed view through the
// real OpenAI client against a mock SSE server and asserts the server accepts
// it and only receives the kept turns.
func TestTrimmedRequestIsAcceptedByServer(t *testing.T) {
	var requestBody []byte
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(r.Body)
		require.NoError(t, err)
		requestBody = body

		w.Header().Set("Content-Type", "text/event-stream")
		w.WriteHeader(http.StatusOK)
		flusher, _ := w.(http.Flusher)
		chunks := []string{
			`{"id":"chatcmpl-1","object":"chat.completion.chunk","created":1700000000,"model":"gpt-4o-mini","choices":[{"index":0,"delta":{"role":"assistant","content":"ok"},"finish_reason":null}]}`,
			`{"id":"chatcmpl-1","object":"chat.completion.chunk","created":1700000000,"model":"gpt-4o-mini","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`,
		}
		for _, chunk := range chunks {
			_, _ = fmt.Fprintf(w, "data: %s\n\n", chunk)
			if flusher != nil {
				flusher.Flush()
			}
		}
		_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
		if flusher != nil {
			flusher.Flush()
		}
	}))
	defer srv.Close()

	messages := []proto.Message{
		{Role: proto.RoleSystem, Content: "system prompt"},
		{Role: proto.RoleUser, Content: paddedContent("OLD_MARKER_USER_", 2000)},
		{
			Role:    proto.RoleAssistant,
			Content: "old tool call",
			ToolCalls: []proto.ToolCall{{
				ID:       "old-call-id",
				Function: proto.Function{Name: "old_tool", Arguments: []byte(`{"query":"old"}`)},
			}},
		},
		{
			Role:    proto.RoleTool,
			Content: paddedContent("OLD_MARKER_TOOL_RESULT_", 2000),
			ToolCalls: []proto.ToolCall{{
				ID:       "old-call-id",
				Function: proto.Function{Name: "old_tool", Arguments: []byte(`{"query":"old"}`)},
			}},
		},
		{Role: proto.RoleUser, Content: "RECENT_MARKER question"},
		{Role: proto.RoleAssistant, Content: "recent answer"},
		{Role: proto.RoleUser, Content: "LATEST_MARKER latest question"},
	}

	view := trimHistory(messages, 1500)
	assertToolPairsIntact(t, view)

	client := openai.New(openai.Config{AuthToken: "test-key", BaseURL: srv.URL})
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()

	s := client.Request(ctx, proto.Request{Messages: view, Model: "gpt-4o-mini"})
	var answer strings.Builder
	for s.Next() {
		chunk, err := s.Current()
		if err != nil && err != stream.ErrNoContent {
			t.Fatalf("unexpected stream error: %v", err)
		}
		answer.WriteString(chunk.Content)
	}
	require.NoError(t, s.Err())
	require.Empty(t, s.CallTools())
	require.Equal(t, "ok", answer.String())

	require.NotEmpty(t, requestBody)
	body := string(requestBody)
	require.Contains(t, body, "LATEST_MARKER")
	require.Contains(t, body, "RECENT_MARKER")
	require.Contains(t, body, "system prompt")
	require.NotContains(t, body, "OLD_MARKER_USER_")
	require.NotContains(t, body, "OLD_MARKER_TOOL_RESULT_")
	require.NotContains(t, body, "old-call-id")
}
