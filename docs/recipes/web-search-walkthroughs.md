# Web search walkthroughs

Four first-person narratives, told from Praxis's own point of view, of what
happens to a request carrying the managed web-search tool — Anthropic
Messages' `WebSearch` and OpenAI Responses' hosted `web_search`/
`web_search_preview`. As with
[the ConsultAdvisor walkthroughs](consult-advisor-walkthroughs.md), the
branch point in each pair is the same: did the executor model's response
contain a managed search call or not.

The two implementations are shaped differently, and it's worth knowing this
up front:

- **Anthropic Messages** (`anthropic_web_search`,
  [mod.rs](../../apis/src/anthropic/web_search/mod.rs)) is *one* filter that
  both classifies the response and executes the search itself — a direct
  outbound HTTP callout to a search provider (Brave/Tavily/You.com), not a
  second model — inside a single, self-looping IRR step. It genuinely
  supports live client streaming across rounds, unlike `consult_advisor`,
  which always buffers internally and only re-encodes the terminal answer as
  SSE.
- **OpenAI Responses** splits the work across two cooperating filters:
  `openai_agentic_loop` ([mod.rs](../../apis/src/openai/responses/agentic_loop/mod.rs)),
  the single shared classifier that owns the loop/done decision for *every*
  hosted tool type (web search, file search, MCP), and
  `openai_web_search_dispatch`
  ([mod.rs](../../apis/src/openai/responses/web_search_dispatch/mod.rs)), a
  pure executor that only ever runs in the request phase of the *next*
  round, dispatching whatever `openai_agentic_loop` admitted.
- **Visibility differs by protocol.** Anthropic's web-search activity is
  always hidden from the client — the managed `tool_use`/`tool_result` turns
  are suppressed in streaming and structurally absent from the one-message
  buffered response, the same invisibility `consult_advisor` has. Responses'
  `web_search_call` item, together with its results/`action.sources`, *is*
  part of the client-visible `output` — surfaced the same way hosted OpenAI
  web search normally is.

## Anthropic Messages — WebSearch is called

1. `anthropic_messages_request` validates the body; the `inference` step's
   `anthropic_web_search` instance runs `on_request`, stripping
   `Accept-Encoding` so every round — streamed or buffered — can actually be
   parsed
   ([mod.rs:1039-1046](../../apis/src/anthropic/web_search/mod.rs#L1039-L1046)).
2. In `on_request_body`, this is a fresh round. I parse just enough of the
   request to see whether the client declared the managed `WebSearch` tool
   and whether the effective `tool_choice` leaves it eligible to run, and if
   so, preflight the per-user credential now — fail closed with a 401 before
   any backend round runs rather than discover a missing secret after a
   streaming response has already committed HTTP 200
   ([mod.rs:641-666](../../apis/src/anthropic/web_search/mod.rs#L641-L666)).
   I record the client's real streaming intent on the request context so
   every round talks to the backend with it
   ([mod.rs:1069-1075](../../apis/src/anthropic/web_search/mod.rs#L1069-L1075)).
3. `load_balancer` forwards to the backend. The model answers by calling
   `WebSearch` with a `query`.
4. *(Buffered client.)* At `end_of_stream` I have the whole response body.
   `classify_response` finds exactly one `tool_use` block named `WebSearch`
   with a non-empty id and a query that passes the configured size/blank
   checks
   ([mod.rs:1362-1440](../../apis/src/anthropic/web_search/mod.rs#L1362-L1440)),
   and sets `action: loop`
   ([mod.rs:886-916](../../apis/src/anthropic/web_search/mod.rs#L886-L916)).
5. The `inference` step's `on_result` rule matches `action: loop` and sends
   the IRR back into the *same* step — unlike `consult_advisor`, there is no
   separate "advisor" step, because nothing here is a second model
   inference.
6. On re-entry, I recover the pending call and the assistant's full content
   array from the accounted previous response, resolve the per-user
   credential again, and actually call the search provider through the
   shared `SearchClient`
   ([mod.rs:668-694](../../apis/src/anthropic/web_search/mod.rs#L668-L694)).
   A provider failure doesn't reject the exchange — it becomes a truthful
   `is_error` tool result so the loop can continue.
7. I append the assistant's original tool-calling turn, then a `user` turn
   with the `tool_result` carrying the search outcome, to the retained
   conversation
   ([mod.rs:1524-1550](../../apis/src/anthropic/web_search/mod.rs#L1524-L1550)),
   and send this rebuilt request back to the backend.
8. The model now answers for real, with no further `WebSearch` call.
   `classify_response` finds nothing dispatchable, sets `action: done`, and
   the loop ends. I return that final response verbatim. It contains only
   the model's own last turn — the earlier `WebSearch` `tool_use`/
   `tool_result` exchange lived in server-side request bodies the client
   never sent or receives, so it's invisible by construction, not by a
   deliberate filtering step.
9. *(Streaming client, same branch.)* Instead of buffering, each round's SSE
   is relayed incrementally through one cross-round `LogicalStream`: text
   content blocks are forwarded live with a running block-index offset so
   they stay monotonic across rounds, the managed `WebSearch` `tool_use`
   block is suppressed entirely, and only one `message_start` (round 0) and
   one terminal `message_delta`/`message_stop` (the finishing round) are
   ever emitted — so the client experiences one continuous, live assistant
   message with the search invisibly spliced in the middle
   ([streaming.rs:4-21](../../apis/src/anthropic/web_search/streaming.rs#L4-L21)).

## Anthropic Messages — WebSearch is not called

1. Same opening: `on_request` strips `Accept-Encoding`; `on_request_body`
   preflights the credential if the tool is declared and eligible, and
   records the client's streaming intent.
2. `load_balancer` forwards to the backend. The model answers the user
   directly — no `WebSearch` `tool_use` anywhere in its content.
3. `classify_response` (buffered) or the streaming classifier finds no
   managed call, sets `action: done`
   ([mod.rs:1409-1420](../../apis/src/anthropic/web_search/mod.rs#L1409-L1420)
   — the early-return branches of `classify_tool_calls`).
4. `on_result`'s `action: loop` rule doesn't match, so it falls through to
   `default: true, done: true`. The IRR never re-enters — no provider
   callout is ever made.
5. The response (or live SSE lifecycle) returns to the client exactly as
   the backend produced it. Total cost: one round-trip to the backend and
   zero search-provider calls, as if `anthropic_web_search` weren't
   configured on this chain at all.

## OpenAI Responses — WebSearch is called

The `inference` step's filters run, in request order:
`openai_web_search_dispatch` → `openai_agentic_loop` →
`openai_responses_to_chat_completions` (when the backend only speaks Chat
Completions) → `path_rewrite`/`router`/`load_balancer`. Response filters run
in reverse, so on the way back `openai_agentic_loop` always classifies a
round *before* `openai_web_search_dispatch` gets a chance to act on it — by
design, since `openai_agentic_loop` is the sole filter allowed to decide
loop-vs-done
([mod.rs:10-17, 63-73](../../apis/src/openai/responses/agentic_loop/mod.rs#L10-L17)).

1. `openai_responses_request` builds `ResponsesState`; I (`openai_web_search_dispatch`)
   run my own round-0 preflight in `on_request_body`: if the client declared
   an eligible hosted web-search tool, I validate its `user_location`/
   `filters.allowed_domains`/`filters.blocked_domains` and preflight the
   per-user credential before any inference round runs
   ([mod.rs:713-739](../../apis/src/openai/responses/web_search_dispatch/mod.rs#L713-L739)).
   On a fresh round there's nothing yet admitted to dispatch, so I continue.
2. The request reaches the backend (through `openai_responses_to_chat_completions`'s
   translation and `path_rewrite` if needed). The model answers with one or
   more `web_search_call` output items carrying an `action.query`.
3. On the way back, `openai_agentic_loop` parses the response, routes each
   `web_search_call` item into `state.web_search_calls` as *admitted, not
   yet executed*, and — because at least one dispatchable call is present —
   sets `action: loop`
   ([mod.rs:10-31](../../apis/src/openai/responses/agentic_loop/mod.rs#L10-L31)).
4. The `inference` step's `on_result` rule matches
   `openai_agentic_loop.action: loop` and sends the IRR back into the same
   step.
5. On re-entry, request filters run again in order: `openai_web_search_dispatch`
   runs *first*. I read the calls `openai_agentic_loop` admitted
   (`state.selected_web_search_outputs()`), apply the per-round cap
   (`max_calls_per_round`) and the per-continuation query cap, and actually
   call the search provider for each query through the shared
   `SearchClient`
   ([mod.rs:379-451](../../apis/src/openai/responses/web_search_dispatch/mod.rs#L379-L451)).
   I enforce the client's `allowed_domains`/`blocked_domains` on every
   provider result myself before anything reaches the model or the client —
   providers aren't trusted to honor that restriction
   ([mod.rs:425-430](../../apis/src/openai/responses/web_search_dispatch/mod.rs#L425-L430)).
6. I write the completed `web_search_call` item — status, and (if the
   client's `include` list asked for it) `action.sources` — into the
   canonical `state.accumulated_output`, and a matching internal message
   into `state.messages` so the backend model sees its own result on the
   next round
   ([mod.rs:1590-1620](../../apis/src/openai/responses/web_search_dispatch/mod.rs#L1590-L1620)).
   Unlike Anthropic's fold-back, this item is *not* discarded — it will
   reach the client in the final `output`.
7. `openai_agentic_loop` then does its own bookkeeping (clears the
   now-dispatched tracking, resets `tool_choice` to `auto`), and the request
   goes out to the backend again — this time carrying the completed search
   result as context.
8. The model answers for real, with no further `web_search_call`.
   `openai_agentic_loop` finds nothing dispatchable, sets `action: done`,
   and the loop ends. The client's response includes the full accumulated
   `output`: its own text *and* the `web_search_call` item(s) with their
   results — the search is visible, not hidden.
9. *(Streaming client, same branch.)* `openai_stream_events`, placed last in
   the step's response-phase chain so it sees the already-translated
   Responses SSE, withholds each round's terminal events until the IRR's
   transition is known and composes one coherent client-facing Responses
   SSE lifecycle spanning the model round, the dispatched search, and the
   resumed model output
   ([web-search-file-key.yaml:20-28](../../examples/configs/openai/responses/web-search-file-key.yaml#L20-L28)).

## OpenAI Responses — WebSearch is not called

1. Same round-0 preflight in `openai_web_search_dispatch` if the tool is
   declared and eligible; nothing is yet admitted, so it's a no-op beyond
   that check.
2. The request reaches the backend. The model answers the user directly —
   no `web_search_call` item anywhere in its output.
3. `openai_agentic_loop` parses the response, finds no dispatchable call
   (web search, file search, or MCP), and sets `action: done`.
4. `on_result`'s `action: loop` rule doesn't match, so the default
   `done: true` rule ends the loop. `openai_web_search_dispatch` never runs
   its re-entry dispatch logic at all — no provider callout is made.
5. The client receives the response exactly as translated back to Responses
   shape, with no `web_search_call` item in its `output`, exactly as if
   `openai_web_search_dispatch` weren't configured on this chain.
