# ConsultAdvisor walkthroughs

Four first-person narratives, told from Praxis's own point of view, of what
happens to a request carrying the `ConsultAdvisor` managed tool: one pair
for the Anthropic Messages filter
([`consult_advisor.rs`](../../apis/src/anthropic/consult_advisor.rs)), one
pair for the OpenAI Responses filter
([`consult_advisor/mod.rs`](../../apis/src/openai/responses/consult_advisor/mod.rs)).
Within each pair, the branch point is always the same: did the executor
model's response contain a managed tool call or not.

Both filters are one `HttpFilter` type instantiated twice — once with
`role: executor` in the step that runs the main model, once with
`role: advisor` in a step that runs a second, genuinely separate model —
wired together by one `iterative_request_router` (IRR) instance per
listener. The IRR is itself a filter: it owns a small set of named steps,
each its own nested filter pipeline, and transitions between them based on
an `on_result` rule matching the `action` key `consult_advisor` /
`openai_consult_advisor` sets. See
[`examples/configs/anthropic/consult-advisor.yaml`](../../examples/configs/anthropic/consult-advisor.yaml)
and
[`examples/configs/openai/responses/consult-advisor.yaml`](../../examples/configs/openai/responses/consult-advisor.yaml)
for the concrete pipelines these stories walk through.

## Anthropic Messages — ConsultAdvisor is called

1. `anthropic_messages_request` validates the body; `router` binds the
   `executor-backend` cluster. I enter the `iterative_request_router` at
   `initial_step: inference`.
2. The `role: executor` `consult_advisor` instance's `on_request` strips
   `Accept-Encoding` so I'm guaranteed a body I can parse as plain JSON
   ([consult_advisor.rs:615-619](../../apis/src/anthropic/consult_advisor.rs#L615-L619)).
3. This is a fresh round, not a re-entry, so `handle_executor_fresh_request`
   forces the request to non-streaming and the subrequest transport to
   buffered, regardless of what the client itself asked for
   ([consult_advisor.rs:239-255](../../apis/src/anthropic/consult_advisor.rs#L239-L255)).
4. `load_balancer` forwards to the executor backend. The model answers by
   calling the `ConsultAdvisor` tool.
5. In `on_response_body`, `managed_call_from_response` finds the `tool_use`
   block named `ConsultAdvisor`: its id, an optional `question`, and the
   full content array
   ([consult_advisor.rs:210-233](../../apis/src/anthropic/consult_advisor.rs#L210-L233)).
   I check it isn't paired with some other `tool_use` block I couldn't
   answer
   ([consult_advisor.rs:492-497](../../apis/src/anthropic/consult_advisor.rs#L492-L497))
   — it isn't.
6. I build the advisor's payload — the whole retained conversation so far
   plus this tool-calling turn, serialized as JSON context, plus the
   model's own `question` or, if omitted, the hardcoded fallback request
   string
   ([consult_advisor.rs:320-375](../../apis/src/anthropic/consult_advisor.rs#L320-L375)).
   I stash that for the advisor role, and the tool-call id plus assistant
   content in `IterationState.accumulator` for my own eventual re-entry
   ([consult_advisor.rs:324-355](../../apis/src/anthropic/consult_advisor.rs#L324-L355)).
7. I set `action: consult`
   ([consult_advisor.rs:436](../../apis/src/anthropic/consult_advisor.rs#L436)).
   The `inference` step's `on_result` rule matches it and sends the IRR to
   the `advisor` step.
8. A second instance of the same filter, `role: advisor`, builds a one-shot
   request to `target_model` under the default (or overridden) system
   prompt, carrying the stashed question and context. `router`/
   `load_balancer` send it to the advisor backend.
9. The advisor answers. The advisor-role instance stashes the answer for
   the executor role and sets `action: fold_back`; that step's `on_result`
   rule sends the IRR back to `inference`.
10. Back in `inference`, this is a re-entry. I take the stashed advisor
    answer, recover the pending tool-call id and assistant content, and
    rebuild the retained conversation: the assistant's original
    tool-calling turn, then a `user` turn with a `tool_result` carrying the
    advisor's answer
    ([consult_advisor.rs:499-523](../../apis/src/anthropic/consult_advisor.rs#L499-L523)).
    I force buffered/non-streaming again and send this to the executor
    backend.
11. The executor model now sees its tool call answered and produces a real
    answer, with no further `ConsultAdvisor` call. In `on_response_body` I
    find no managed call, set `action: done`, and — if the client asked to
    stream — re-encode the buffered JSON answer as one Anthropic Messages
    SSE lifecycle
    ([consult_advisor.rs:440-444](../../apis/src/anthropic/consult_advisor.rs#L440-L444)).
    `on_result`'s `default: true, done: true` ends the loop, and that's
    what I return to the client. The client never sees the tool call or
    the advisor round at all.

## Anthropic Messages — ConsultAdvisor is not called

1. Same opening: `anthropic_messages_request` → `router` → I enter the IRR
   at `inference`.
2. Same `on_request`/`on_request_body` handling: strip `Accept-Encoding`,
   force non-streaming and buffered transport for this fresh round.
3. `load_balancer` forwards to the executor backend. The model answers the
   user directly — it never emits a `ConsultAdvisor` `tool_use` block.
4. In `on_response_body`, `managed_call_from_response` finds nothing
   ([consult_advisor.rs:423-439](../../apis/src/anthropic/consult_advisor.rs#L423-L439),
   the `else` branch). I immediately set `action: done`.
5. If the client asked to stream, I re-encode the buffered answer into one
   SSE lifecycle exactly as in step 11 above; otherwise the plain JSON body
   passes through unchanged.
6. The `inference` step's `on_result` rules are checked in order: the
   `action: consult` rule doesn't match, so it falls through to
   `default: true, done: true`. The IRR never visits the `advisor` step —
   no second model is ever called.
7. I return straight to the client. Total cost: one round-trip to the
   executor backend, exactly as if the IRR and `consult_advisor` weren't
   configured on this chain at all.

## OpenAI Responses — ConsultAdvisor is called

The Responses pipeline has more filters in front of the IRR:
`openai_responses_request` (twice — header classification, then the real
parse), `state_owner`, `openai_responses_store`, `openai_responses_rehydrate`
(reconstructs `ResponsesState` from a prior turn when the client continued
via `previous_response_id`). Inside the `inference` step, the filter order
is `openai_consult_advisor` (`role: executor`), then
`openai_responses_to_chat_completions`, then `path_rewrite`/`router`/
`load_balancer` — the executor role is listed *first*, so on the way back
it's the outermost layer and sees the response only after
`openai_responses_to_chat_completions` has already translated it from the
backend's native Chat Completions JSON back into Responses shape.

1. If the client set `"stream": true`, `handle_executor_fresh_request`
   rejects the request outright with a 400 before going anywhere —
   streaming isn't supported alongside this managed tool yet
   ([mod.rs:246-256](../../apis/src/openai/responses/consult_advisor/mod.rs#L246-L256)).
   Assume the client didn't.
2. This is a fresh round. I don't need to touch the request body myself —
   the real backend request is built downstream from the canonical
   `ResponsesState`, not from whatever I leave in the body — but I still
   force non-streaming/buffered defensively and retain it
   ([mod.rs:235-264](../../apis/src/openai/responses/consult_advisor/mod.rs#L235-L264)).
3. `openai_responses_to_chat_completions` translates `ResponsesState` into
   an actual Chat Completions request; `path_rewrite` points it at
   `/v1/chat/completions`; `router`/`load_balancer` send it to the
   executor backend.
4. The backend answers in Chat Completions shape. On the way back,
   `openai_responses_to_chat_completions` translates it back into
   Responses JSON before I see it. Because my `response_body_mode` is
   `BodyMode::Stream` here (that step tolerates a streaming sub-request
   transport even though I always force buffered on the request side), I
   accumulate chunks into a per-response buffer across calls until
   `end_of_stream`, then run classification once
   ([mod.rs:439-466](../../apis/src/openai/responses/consult_advisor/mod.rs#L439-L466)).
5. `managed_call_from_response` scans the response's `output` array for a
   `function_call` item named `ConsultAdvisor`: its `call_id`, an optional
   `question` parsed out of its JSON `arguments` string, and the full
   `output` array
   ([mod.rs:207-231](../../apis/src/openai/responses/consult_advisor/mod.rs#L207-L231)).
   I check for any other unanswerable `function_call` in that array
   ([mod.rs:501-506](../../apis/src/openai/responses/consult_advisor/mod.rs#L501-L506))
   — none.
6. I build the advisor's context from `ResponsesState.messages` (the
   canonical conversation, not the raw request body) plus this round's
   output items, and the question or its fallback
   ([mod.rs:336-381](../../apis/src/openai/responses/consult_advisor/mod.rs#L336-L381)),
   stash it for the shared advisor role, stash `{call_id, output_items}`
   for my own re-entry, and set `action: consult`. The step transitions to
   `advisor`.
7. The `role: advisor` instance is the exact same shared code the
   Anthropic filter uses — it doesn't care which protocol the executor
   speaks. It sends its one-shot request to `target_model` and gets the
   advisor's answer back, sets `action: fold_back`, and the IRR returns to
   `inference`.
8. Re-entry. I take the advisor's answer and recover the pending
   `{call_id, output_items}`. Unlike the Anthropic filter, I don't edit
   the request body to fold the answer in — I push the executor's
   `function_call` output items, then a `function_call_output` item
   carrying the advisor's answer, directly onto `ResponsesState.messages`,
   the thing the translation filter actually reads to build the next
   backend request. When the client set `store: true`, I push the same
   two onto `ResponsesState.persisted_messages` as well, so the exchange
   survives into a later, *separate* request via `previous_response_id`
   ([mod.rs:517-544](../../apis/src/openai/responses/consult_advisor/mod.rs#L517-L544)).
   Either way, the client's own visible `output` never contains it.
9. The request flows through `openai_responses_to_chat_completions` again
   — now building the backend request from the updated
   `ResponsesState.messages`, which includes the fold-back — and out to
   the executor backend a second time.
10. The executor model now answers for real, with no further
    `function_call` to `ConsultAdvisor`. Translated back to Responses
    shape and accumulated as before, `managed_call_from_response` finds
    nothing, I set `action: done`, and `on_result`'s default rule ends the
    loop. `openai_responses_store` (outside the IRR, further up the chain)
    persists this turn normally. The client gets its answer; if it set
    `store: true`, a later, separate request continued by
    `previous_response_id` alone will have the advisor's exact answer
    reconstructed into context by `openai_responses_rehydrate` — without
    ever having resent or seen it.

## OpenAI Responses — ConsultAdvisor is not called

1. Same opening through `openai_responses_rehydrate`, same streaming
   rejection if `"stream": true`. Assume the client didn't ask to stream.
2. Same fresh-round handling in the executor role; same translation,
   `path_rewrite`, `router`, `load_balancer` hop to the executor backend.
3. The model answers the user directly, with no `function_call` to
   `ConsultAdvisor` anywhere in its `output`.
4. After `openai_responses_to_chat_completions` translates the response
   back to Responses shape and I finish accumulating it,
   `managed_call_from_response` finds nothing. I set `action: done`.
5. `on_result`'s default rule ends the loop immediately — the `advisor`
   step is never visited, no second model is ever called.
6. The response returns to the client exactly as
   `openai_responses_to_chat_completions` produced it.
   `openai_responses_store` persists it normally if `store: true` was set;
   nothing about an advisor consultation is ever part of that state,
   because none happened.
