// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! A two-step server-owned tool for the OpenAI Responses API, mirroring
//! [`super::super::super::anthropic::ConsultAdvisorFilter`] (`consult_advisor`)
//! for Anthropic Messages: when the executor model calls a managed tool,
//! Praxis consults a second ("advisor") model as a genuine second
//! inference backend, folding its answer back into the executor's
//! conversation as a `function_call_output`.
//!
//! `role: advisor` is not reimplemented here: it is fully protocol-
//! agnostic (see [`crate::consult_advisor`]) and this filter delegates to
//! it verbatim, exactly as the Anthropic filter does. Only `role: executor`
//! is Responses-specific: detecting the managed `function_call` in the
//! executor's own response, and folding the advisor's answer back as a
//! `function_call_output`, both read/write Responses JSON directly.
//!
//! # The fold-back writes `ResponsesState`, not the request body
//!
//! Unlike the Anthropic filter, which rebuilds the retained request body
//! by hand, this filter's fold-back ([`persist_consult_exchange`]) pushes
//! the `function_call`/`function_call_output` exchange onto
//! `ResponsesState.messages` directly. That is not a style choice: the
//! `openai_responses_to_chat_completions` translation filter builds the
//! *actual* next backend request from `ResponsesState` (via
//! `translate_canonical_state`), not from whatever this filter leaves in
//! the body — a body-only fold-back is silently invisible to the real
//! call, and the executor model would just ask the same question forever.
//! `advisor_context` reads the same canonical `state.messages` for the
//! same reason, rather than tracking its own parallel copy.
//!
//! # Why this filter exists: durable, cross-turn advice
//!
//! Anthropic's `consult_advisor` hides the whole round trip from the
//! client, which is a deliberate trade: Anthropic Messages is stateless
//! (the client owns conversation history across separate requests), so
//! nothing about the advisor's call or answer ever reaches the client to
//! be carried forward, and the advice only influences the executor within
//! the one request it was given in (see that filter's module doc for the
//! full explanation).
//!
//! The OpenAI Responses API does not have that limitation: when the
//! client sets `store: true`, Praxis itself (via `openai_responses_store`
//! and `openai_responses_rehydrate`) owns conversation continuity across
//! separate requests through `previous_response_id`, independent of
//! whatever the client resends. [`persist_consult_exchange`] takes
//! advantage of that: alongside `state.messages` above, it also appends
//! the same exchange to `ResponsesState.persisted_messages`, the durable,
//! store-facing history — separate from the client-visible `output` the
//! advice is still kept out of — so the advisor's answer is reconstructed
//! into every later turn automatically, without the client ever seeing
//! the consultation happened. Verified live end to end: a second,
//! separate request continued only by `previous_response_id` (the client
//! resending nothing from the first) still had the executor model quote
//! the advisor's exact wording.
//!
//! # Scope: non-streaming only
//!
//! This filter forces every internal round to buffered, non-streaming
//! transport the same way the Anthropic filter does, but does not (yet)
//! re-encode a buffered terminal answer as a Responses SSE lifecycle the
//! way the Anthropic filter does for Anthropic Messages SSE. A client
//! request with `"stream": true` is rejected outright with a clear error
//! rather than silently answered with a mismatched plain-JSON body.
//! Streaming support is a known gap, not an oversight: adding it needs a
//! Responses-shaped SSE encoder, which is real additional scope deferred
//! for a follow-up rather than guessed at here.
//!
//! # Limitation: the advisor's own inference cost is invisible by default
//!
//! Same gap as the Anthropic filter's (see its module doc): the advisor's
//! consultation is a full extra inference call, but a `token_count`/
//! `token_usage_metrics` pair placed outside the `iterative_request_router`
//! never sees it — from there the whole router is one filter producing one
//! response. Operator-side visibility needs that pair placed inside each
//! step's own filter list instead, same as
//! `examples/configs/anthropic/consult-advisor-cost-tracking.yaml`
//! demonstrates for the Anthropic filter; the placement reasoning is
//! identical, model-name labeling aside.

use async_trait::async_trait;
use bytes::Bytes;
use http::header::{CONTENT_TYPE, HeaderValue};
use praxis_filter::{
    BodyAccess, BodyMode, FilterAction, FilterError, HttpFilter, HttpFilterContext, IterationState, NextIterationBody,
    parse_filter_config,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{
    consult_advisor::{
        self, AdvisorRequest, DEFAULT_ADVISOR_MAX_TOKENS, DEFAULT_SYSTEM_PROMPT, DEFAULT_TOOL_NAME, Role,
    },
    openai::responses::{error::responses_error_rejection, state::ResponsesState},
};

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(clippy::unwrap_used, clippy::expect_used, reason = "tests")]
mod tests;

/// Registry name and filter-results namespace.
const FILTER_NAME: &str = "openai_consult_advisor";
/// Accumulator entry holding the latest serialized executor request.
const REQUEST_ACCUMULATOR_KEY: &str = "openai_consult_advisor.request";
/// Accumulator entry holding the pending tool call across the advisor hop.
const PENDING_ACCUMULATOR_KEY: &str = "openai_consult_advisor.pending";

/// Default maximum body size (1 MiB).
fn default_max_body_bytes() -> usize {
    1_048_576
}

/// Default `max_tokens` for the advisor's one-shot request.
fn default_advisor_max_tokens() -> u32 {
    DEFAULT_ADVISOR_MAX_TOKENS
}

/// YAML configuration for [`OpenAiConsultAdvisorFilter`].
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct OpenAiConsultAdvisorConfig {
    /// Which half of the flow this instance plays.
    role: Role,
    /// Tool name advertised to and matched against the client. Defaults to
    /// [`DEFAULT_TOOL_NAME`]. Only meaningful for `role: executor`, which
    /// detects the managed call in the executor's own response; `role:
    /// advisor` never inspects that response itself, so `from_config`
    /// rejects this field on a `role: advisor` instance rather than
    /// silently ignoring a possibly-stale value.
    tool_name: Option<String>,
    /// Model name sent in the advisor's own request body. Required for
    /// `role: advisor`.
    target_model: Option<String>,
    /// Override for the advisor's system prompt. Defaults to
    /// [`DEFAULT_SYSTEM_PROMPT`] when unset. Only meaningful for
    /// `role: advisor`.
    system_prompt: Option<String>,
    /// `max_tokens` for the advisor's one-shot request. Only meaningful
    /// for `role: advisor`.
    #[serde(default = "default_advisor_max_tokens")]
    advisor_max_tokens: u32,
    /// Maximum request/response body size in bytes for `StreamBuffer` mode.
    #[serde(default = "default_max_body_bytes")]
    max_body_bytes: usize,
}

/// The tool call pending while the advisor step runs, carried across the
/// step transition in `IterationState.accumulator`. Responses-specific:
/// unlike the `{question, context}` handed to the (shared) advisor role,
/// this is what the executor role needs to fold the eventual answer back
/// into its own, Responses-shaped conversation, and to persist it.
#[derive(Clone, Serialize, Deserialize)]
struct PendingConsult {
    /// Responses function-call identifier the eventual
    /// `function_call_output` answers.
    call_id: String,
    /// The executor's current-round `output` items, preserved so any
    /// preceding reasoning or text items survive in conversation history.
    output_items: Vec<Value>,
}

/// Executes a server-owned managed tool call by consulting a second
/// inference backend, folding its answer back as a `function_call_output`.
pub struct OpenAiConsultAdvisorFilter {
    /// Which half of the flow this instance plays.
    role: Role,
    /// Tool name advertised to and matched against the client.
    tool_name: String,
    /// Model name sent in the advisor's own request body.
    target_model: Option<String>,
    /// Override for the advisor's system prompt. Defaults to
    /// [`DEFAULT_SYSTEM_PROMPT`] when unset.
    system_prompt: Option<String>,
    /// `max_tokens` for the advisor's one-shot request.
    advisor_max_tokens: u32,
    /// Maximum request/response body size in bytes for `StreamBuffer` mode.
    max_body_bytes: usize,
}

impl OpenAiConsultAdvisorFilter {
    /// Build the filter from its YAML configuration.
    ///
    /// # Errors
    ///
    /// Returns an error when `config` does not match
    /// [`OpenAiConsultAdvisorConfig`], when `role: advisor` is missing
    /// `target_model`, or when `role: advisor` sets `tool_name`.
    pub fn from_config(config: &serde_yaml::Value) -> Result<Box<dyn HttpFilter>, FilterError> {
        let cfg: OpenAiConsultAdvisorConfig = parse_filter_config(FILTER_NAME, config)?;
        if cfg.role == Role::Advisor && cfg.target_model.is_none() {
            return Err(FilterError::from(format!(
                "{FILTER_NAME}: 'target_model' is required for role: advisor"
            )));
        }
        if cfg.role == Role::Advisor && cfg.tool_name.is_some() {
            return Err(FilterError::from(format!(
                "{FILTER_NAME}: 'tool_name' is not used by role: advisor"
            )));
        }
        Ok(Box::new(Self {
            role: cfg.role,
            tool_name: cfg.tool_name.unwrap_or_else(|| DEFAULT_TOOL_NAME.to_owned()),
            target_model: cfg.target_model,
            system_prompt: cfg.system_prompt,
            advisor_max_tokens: cfg.advisor_max_tokens,
            max_body_bytes: cfg.max_body_bytes,
        }))
    }

    /// The system prompt actually sent to the advisor: this instance's own
    /// `system_prompt` override when configured, otherwise
    /// [`DEFAULT_SYSTEM_PROMPT`].
    fn resolved_system_prompt(&self) -> &str {
        self.system_prompt.as_deref().unwrap_or(DEFAULT_SYSTEM_PROMPT)
    }

    /// Find a managed `function_call` item anywhere in the response's
    /// `output` array and return its `call_id`, the question from its
    /// `arguments.question` when the model supplied one (the argument is
    /// optional: the whole conversation is forwarded to the advisor
    /// regardless), and the complete `output` array (so any preceding
    /// reasoning or text items are preserved verbatim in the next round's
    /// conversation history).
    fn managed_call_from_response(&self, bytes: &[u8]) -> Option<(String, Option<String>, Vec<Value>)> {
        let response: Value = serde_json::from_slice(bytes).ok()?;
        let output = response.get("output")?.as_array()?;
        let call = output.iter().find(|item| {
            item.get("type").and_then(Value::as_str) == Some("function_call")
                && item.get("name").and_then(Value::as_str) == Some(self.tool_name.as_str())
        })?;
        let call_id = call.get("call_id").and_then(Value::as_str)?;
        if call_id.is_empty() {
            return None;
        }
        let question = call
            .get("arguments")
            .and_then(Value::as_str)
            .and_then(|arguments| serde_json::from_str::<Value>(arguments).ok())
            .and_then(|arguments| arguments.get("question").and_then(Value::as_str).map(str::to_owned));
        Some((call_id.to_owned(), question, output.clone()))
    }

    // -- executor role --------------------------------------------------

    /// Round 0 (or any non-reentry round) of the executor step: reject a
    /// streaming request outright (see the module doc's scope note),
    /// otherwise force non-streaming, buffered transport.
    ///
    /// Does not otherwise touch `input`: the translation filter that
    /// actually builds the backend request reads the canonical
    /// `ResponsesState` (populated by `openai_responses_request`), never
    /// this body, so there is nothing here to normalize for its sake.
    /// The body is still retained/forced non-streaming defensively (kept
    /// valid and non-empty for whatever else in the pipeline inspects it),
    /// mirroring the Anthropic filter's `handle_executor_fresh_request`.
    fn handle_executor_fresh_request(
        ctx: &mut HttpFilterContext<'_>,
        body: &mut Option<Bytes>,
    ) -> Result<FilterAction, FilterError> {
        if consult_advisor::original_wanted_streaming(ctx) {
            return Ok(FilterAction::Reject(responses_error_rejection(
                400,
                "invalid_request_error",
                &format!("{FILTER_NAME}: streaming responses are not yet supported alongside this managed tool"),
            )));
        }
        let Some(bytes) = body.as_deref() else {
            return Ok(FilterAction::Continue);
        };
        let Ok(request) = serde_json::from_slice::<Value>(bytes) else {
            return Ok(FilterAction::Continue);
        };
        Self::commit_executor_request(ctx, body, request)
    }

    /// Executor re-entry: fold the advisor's answer into
    /// `ResponsesState.messages` (and, when persisted, `persisted_messages`)
    /// and continue the executor model.
    ///
    /// Unlike the Anthropic filter, this does not need to edit the
    /// retained request body to fold the answer in: the translation
    /// filter that builds the next backend request reads
    /// `ResponsesState` directly
    /// ([`persist_consult_exchange`] covers both fields), not this body.
    /// The body is still retained/forced non-streaming defensively, same
    /// as [`Self::handle_executor_fresh_request`].
    fn handle_executor_reentry(
        ctx: &mut HttpFilterContext<'_>,
        body: &mut Option<Bytes>,
    ) -> Result<FilterAction, FilterError> {
        let advisor_answer = consult_advisor::take_advisor_answer(FILTER_NAME, ctx)?;
        let Some(iteration_state) = ctx.extensions.get::<IterationState>() else {
            return Err(FilterError::from(format!(
                "{FILTER_NAME}: IRR iteration state unavailable during re-entry"
            )));
        };
        let pending = Self::recover_pending(iteration_state)?;

        let request_bytes = iteration_state
            .accumulator
            .get(REQUEST_ACCUMULATOR_KEY)
            .unwrap_or(&iteration_state.original_request.body);
        let request: Value = serde_json::from_slice(request_bytes)
            .map_err(|error| FilterError::from(format!("{FILTER_NAME}: retained request parsing failed: {error}")))?;
        persist_consult_exchange(ctx, &pending, &advisor_answer);
        Self::commit_executor_request(ctx, body, request)
    }

    /// Recover the pending tool call stashed across the advisor step
    /// transition.
    fn recover_pending(iteration_state: &IterationState) -> Result<PendingConsult, FilterError> {
        let Some(pending_bytes) = iteration_state.accumulator.get(PENDING_ACCUMULATOR_KEY) else {
            return Err(FilterError::from(format!(
                "{FILTER_NAME}: no pending consult-advisor call during executor re-entry"
            )));
        };
        serde_json::from_slice(pending_bytes)
            .map_err(|error| FilterError::from(format!("{FILTER_NAME}: pending consult state corrupt: {error}")))
    }

    /// Force non-streaming transport, serialize the rebuilt executor
    /// request, and retain it for the IRR's next round.
    fn commit_executor_request(
        ctx: &mut HttpFilterContext<'_>,
        body: &mut Option<Bytes>,
        request: Value,
    ) -> Result<FilterAction, FilterError> {
        let rebuilt = consult_advisor::force_non_streaming_and_serialize(FILTER_NAME, request)?;
        consult_advisor::force_buffered_transport(ctx);
        let iteration_state = ctx.extensions.get_mut::<IterationState>().ok_or_else(|| {
            FilterError::from(format!(
                "{FILTER_NAME}: IRR iteration state unavailable while retaining request"
            ))
        })?;
        iteration_state.accumulator.remove(PENDING_ACCUMULATOR_KEY);
        iteration_state
            .accumulator
            .insert(REQUEST_ACCUMULATOR_KEY.to_owned(), rebuilt.clone());
        ctx.extensions.insert(NextIterationBody(rebuilt.clone()));
        ctx.request_headers_to_set
            .push((CONTENT_TYPE, HeaderValue::from_static("application/json")));
        *body = Some(rebuilt);
        Ok(FilterAction::Continue)
    }

    /// Build the advisor's `{question, context}` payload and this
    /// executor's own fold-back payload, and stash both: the former for
    /// the (shared) advisor role to read on its own round, the latter for
    /// this executor's eventual re-entry.
    fn stash_pending_consult(
        ctx: &mut HttpFilterContext<'_>,
        call_id: String,
        question: Option<String>,
        output_items: Vec<Value>,
    ) -> Result<(), FilterError> {
        let context = Self::advisor_context(ctx, &output_items)?;
        let question = question.unwrap_or_else(|| consult_advisor::DEFAULT_ADVISORY_REQUEST.to_owned());
        consult_advisor::stash_advisor_request(FILTER_NAME, ctx, &AdvisorRequest { question, context })?;

        let pending = PendingConsult { call_id, output_items };
        let pending_bytes = serde_json::to_vec(&pending).map_err(|error| {
            FilterError::from(format!("{FILTER_NAME}: pending consult serialization failed: {error}"))
        })?;
        let iteration_state = ctx.extensions.get_mut::<IterationState>().ok_or_else(|| {
            FilterError::from(format!(
                "{FILTER_NAME}: IRR iteration state unavailable while stashing the pending consult"
            ))
        })?;
        iteration_state
            .accumulator
            .insert(PENDING_ACCUMULATOR_KEY.to_owned(), Bytes::from(pending_bytes));
        Ok(())
    }

    /// Serialize the executor's canonical conversation so far
    /// (`ResponsesState.messages` — the same source the translation filter
    /// builds the real backend request from, see
    /// [`Self::handle_executor_reentry`]), plus its latest (tool-calling)
    /// round's output items, as JSON text: background evidence for the
    /// advisor, so it sees more than just the tool call's `question`.
    fn advisor_context(ctx: &HttpFilterContext<'_>, output_items: &[Value]) -> Result<String, FilterError> {
        let Some(state) = ctx.extensions.get::<ResponsesState>() else {
            return Err(FilterError::from(format!(
                "{FILTER_NAME}: ResponsesState unavailable while building advisor context"
            )));
        };
        let mut messages: Vec<Value> = state.messages.iter().cloned().collect();
        messages.extend(output_items.iter().cloned());
        serde_json::to_string(&messages)
            .map_err(|error| FilterError::from(format!("{FILTER_NAME}: advisor context serialization failed: {error}")))
    }

    // -- response classification ------------------------------------------

    /// Handle a non-2xx backend response for this round.
    ///
    /// The executor's own backend failure is passed through to the client
    /// unchanged, as a reverse proxy normally would. The advisor backend is
    /// an internal implementation detail of this filter, never the backend
    /// the client asked for, so its failure is rejected with a clean error
    /// instead of leaking an unrelated service's raw response to the
    /// client as if it were the executor's own answer.
    fn handle_backend_failure(&self, ctx: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
        match self.role {
            Role::Executor => {
                consult_advisor::set_action(ctx, FILTER_NAME, consult_advisor::ACTION_DONE)?;
                Ok(FilterAction::Continue)
            },
            Role::Advisor => Ok(FilterAction::Reject(responses_error_rejection(
                502,
                "api_error",
                &format!("{FILTER_NAME}: the advisor backend returned an error"),
            ))),
        }
    }

    /// Handle a successful executor response: consult the advisor if a
    /// managed call is pending (rejecting an unanswerable parallel call),
    /// otherwise the answer is terminal.
    fn handle_executor_response(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        body: &Option<Bytes>,
    ) -> Result<FilterAction, FilterError> {
        let Some(bytes) = body.as_deref() else {
            consult_advisor::set_action(ctx, FILTER_NAME, consult_advisor::ACTION_DONE)?;
            return Ok(FilterAction::Continue);
        };
        if let Some((call_id, question, output)) = self.managed_call_from_response(bytes) {
            if has_unanswerable_function_call(&output, &call_id) {
                return Ok(FilterAction::Reject(responses_error_rejection(
                    502,
                    "api_error",
                    &format!(
                        "{FILTER_NAME}: the model called {} together with another function_call in the same \
                         turn, which this filter cannot answer",
                        self.tool_name
                    ),
                )));
            }
            Self::stash_pending_consult(ctx, call_id, question, output)?;
            consult_advisor::set_action(ctx, FILTER_NAME, consult_advisor::ACTION_CONSULT)?;
            return Ok(FilterAction::Continue);
        }
        consult_advisor::set_action(ctx, FILTER_NAME, consult_advisor::ACTION_DONE)?;
        Ok(FilterAction::Continue)
    }

    /// Accumulate response-body chunks for the executor role (required
    /// because it must declare `BodyMode::Stream`, which gives no
    /// single-call delivery guarantee), then run the usual
    /// success/failure classification once `end_of_stream` is reached.
    fn on_executor_response_body(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        body: &mut Option<Bytes>,
        end_of_stream: bool,
    ) -> Result<FilterAction, FilterError> {
        if let Some(chunk) = body.take()
            && let Some(rejection) = self.accumulate_response_chunk(ctx, &chunk)
        {
            return Ok(rejection);
        }
        if !end_of_stream {
            return Ok(FilterAction::Continue);
        }
        let accumulated = ctx
            .extensions
            .remove::<ResponseAccumulator>()
            .map(|accumulator| accumulator.0);
        *body = accumulated.filter(|bytes| !bytes.is_empty()).map(Bytes::from);
        if !consult_advisor::is_success_response(ctx) {
            return self.handle_backend_failure(ctx);
        }
        self.handle_executor_response(ctx, body)
    }

    /// Append `chunk` to the per-response accumulator, returning a
    /// rejection action if the running total exceeds `max_body_bytes`.
    fn accumulate_response_chunk(&self, ctx: &mut HttpFilterContext<'_>, chunk: &Bytes) -> Option<FilterAction> {
        match ctx.extensions.get_mut::<ResponseAccumulator>() {
            Some(accumulator) => accumulator.0.extend_from_slice(chunk),
            None => {
                ctx.extensions.insert(ResponseAccumulator(chunk.to_vec()));
            },
        }
        let accumulated_len = ctx
            .extensions
            .get::<ResponseAccumulator>()
            .map_or(0, |accumulator| accumulator.0.len());
        if accumulated_len > self.max_body_bytes {
            ctx.extensions.remove::<ResponseAccumulator>();
            return Some(FilterAction::Reject(responses_error_rejection(
                413,
                "invalid_request_error",
                &format!("{FILTER_NAME}: executor response body exceeds max_body_bytes"),
            )));
        }
        None
    }
}

/// Whether `output` contains a `function_call` item other than
/// `managed_call_id`.
///
/// The Responses API requires a `function_call_output` for every pending
/// `function_call` before the next round; this filter only ever answers
/// the one managed call, so any other `function_call` item (a second
/// managed call in parallel, or an unrelated client-handled tool) would
/// leave a call unanswered and make the retained conversation invalid.
fn has_unanswerable_function_call(output: &[Value], managed_call_id: &str) -> bool {
    output.iter().any(|item| {
        item.get("type").and_then(Value::as_str) == Some("function_call")
            && item.get("call_id").and_then(Value::as_str) != Some(managed_call_id)
    })
}

/// Append the fold-back exchange — the executor's `function_call` item(s)
/// plus the `function_call_output` answering them — to the durable,
/// store-facing history, so it survives into later, separate turns via
/// `previous_response_id` even though (like the whole consultation) it
/// never reaches the client's own visible `output`. A no-op when the
/// current exchange isn't captured for persistence (the client didn't
/// request `store`), or when `ResponsesState` isn't present at all (this
/// filter is configured without `openai_responses_request` upstream,
/// which should never happen in a valid pipeline).
fn persist_consult_exchange(ctx: &mut HttpFilterContext<'_>, pending: &PendingConsult, advisor_answer: &str) {
    let Some(state) = ctx.extensions.get_mut::<ResponsesState>() else {
        return;
    };
    let function_call_output = json!({
        "type": "function_call_output",
        "call_id": pending.call_id,
        "output": advisor_answer,
    });
    // `state.messages` is the canonical conversation the translation
    // filter actually builds the next backend request from — it reads
    // `ResponsesState` directly (`translate_canonical_state`), not the
    // raw request body this filter otherwise passes along. Updating only
    // the body (as `append_consult_items` does, for whatever reads it
    // back through `advisor_context`) would leave the executor model
    // asking the same question forever, since its next request would
    // never actually carry the fold-back items. This push is therefore
    // required for correctness, not just for persistence.
    for item in &pending.output_items {
        state.messages.push(item.clone());
    }
    state.messages.push(function_call_output.clone());
    // Pushed by hand rather than through `append_local_tool_results`
    // (which would dedupe this clone via Arc-sharing): that helper also
    // marks the range for the local-tool guardrail scan, which should
    // not run against the advisor's own answer.
    // Durable, store-facing history (optional: only when the client
    // requested `store`) — separate from `state.messages` above, which
    // this request needs regardless of persistence.
    if let Some(history) = state.persisted_messages_mut() {
        for item in &pending.output_items {
            history.push(item.clone());
        }
        history.push(function_call_output);
    }
}

#[async_trait]
impl HttpFilter for OpenAiConsultAdvisorFilter {
    fn name(&self) -> &'static str {
        FILTER_NAME
    }

    fn request_body_access(&self) -> BodyAccess {
        BodyAccess::ReadWrite(praxis_filter::BodyRequirement::Optional)
    }

    fn request_body_mode(&self) -> BodyMode {
        BodyMode::StreamBuffer {
            max_bytes: Some(self.max_body_bytes),
        }
    }

    fn response_body_access(&self) -> BodyAccess {
        BodyAccess::ReadWrite(praxis_filter::BodyRequirement::Optional)
    }

    fn response_body_mode(&self) -> BodyMode {
        match self.role {
            // The inference step also contains
            // `openai_responses_to_chat_completions`, which may select a
            // streaming sub-request transport, so every filter in that
            // step must tolerate one — `StreamBuffer` is rejected at
            // config-validation time there. This filter still always
            // forces the round to buffered, non-streaming transport
            // itself (see `handle_executor_fresh_request`/
            // `commit_executor_request`), so in practice it only ever
            // receives one logical response, just possibly split across
            // more than one chunk; `on_executor_response_body`
            // accumulates those chunks itself.
            Role::Executor => BodyMode::Stream,
            // The advisor step has no filter that may select streaming,
            // so `StreamBuffer` (guaranteed single-call delivery) is
            // both allowed and simpler.
            Role::Advisor => BodyMode::StreamBuffer {
                max_bytes: Some(self.max_body_bytes),
            },
        }
    }

    async fn on_request(&self, _ctx: &mut HttpFilterContext<'_>) -> Result<FilterAction, FilterError> {
        Ok(FilterAction::Continue)
    }

    async fn on_request_body(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        body: &mut Option<Bytes>,
        end_of_stream: bool,
    ) -> Result<FilterAction, FilterError> {
        if !end_of_stream {
            return Ok(FilterAction::Continue);
        }
        match self.role {
            Role::Executor => {
                if consult_advisor::is_reentry(ctx) {
                    Self::handle_executor_reentry(ctx, body)
                } else {
                    Self::handle_executor_fresh_request(ctx, body)
                }
            },
            Role::Advisor => consult_advisor::handle_advisor_request_body(
                FILTER_NAME,
                ctx,
                body,
                &consult_advisor::AdvisorConfig {
                    target_model: self.target_model.as_deref(),
                    system_prompt: self.resolved_system_prompt(),
                    advisor_max_tokens: self.advisor_max_tokens,
                },
            ),
        }
    }

    fn on_response_body(
        &self,
        ctx: &mut HttpFilterContext<'_>,
        body: &mut Option<Bytes>,
        end_of_stream: bool,
    ) -> Result<FilterAction, FilterError> {
        match self.role {
            // `Stream` mode (see `response_body_mode`) gives no guarantee
            // the whole body arrives in one call, unlike `StreamBuffer`,
            // so accumulate chunks across calls ourselves.
            Role::Executor => self.on_executor_response_body(ctx, body, end_of_stream),
            Role::Advisor => {
                if !end_of_stream {
                    return Ok(FilterAction::Continue);
                }
                if !consult_advisor::is_success_response(ctx) {
                    return self.handle_backend_failure(ctx);
                }
                consult_advisor::handle_advisor_response_body(FILTER_NAME, ctx, body)
            },
        }
    }
}

/// Response-body chunks accumulated so far for one executor round.
/// Request-scoped core extension state, not [`IterationState::accumulator`]
/// (which is IRR-round-scoped, not single-chunk-call-scoped).
#[derive(Default)]
struct ResponseAccumulator(Vec<u8>);
