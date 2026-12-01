// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Protocol-agnostic core of the `ConsultAdvisor` managed tool: building the
//! advisor's one-shot request and reading back its plain-text answer.
//!
//! The advisor is always consulted through one canonical, Anthropic
//! Messages-shaped one-shot request, regardless of which protocol the
//! executor's own client speaks: Praxis's existing translation filters
//! adapt it to whatever backend actually serves the advisor model. There is
//! therefore nothing executor-protocol-specific about talking to the
//! advisor — only *detecting* the managed tool call in the executor's own
//! response, and *folding* the advisor's answer back into the executor's
//! conversation, depend on which protocol the executor speaks. Those two
//! things live in each protocol's own filter
//! ([`crate::anthropic::ConsultAdvisorFilter`] today; an OpenAI Responses
//! counterpart, `openai_consult_advisor`, is the other consumer of this
//! module), which both delegate their `role: advisor` behavior entirely to
//! the functions here rather than duplicating it.
//!
//! The two roles hand data to each other through
//! [`praxis_filter::IterationState::accumulator`], under the keys defined
//! here: the executor role serializes an [`AdvisorRequest`] into
//! [`REQUEST_ACCUMULATOR_KEY`] once it detects the managed call, and the
//! advisor role (via [`handle_advisor_request_body`]) reads it back,
//! building the request with [`build_advisor_request`]; once the advisor
//! backend answers, [`handle_advisor_response_body`] stashes the plain
//! answer text under [`ANSWER_ACCUMULATOR_KEY`] for the executor role to
//! fold back into its own conversation shape on re-entry.

use bytes::Bytes;
use http::header::{CONTENT_TYPE, HeaderValue};
use praxis_filter::{
    FilterAction, FilterError, HttpFilterContext, IterationState, NextIterationBody, SubRequestResponseMode,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[cfg(test)]
#[expect(clippy::allow_attributes, reason = "blanket test suppressions")]
#[allow(clippy::unwrap_used, clippy::expect_used, reason = "tests")]
mod tests;

/// IRR action that transitions the executor step to the advisor step.
pub(crate) const ACTION_CONSULT: &str = "consult";
/// IRR action that transitions the advisor step back to the executor step.
pub(crate) const ACTION_FOLD_BACK: &str = "fold_back";
/// IRR action that returns the current response to the client.
pub(crate) const ACTION_DONE: &str = "done";
/// Default tool name advertised to and matched against the client.
pub(crate) const DEFAULT_TOOL_NAME: &str = "ConsultAdvisor";
/// Default `max_tokens` for the advisor's one-shot request.
pub(crate) const DEFAULT_ADVISOR_MAX_TOKENS: u32 = 1024;
/// Default advisor system prompt, used unless an instance's `system_prompt`
/// overrides it. Frames the advisor as a strategic advisor for a coding
/// agent, given the agent's full session as evidence for a one-shot,
/// non-interactive consultation.
pub(crate) const DEFAULT_SYSTEM_PROMPT: &str = include_str!("consult_advisor_system_prompt.txt");
/// Fallback advisory request used when the model calls the managed tool
/// without a `question` input. The forwarded conversation is the same
/// either way, so a generic request still gives the advisor a clear task.
pub(crate) const DEFAULT_ADVISORY_REQUEST: &str =
    "Review the executor's current progress and provide concise, actionable guidance.";
/// Accumulator entry holding the [`AdvisorRequest`] the executor role
/// built, for the advisor role to read on the next (its own) round.
pub(crate) const REQUEST_ACCUMULATOR_KEY: &str = "consult_advisor.shared.request";
/// Accumulator entry holding the advisor's plain-text answer, for the
/// executor role to read on re-entry.
pub(crate) const ANSWER_ACCUMULATOR_KEY: &str = "consult_advisor.shared.answer";

/// Which half of the two-step flow a `ConsultAdvisor`-family filter
/// instance plays. Shared because the split itself — one instance per
/// named IRR step, `role: executor` detecting the call and folding the
/// answer back, `role: advisor` always consulting and transitioning back
/// — is identical regardless of which protocol the executor speaks.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Role {
    /// Runs in the step that talks to the main (executor) model.
    Executor,
    /// Runs in the step that talks to the advisor model.
    Advisor,
}

/// Whether this request body is an IRR re-entry (a later agentic round),
/// distinguished by the router-owned [`IterationState`] carrying the
/// previous round's response. A fresh, first-round request has none.
/// Protocol-agnostic: this only inspects core IRR state, never the body.
pub(crate) fn is_reentry(ctx: &HttpFilterContext<'_>) -> bool {
    ctx.extensions
        .get::<IterationState>()
        .and_then(|state| state.previous_response.as_ref())
        .is_some()
}

/// Whether the original client request asked for a streamed response.
/// Protocol-agnostic: both Anthropic Messages and OpenAI Responses place a
/// top-level boolean `stream` field on the create request.
pub(crate) fn original_wanted_streaming(ctx: &HttpFilterContext<'_>) -> bool {
    ctx.extensions
        .get::<IterationState>()
        .and_then(|state| serde_json::from_slice::<Value>(&state.original_request.body).ok())
        .and_then(|value| value.get("stream").and_then(Value::as_bool))
        .unwrap_or(false)
}

/// Force `"stream": false` on a request body, then serialize it.
/// Protocol-agnostic: both wire formats use the same top-level field.
pub(crate) fn force_non_streaming_and_serialize(filter_name: &str, mut request: Value) -> Result<Bytes, FilterError> {
    if let Some(object) = request.as_object_mut() {
        object.insert("stream".to_owned(), Value::Bool(false));
    }
    serde_json::to_vec(&request)
        .map(Bytes::from)
        .map_err(|error| FilterError::from(format!("{filter_name}: request serialization failed: {error}")))
}

/// An instance's own `role: advisor` configuration, bundled so
/// [`handle_advisor_request_body`] doesn't need five separate parameters.
pub(crate) struct AdvisorConfig<'a> {
    /// Model name sent in the advisor's own request body. `None` only if a
    /// `role: advisor` instance is misconfigured without `target_model`
    /// (`from_config` should have rejected that).
    pub(crate) target_model: Option<&'a str>,
    /// System prompt for the advisor's one-shot request: either the
    /// instance's own override, or [`DEFAULT_SYSTEM_PROMPT`].
    pub(crate) system_prompt: &'a str,
    /// `max_tokens` for the advisor's one-shot request.
    pub(crate) advisor_max_tokens: u32,
}

/// What the executor role hands the advisor role across the step
/// transition: the question (already resolved to
/// [`DEFAULT_ADVISORY_REQUEST`] if the model didn't supply one) and the
/// serialized conversation context.
#[derive(Serialize, Deserialize)]
pub(crate) struct AdvisorRequest {
    /// The tool call's own argument, or [`DEFAULT_ADVISORY_REQUEST`].
    pub(crate) question: String,
    /// Serialized executor conversation so far, including the tool-calling
    /// turn, as background evidence for the advisor.
    pub(crate) context: String,
}

/// Force the upcoming backend round to the buffered subrequest transport,
/// regardless of what the client asked for.
pub(crate) fn force_buffered_transport(ctx: &mut HttpFilterContext<'_>) {
    ctx.set_subrequest_response_mode(SubRequestResponseMode::Buffered);
}

/// Publish the loop decision for the IRR transition table, under
/// `filter_name` (the calling filter's own registered name, since the IRR
/// config's `on_result` entries match a filter by that name).
pub(crate) fn set_action(
    ctx: &mut HttpFilterContext<'_>,
    filter_name: &'static str,
    action: &'static str,
) -> Result<(), FilterError> {
    ctx.filter_results
        .entry(filter_name)
        .or_default()
        .set("action", action)?;
    Ok(())
}

/// Concatenate every `text` content block, treating an absent content
/// array as having none.
pub(crate) fn concat_text_blocks(content: Option<&Vec<Value>>) -> String {
    content
        .into_iter()
        .flatten()
        .filter(|block| block.get("type").and_then(Value::as_str) == Some("text"))
        .filter_map(|block| block.get("text").and_then(Value::as_str))
        .collect()
}

/// Extract the advisor's plain-text answer from its buffered one-shot
/// Anthropic Messages-shaped response.
pub(crate) fn response_text(bytes: &[u8]) -> Option<String> {
    let response: Value = serde_json::from_slice(bytes).ok()?;
    Some(concat_text_blocks(response.get("content").and_then(Value::as_array)))
}

/// Build the advisor's one-shot request body.
pub(crate) fn build_advisor_request(
    filter_name: &str,
    target_model: &str,
    system_prompt: &str,
    advisor_max_tokens: u32,
    request: &AdvisorRequest,
) -> Result<Bytes, FilterError> {
    let user_text = format!(
        "Advisory request: {}\n\nExecutor context and reasoning so far:\n{}",
        request.question, request.context
    );
    let advisor_request = json!({
        "model": target_model,
        "max_tokens": advisor_max_tokens,
        "stream": false,
        "system": system_prompt,
        "messages": [{"role": "user", "content": [{"type": "text", "text": user_text}]}],
    });
    let rebuilt = serde_json::to_vec(&advisor_request)
        .map_err(|error| FilterError::from(format!("{filter_name}: advisor request serialization failed: {error}")))?;
    Ok(Bytes::from(rebuilt))
}

/// Shared `role: advisor` request-phase handling: read the [`AdvisorRequest`]
/// the executor role stashed, build the one-shot advisor request, force
/// buffered transport, and set it as this round's outgoing body.
///
/// # Errors
///
/// Returns an error when IRR iteration state or the pending
/// [`AdvisorRequest`] is unavailable, or when `target_model` is `None`
/// (which only happens if a `role: advisor` instance is misconfigured
/// without `target_model` — `from_config` should have rejected that).
pub(crate) fn handle_advisor_request_body(
    filter_name: &'static str,
    ctx: &mut HttpFilterContext<'_>,
    body: &mut Option<Bytes>,
    config: &AdvisorConfig<'_>,
) -> Result<FilterAction, FilterError> {
    let Some(iteration_state) = ctx.extensions.get::<IterationState>() else {
        return Err(FilterError::from(format!(
            "{filter_name}: IRR iteration state unavailable while dispatching to the advisor"
        )));
    };
    let Some(request_bytes) = iteration_state.accumulator.get(REQUEST_ACCUMULATOR_KEY) else {
        return Err(FilterError::from(format!(
            "{filter_name}: no pending consult-advisor request during advisor dispatch"
        )));
    };
    let request: AdvisorRequest = serde_json::from_slice(request_bytes)
        .map_err(|error| FilterError::from(format!("{filter_name}: pending advisor request corrupt: {error}")))?;
    let Some(target_model) = config.target_model else {
        return Err(FilterError::from(format!(
            "{filter_name}: 'target_model' missing for role: advisor"
        )));
    };
    let rebuilt = build_advisor_request(
        filter_name,
        target_model,
        config.system_prompt,
        config.advisor_max_tokens,
        &request,
    )?;
    force_buffered_transport(ctx);
    ctx.extensions.insert(NextIterationBody(rebuilt.clone()));
    ctx.request_headers_to_set
        .push((CONTENT_TYPE, HeaderValue::from_static("application/json")));
    *body = Some(rebuilt);
    Ok(FilterAction::Continue)
}

/// Shared `role: advisor` response-phase handling: read the advisor's
/// plain-text answer from its buffered response, stash it for the
/// executor role to read on re-entry, and publish `fold_back`.
///
/// # Errors
///
/// Returns an error when the body is missing or not valid JSON, or when
/// IRR iteration state is unavailable.
pub(crate) fn handle_advisor_response_body(
    filter_name: &'static str,
    ctx: &mut HttpFilterContext<'_>,
    body: &Option<Bytes>,
) -> Result<FilterAction, FilterError> {
    let Some(bytes) = body.as_deref() else {
        return Err(FilterError::from(format!(
            "{filter_name}: advisor response body unavailable"
        )));
    };
    let Some(answer) = response_text(bytes) else {
        return Err(FilterError::from(format!(
            "{filter_name}: advisor response was not valid JSON"
        )));
    };
    let iteration_state = ctx.extensions.get_mut::<IterationState>().ok_or_else(|| {
        FilterError::from(format!(
            "{filter_name}: IRR iteration state unavailable while recording the advisor's answer"
        ))
    })?;
    iteration_state
        .accumulator
        .insert(ANSWER_ACCUMULATOR_KEY.to_owned(), Bytes::from(answer.into_bytes()));
    set_action(ctx, filter_name, ACTION_FOLD_BACK)?;
    Ok(FilterAction::Continue)
}

/// Serialize an [`AdvisorRequest`] into the executor role's own
/// [`REQUEST_ACCUMULATOR_KEY`] entry, for the advisor role to read on its
/// own (next) round.
///
/// # Errors
///
/// Returns an error when IRR iteration state is unavailable, or when
/// `request` fails to serialize (never expected to happen in practice).
pub(crate) fn stash_advisor_request(
    filter_name: &'static str,
    ctx: &mut HttpFilterContext<'_>,
    request: &AdvisorRequest,
) -> Result<(), FilterError> {
    let bytes = serde_json::to_vec(request)
        .map_err(|error| FilterError::from(format!("{filter_name}: advisor request serialization failed: {error}")))?;
    let iteration_state = ctx.extensions.get_mut::<IterationState>().ok_or_else(|| {
        FilterError::from(format!(
            "{filter_name}: IRR iteration state unavailable while stashing the advisor request"
        ))
    })?;
    iteration_state
        .accumulator
        .insert(REQUEST_ACCUMULATOR_KEY.to_owned(), Bytes::from(bytes));
    Ok(())
}

/// Read and remove the advisor's answer the advisor role stashed, for the
/// executor role to fold back into its own conversation shape on re-entry.
///
/// # Errors
///
/// Returns an error when IRR iteration state or the stashed answer is
/// unavailable, or when the stashed bytes are not valid UTF-8 (never
/// expected to happen in practice, since [`handle_advisor_response_body`]
/// only ever stashes a `String`).
pub(crate) fn take_advisor_answer(
    filter_name: &'static str,
    ctx: &mut HttpFilterContext<'_>,
) -> Result<String, FilterError> {
    let iteration_state = ctx.extensions.get_mut::<IterationState>().ok_or_else(|| {
        FilterError::from(format!(
            "{filter_name}: IRR iteration state unavailable while recovering the advisor's answer"
        ))
    })?;
    let Some(answer_bytes) = iteration_state.accumulator.remove(ANSWER_ACCUMULATOR_KEY) else {
        return Err(FilterError::from(format!(
            "{filter_name}: no advisor answer available during executor re-entry"
        )));
    };
    String::from_utf8(answer_bytes.to_vec())
        .map_err(|error| FilterError::from(format!("{filter_name}: stashed advisor answer was not UTF-8: {error}")))
}

/// Whether the upstream response succeeded, treating an absent header (not
/// yet populated) as success so classification proceeds. Protocol-agnostic:
/// only inspects the core response status, never the body.
pub(crate) fn is_success_response(ctx: &HttpFilterContext<'_>) -> bool {
    ctx.response_header
        .as_ref()
        .is_none_or(|response| response.status.is_success())
}
