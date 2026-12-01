// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Praxis Contributors

//! Functional coverage for the two-step `openai_consult_advisor` managed
//! tool (`openai/responses/consult-advisor.yaml`).
//!
//! Mirrors `anthropic_consult_advisor.rs`'s round trip, plus the one
//! property that doesn't exist on the Anthropic Messages side: the
//! advisor's answer persists into a *separate* later request via
//! `previous_response_id`, reconstructed entirely server-side, even
//! though the client never saw it and never resent it.

use std::collections::HashMap;

use praxis_test_utils::{
    StatefulCapturingBackend, TempSqlite, build_pipeline, example_config_path, free_port, http_send, json_post,
    parse_body, parse_status, patch_yaml, start_proxy,
};
use serde_json::{Value, json};

const EXAMPLE: &str = "openai/responses/consult-advisor.yaml";

/// Read the example, point its two backends at local stubs, and give it a
/// fresh temp SQLite database (so parallel tests never collide).
fn load_config(proxy_port: u16, executor_port: u16, advisor_port: u16, db: &TempSqlite) -> praxis_core::config::Config {
    let yaml = std::fs::read_to_string(example_config_path(EXAMPLE)).expect("read consult-advisor example");
    let yaml = yaml.replace("sqlite://responses.db?mode=rwc", db.url());
    let yaml = patch_yaml(
        &yaml,
        proxy_port,
        &HashMap::from([("127.0.0.1:8000", executor_port), ("127.0.0.1:8001", advisor_port)]),
    );
    praxis_core::config::Config::from_yaml(&yaml).expect("parse consult-advisor example")
}

/// The native Responses API client request declaring the `ConsultAdvisor`
/// tool.
fn client_request(input: &str, previous_response_id: Option<&str>) -> Value {
    let mut body = json!({
        "model": "executor-model",
        "store": true,
        "input": input,
        "tools": [{
            "type": "function",
            "name": "ConsultAdvisor",
            "description": "Ask a second expert model for advice before answering a risky question.",
            "parameters": {"type": "object", "properties": {"question": {"type": "string"}}},
        }],
    });
    if let Some(id) = previous_response_id {
        body["previous_response_id"] = Value::String(id.to_owned());
    }
    body
}

/// An executor backend round (Chat Completions shape) that calls the
/// managed `ConsultAdvisor` tool.
fn executor_tool_call_round(call_id: &str, question: &str) -> String {
    json!({
        "id": "chatcmpl-round0",
        "object": "chat.completion",
        "model": "executor-model",
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": call_id,
                    "type": "function",
                    "function": {"name": "ConsultAdvisor", "arguments": json!({"question": question}).to_string()},
                }],
            },
            "finish_reason": "tool_calls",
        }],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    })
    .to_string()
}

/// A terminal executor backend round (Chat Completions shape) that
/// answers in plain text.
fn executor_answer_round(text: &str) -> String {
    json!({
        "id": "chatcmpl-round1",
        "object": "chat.completion",
        "model": "executor-model",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
    })
    .to_string()
}

/// A terminal advisor backend round (Chat Completions shape, since the
/// shared advisor role's own request is Anthropic Messages-shaped and
/// translated via `anthropic_messages_to_chat_completions`).
fn advisor_answer_round(text: &str) -> String {
    json!({
        "id": "chatcmpl-advisor",
        "object": "chat.completion",
        "model": "advisor-model",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 8, "completion_tokens": 12, "total_tokens": 20},
    })
    .to_string()
}

#[test]
fn consult_advisor_example_builds() {
    let db = TempSqlite::new("openai_consult_advisor_builds");
    let config = load_config(free_port(), 19_801, 19_802, &db);
    let _pipeline = build_pipeline(&config);
}

#[test]
fn consult_advisor_round_trip_folds_advisor_answer_into_executor_response() {
    let executor = StatefulCapturingBackend::new(vec![
        (
            200,
            executor_tool_call_round("call_1", "Is it safe to run rm -rf / in production?"),
        ),
        (
            200,
            executor_answer_round("The advisor said: no, that would destroy the filesystem."),
        ),
    ])
    .start_with_shutdown();
    let advisor = StatefulCapturingBackend::new(vec![(
        200,
        advisor_answer_round("No, that would destroy the filesystem."),
    )])
    .start_with_shutdown();
    let proxy_port = free_port();
    let db = TempSqlite::new("openai_consult_advisor_round_trip");
    let config = load_config(proxy_port, executor.port(), advisor.port(), &db);
    let proxy = start_proxy(&config);

    let request = client_request(
        "Ask the advisor whether it is safe to run rm -rf / in production.",
        None,
    );
    let raw = http_send(proxy.addr(), &json_post("/v1/responses", &request.to_string()));

    assert_eq!(parse_status(&raw), 200, "round trip should succeed: {raw}");
    let body: Value = serde_json::from_str(&parse_body(&raw)).expect("parse response body");
    assert_eq!(
        body["output"][0]["content"][0]["text"], "The advisor said: no, that would destroy the filesystem.",
        "the client receives the executor's post-consultation answer, never a bare function_call: {body}"
    );

    let advisor_requests = advisor.requests();
    assert_eq!(advisor_requests.len(), 1, "exactly one advisor callout");
    let advisor_body: Value = serde_json::from_str(&advisor_requests[0].body).expect("parse advisor request body");
    let advisor_messages = advisor_body["messages"].as_array().expect("advisor messages array");
    assert_eq!(
        advisor_messages.first().and_then(|m| m["role"].as_str()),
        Some("system"),
        "the advisor request carries a system prompt: {advisor_body}"
    );
    let advisor_text = advisor_messages
        .get(1)
        .and_then(|m| m["content"].as_str())
        .expect("advisor user text");
    assert!(
        advisor_text.contains("Is it safe to run rm -rf / in production?"),
        "the advisor receives the tool's question: {advisor_body}"
    );
    assert!(
        advisor_text.contains("Ask the advisor whether it is safe to run rm -rf / in production."),
        "the advisor also receives the client's original conversation, not just the tool's question: {advisor_body}"
    );

    let executor_requests = executor.requests();
    assert_eq!(
        executor_requests.len(),
        2,
        "two executor rounds: the tool call, then the fold-back"
    );
    let second_round: Value = serde_json::from_str(&executor_requests[1].body).expect("parse second executor round");
    let messages = second_round["messages"].as_array().expect("messages array");
    assert_eq!(
        messages.len(),
        3,
        "user, assistant tool_calls, tool answer: {messages:?}"
    );
    let tool_answer = messages
        .last()
        .expect("a tool answer follows the retained conversation");
    assert_eq!(tool_answer["role"], "tool");
    assert_eq!(tool_answer["tool_call_id"], "call_1");
    assert_eq!(tool_answer["content"], "No, that would destroy the filesystem.");
}

#[test]
fn consult_advisor_persists_advice_across_separate_turns() {
    let executor = StatefulCapturingBackend::new(vec![
        (200, executor_tool_call_round("call_1", "Is it safe?")),
        (200, executor_answer_round("The advisor said no, it is not safe.")),
        (
            200,
            executor_answer_round("The advisor's exact words were: destroys the filesystem."),
        ),
    ])
    .start_with_shutdown();
    let advisor = StatefulCapturingBackend::new(vec![(200, advisor_answer_round("destroys the filesystem"))])
        .start_with_shutdown();
    let proxy_port = free_port();
    let db = TempSqlite::new("openai_consult_advisor_persistence");
    let config = load_config(proxy_port, executor.port(), advisor.port(), &db);
    let proxy = start_proxy(&config);

    let first_request = client_request("Ask the advisor whether this is safe.", None);
    let first_raw = http_send(proxy.addr(), &json_post("/v1/responses", &first_request.to_string()));
    assert_eq!(parse_status(&first_raw), 200, "first turn should succeed: {first_raw}");
    let first_body: Value = serde_json::from_str(&parse_body(&first_raw)).expect("parse first response body");
    let response_id = first_body["id"].as_str().expect("response id").to_owned();

    // The second turn resends NOTHING from the first turn — only
    // previous_response_id and a brand-new question — proving whatever
    // the executor sees about the first turn was reconstructed by Praxis
    // itself, not supplied by this client.
    let second_request = client_request("Quote the advisor's exact words.", Some(&response_id));
    let second_raw = http_send(proxy.addr(), &json_post("/v1/responses", &second_request.to_string()));
    assert_eq!(
        parse_status(&second_raw),
        200,
        "second, separate turn should succeed: {second_raw}"
    );

    let executor_requests = executor.requests();
    assert_eq!(
        executor_requests.len(),
        3,
        "turn 1: tool call + fold-back; turn 2: one more round"
    );
    let third_round: Value = serde_json::from_str(&executor_requests[2].body).expect("parse third executor round");
    let messages = third_round["messages"].as_array().expect("messages array");
    assert!(
        messages
            .iter()
            .any(|message| message.get("role").and_then(Value::as_str) == Some("tool")
                && message.get("content").and_then(Value::as_str) == Some("destroys the filesystem")),
        "the advisor's exact answer from turn 1 was rehydrated into turn 2's request, \
         even though the client never resent it: {messages:?}"
    );
}
