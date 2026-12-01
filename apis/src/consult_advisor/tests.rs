use super::*;

#[test]
fn build_advisor_request_embeds_question_and_context_in_user_text() {
    let request = AdvisorRequest {
        question: "Is this safe?".to_owned(),
        context: r#"[{"role":"user","content":[{"type":"text","text":"original question"}]}]"#.to_owned(),
    };
    let bytes = build_advisor_request(
        "consult_advisor",
        "advisor-model",
        DEFAULT_SYSTEM_PROMPT,
        1024,
        &request,
    )
    .unwrap();
    let parsed: Value = serde_json::from_slice(&bytes).unwrap();
    let text = parsed
        .get("messages")
        .and_then(|messages| messages.get(0))
        .and_then(|message| message.get("content"))
        .and_then(|content| content.get(0))
        .and_then(|block| block.get("text"))
        .and_then(Value::as_str)
        .expect("advisor user text");
    assert!(text.contains("Advisory request: Is this safe?"), "{text}");
    assert!(text.contains("original question"), "{text}");
}

#[test]
fn build_advisor_request_carries_system_prompt_and_model() {
    let request = AdvisorRequest {
        question: "Is this safe?".to_owned(),
        context: "[]".to_owned(),
    };
    let bytes = build_advisor_request(
        "consult_advisor",
        "advisor-model",
        "Custom advisor prompt",
        512,
        &request,
    )
    .unwrap();
    let parsed: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(parsed.get("model").and_then(Value::as_str), Some("advisor-model"));
    assert_eq!(
        parsed.get("system").and_then(Value::as_str),
        Some("Custom advisor prompt")
    );
    assert_eq!(parsed.get("max_tokens").and_then(Value::as_u64), Some(512));
    assert_eq!(parsed.get("stream").and_then(Value::as_bool), Some(false));
}

#[test]
fn response_text_concatenates_text_blocks() {
    let body = json!({"content": [{"type": "text", "text": "Yes, "}, {"type": "text", "text": "it is safe."}]});
    let bytes = serde_json::to_vec(&body).unwrap();
    assert_eq!(response_text(&bytes).unwrap(), "Yes, it is safe.");
}

#[test]
fn response_text_ignores_non_text_blocks() {
    let body = json!({"content": [
        {"type": "tool_use", "id": "toolu_1", "name": "Other", "input": {}},
        {"type": "text", "text": "ok"},
    ]});
    let bytes = serde_json::to_vec(&body).unwrap();
    assert_eq!(response_text(&bytes).unwrap(), "ok");
}

#[test]
fn concat_text_blocks_treats_absent_content_as_empty() {
    assert_eq!(concat_text_blocks(None), "");
}
