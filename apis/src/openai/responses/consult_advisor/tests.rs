use super::*;

fn executor_filter() -> OpenAiConsultAdvisorFilter {
    OpenAiConsultAdvisorFilter {
        role: Role::Executor,
        tool_name: DEFAULT_TOOL_NAME.to_owned(),
        target_model: None,
        system_prompt: None,
        advisor_max_tokens: DEFAULT_ADVISOR_MAX_TOKENS,
        max_body_bytes: default_max_body_bytes(),
    }
}

fn advisor_filter(system_prompt: Option<String>) -> OpenAiConsultAdvisorFilter {
    OpenAiConsultAdvisorFilter {
        role: Role::Advisor,
        tool_name: DEFAULT_TOOL_NAME.to_owned(),
        target_model: Some("advisor-model".to_owned()),
        system_prompt,
        advisor_max_tokens: DEFAULT_ADVISOR_MAX_TOKENS,
        max_body_bytes: default_max_body_bytes(),
    }
}

#[test]
fn from_config_rejects_advisor_role_without_target_model() {
    let yaml = serde_yaml::from_str("role: advisor").unwrap();
    let result = OpenAiConsultAdvisorFilter::from_config(&yaml);
    assert!(
        result.is_err(),
        "expected an error when target_model is missing for role: advisor"
    );
    let error = result.err().expect("checked above");
    assert!(error.to_string().contains("target_model"));
}

#[test]
fn from_config_rejects_tool_name_for_advisor_role() {
    let yaml = serde_yaml::from_str("role: advisor\ntarget_model: advisor-model\ntool_name: ConsultAdvisor").unwrap();
    let result = OpenAiConsultAdvisorFilter::from_config(&yaml);
    assert!(
        result.is_err(),
        "expected an error when tool_name is set for role: advisor"
    );
    let error = result.err().expect("checked above");
    assert!(error.to_string().contains("tool_name"));
}

#[test]
fn resolved_system_prompt_defaults_when_unconfigured() {
    assert_eq!(advisor_filter(None).resolved_system_prompt(), DEFAULT_SYSTEM_PROMPT);
}

#[test]
fn resolved_system_prompt_honors_configured_override() {
    assert_eq!(
        advisor_filter(Some("Custom advisor prompt".to_owned())).resolved_system_prompt(),
        "Custom advisor prompt"
    );
}

#[test]
fn finds_managed_call_with_question_among_other_output() {
    let body = json!({
        "id": "resp_1",
        "output": [
            {"type": "message", "id": "msg_1", "role": "assistant", "content": [{"type": "output_text", "text": "Let me ask."}]},
            {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "ConsultAdvisor", "arguments": "{\"question\":\"Is this safe?\"}"},
        ],
    });
    let bytes = serde_json::to_vec(&body).unwrap();
    let (call_id, question, output) = executor_filter()
        .managed_call_from_response(&bytes)
        .expect("managed call");
    assert_eq!(call_id, "call_1");
    assert_eq!(question, Some("Is this safe?".to_owned()));
    assert_eq!(output.len(), 2);
}

#[test]
fn finds_managed_call_with_no_question_argument() {
    let body = json!({
        "output": [
            {"type": "function_call", "call_id": "call_1", "name": "ConsultAdvisor", "arguments": "{}"},
        ],
    });
    let bytes = serde_json::to_vec(&body).unwrap();
    let (call_id, question, _output) = executor_filter()
        .managed_call_from_response(&bytes)
        .expect("the call is still detected without a question argument");
    assert_eq!(call_id, "call_1");
    assert_eq!(question, None);
}

#[test]
fn ignores_unmanaged_tool_name() {
    let body = json!({
        "output": [
            {"type": "function_call", "call_id": "call_1", "name": "SomeOtherTool", "arguments": "{}"},
        ],
    });
    let bytes = serde_json::to_vec(&body).unwrap();
    assert!(executor_filter().managed_call_from_response(&bytes).is_none());
}

#[test]
fn has_unanswerable_function_call_ignores_the_managed_call_itself() {
    let output = vec![
        json!({"type": "message", "content": [{"type": "output_text", "text": "Let me ask."}]}),
        json!({"type": "function_call", "call_id": "call_1", "name": "ConsultAdvisor", "arguments": "{}"}),
    ];
    assert!(!has_unanswerable_function_call(&output, "call_1"));
}

#[test]
fn has_unanswerable_function_call_detects_a_second_function_call() {
    let output = vec![
        json!({"type": "function_call", "call_id": "call_1", "name": "ConsultAdvisor", "arguments": "{}"}),
        json!({"type": "function_call", "call_id": "call_2", "name": "SomeOtherTool", "arguments": "{}"}),
    ];
    assert!(has_unanswerable_function_call(&output, "call_1"));
}

// `advisor_context` and `persist_consult_exchange` both need a live
// `HttpFilterContext` with a real `ResponsesState` extension installed —
// not practical to build in a unit test (same reason the Anthropic
// filter's own `IterationState`-dependent functions have no direct unit
// tests either). They are covered by the SDK-driven integration test
// instead (per this repo's AGENTS.md convention for `apis/src/`), which
// asserts on the real, fully-reconstructed conversation sent to the
// executor backend after fold-back — the thing that actually matters.
