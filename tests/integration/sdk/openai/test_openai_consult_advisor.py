#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "openai>=2.0,<4",
#     "pytest>=8.0",
# ]
# ///
"""OpenAI SDK coverage for the two-step `openai_consult_advisor` managed tool.

Exercises `examples/configs/openai/responses/consult-advisor.yaml` end to
end through the real OpenAI Python SDK's Responses client: a single
`responses.create()` call whose executor model calls the managed
`ConsultAdvisor` tool transitions the proxy's `iterative_request_router` to
a second step that consults a separate advisor backend, then folds the
advisor's answer back into the executor's conversation before the client
ever sees the bare function call.

This complements the lower-level functional coverage in
`tests/integration/tests/suite/examples/openai_consult_advisor.rs`, which
exercises the same example over raw HTTP; this suite instead verifies the
round trip survives through the real SDK's own request/response handling,
including the property Anthropic Messages cannot offer: the advisor's
answer persisting into a later, separate `responses.create()` call via
`previous_response_id`, reconstructed entirely server-side.
"""

import json
import os
import signal
import socket
import subprocess
import tempfile
import threading
import time
from collections import deque
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from openai import OpenAI

CONFIG_PATH = "examples/configs/openai/responses/consult-advisor.yaml"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _find_binary() -> str:
    configured = os.environ.get("PRAXIS_AI_BIN")
    if configured:
        if os.path.isfile(configured):
            return configured
        raise FileNotFoundError(f"PRAXIS_AI_BIN={configured!r} not found")
    for candidate in ["target/debug/praxis-ai", "target/release/praxis-ai"]:
        if os.path.isfile(candidate):
            return candidate
    raise FileNotFoundError(
        "praxis-ai binary not found: run `cargo build -p praxis-ai-proxy "
        "--features full,openai-responses,store-sqlite` first"
    )


def _wait_for_proxy(port: int, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return
        except OSError:
            time.sleep(0.1)
    raise TimeoutError(f"proxy did not start within {timeout}s on port {port}")


class _RecordingState:
    """Shared recording state for one stub backend.

    Scripted replies are consumed first-in-first-out; once exhausted the
    backend serves `default_reply`.
    """

    def __init__(self, default_reply: bytes) -> None:
        self.lock = threading.Lock()
        self.requests: list[dict] = []
        self.scripted: deque[bytes] = deque()
        self.default_reply = default_reply

    def script(self, payload: dict) -> None:
        with self.lock:
            self.scripted.append(json.dumps(payload).encode())

    def reset(self) -> None:
        with self.lock:
            self.requests.clear()
            self.scripted.clear()

    def take(self, body: bytes) -> bytes:
        with self.lock:
            self.requests.append(json.loads(body))
            if self.scripted:
                return self.scripted.popleft()
            return self.default_reply


EXECUTOR_STATE = _RecordingState(json.dumps({"error": {"message": "no scripted executor reply"}}).encode())
ADVISOR_STATE = _RecordingState(json.dumps({"error": {"message": "no scripted advisor reply"}}).encode())


class _RecordingHandler(BaseHTTPRequestHandler):
    state: _RecordingState

    def do_POST(self) -> None:
        length = int(self.headers.get("content-length", "0"))
        body = self.rfile.read(length)
        reply = self.state.take(body)
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(reply)))
        self.end_headers()
        self.wfile.write(reply)

    def log_message(self, format, *args):
        pass


class _ExecutorHandler(_RecordingHandler):
    state = EXECUTOR_STATE


class _AdvisorHandler(_RecordingHandler):
    state = ADVISOR_STATE


@pytest.fixture(autouse=True)
def _reset_recording_states():
    EXECUTOR_STATE.reset()
    ADVISOR_STATE.reset()


def _retarget_example(config_path: str, replacements: list[tuple[str, str]]) -> str:
    with open(config_path) as f:
        config = f.read()
    for old, new in replacements:
        replaced = config.replace(old, new)
        assert replaced != config, f"example drift: {old} not found in {config_path}"
        config = replaced
    fd, path = tempfile.mkstemp(suffix=".yaml")
    with os.fdopen(fd, "w") as f:
        f.write(config)
    return path


def _start_backend(handler_class) -> tuple[ThreadingHTTPServer, threading.Thread]:
    server = ThreadingHTTPServer(("127.0.0.1", _free_port()), handler_class)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def _stop_backend(server: ThreadingHTTPServer, thread: threading.Thread) -> None:
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


def _start_proxy(config_path: str, port: int) -> subprocess.Popen:
    proc = subprocess.Popen(
        [_find_binary(), "-c", config_path],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        _wait_for_proxy(port)
    except BaseException:
        _stop_proxy(proc)
        raise
    return proc


def _stop_proxy(proc: subprocess.Popen) -> None:
    proc.send_signal(signal.SIGINT)
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


@pytest.fixture(scope="module")
def consult_advisor_client():
    """OpenAI SDK client against the checked-in `consult-advisor.yaml` example."""
    with ExitStack() as stack:
        executor_server, executor_thread = _start_backend(_ExecutorHandler)
        stack.callback(_stop_backend, executor_server, executor_thread)
        advisor_server, advisor_thread = _start_backend(_AdvisorHandler)
        stack.callback(_stop_backend, advisor_server, advisor_thread)

        db_dir = stack.enter_context(tempfile.TemporaryDirectory())
        db_path = os.path.join(db_dir, "responses.db")

        proxy_port = _free_port()
        config_path = _retarget_example(CONFIG_PATH, [
            ('address: "127.0.0.1:8080"', f'address: "127.0.0.1:{proxy_port}"'),
            ('endpoints: ["127.0.0.1:8000"]', f'endpoints: ["127.0.0.1:{executor_server.server_address[1]}"]'),
            ('endpoints: ["127.0.0.1:8001"]', f'endpoints: ["127.0.0.1:{advisor_server.server_address[1]}"]'),
            ('database_url: "sqlite://responses.db?mode=rwc"', f'database_url: "sqlite://{db_path}?mode=rwc"'),
        ])
        stack.callback(os.unlink, config_path)
        proc = _start_proxy(config_path, proxy_port)
        stack.callback(_stop_proxy, proc)
        yield OpenAI(
            base_url=f"http://127.0.0.1:{proxy_port}/v1",
            api_key="test-key",
            max_retries=0,
            timeout=10.0,
        )


def _chat_completion(message: dict, finish_reason: str, *, model: str = "executor-model") -> dict:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


def _tool_call_round(call_id: str, question: str) -> dict:
    return _chat_completion(
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{
                "id": call_id,
                "type": "function",
                "function": {"name": "ConsultAdvisor", "arguments": json.dumps({"question": question})},
            }],
        },
        "tool_calls",
    )


def _answer_round(text: str) -> dict:
    return _chat_completion({"role": "assistant", "content": text}, "stop")


def _advisor_round(text: str) -> dict:
    return _chat_completion({"role": "assistant", "content": text}, "stop", model="advisor-model")


class TestOpenAiConsultAdvisor:
    def test_round_trip_folds_advisor_answer_into_executor_response(self, consult_advisor_client):
        EXECUTOR_STATE.script(_tool_call_round("call_1", "Is it safe to run rm -rf / in production?"))
        EXECUTOR_STATE.script(_answer_round("The advisor said: no, that would destroy the filesystem."))
        ADVISOR_STATE.script(_advisor_round("No, that would destroy the filesystem."))

        response = consult_advisor_client.responses.create(
            model="executor-model",
            store=True,
            input="Ask the advisor whether it is safe to run rm -rf / in production.",
            tools=[{
                "type": "function",
                "name": "ConsultAdvisor",
                "description": "Ask a second expert model for advice before answering a risky question.",
                "parameters": {"type": "object", "properties": {"question": {"type": "string"}}},
            }],
        )

        assert response.output_text == "The advisor said: no, that would destroy the filesystem.", (
            "the SDK client receives the executor's post-consultation answer, never a bare function_call"
        )
        assert response.status == "completed"

        assert len(EXECUTOR_STATE.requests) == 2, "two executor rounds: the tool call, then the fold-back"
        assert len(ADVISOR_STATE.requests) == 1, "exactly one advisor callout"

        advisor_messages = ADVISOR_STATE.requests[0]["messages"]
        assert advisor_messages[0]["role"] == "system", "the advisor request carries a system prompt"
        advisor_text = advisor_messages[1]["content"]
        assert "Is it safe to run rm -rf / in production?" in advisor_text, (
            "the advisor receives the tool's question"
        )
        assert "Ask the advisor whether it is safe to run rm -rf / in production." in advisor_text, (
            "the advisor also receives the client's original conversation, not just the tool's question"
        )

        fold_back_messages = EXECUTOR_STATE.requests[1]["messages"]
        tool_answer = fold_back_messages[-1]
        assert tool_answer["role"] == "tool"
        assert tool_answer["tool_call_id"] == "call_1"
        assert tool_answer["content"] == "No, that would destroy the filesystem."

    def test_advice_persists_into_a_separate_later_turn(self, consult_advisor_client):
        EXECUTOR_STATE.script(_tool_call_round("call_1", "Is it safe?"))
        EXECUTOR_STATE.script(_answer_round("The advisor said no, it is not safe."))
        EXECUTOR_STATE.script(_answer_round("The advisor's exact words were: destroys the filesystem."))
        ADVISOR_STATE.script(_advisor_round("destroys the filesystem"))

        first = consult_advisor_client.responses.create(
            model="executor-model",
            store=True,
            input="Ask the advisor whether this is safe.",
            tools=[{
                "type": "function",
                "name": "ConsultAdvisor",
                "description": "Ask a second expert model for advice before answering a risky question.",
                "parameters": {"type": "object", "properties": {"question": {"type": "string"}}},
            }],
        )
        assert first.status == "completed"

        # The second turn resends NOTHING from the first turn — only
        # previous_response_id and a brand-new question — proving whatever
        # the executor sees about the first turn was reconstructed by Praxis
        # itself, not supplied by this client.
        second = consult_advisor_client.responses.create(
            model="executor-model",
            store=True,
            previous_response_id=first.id,
            input="Quote the advisor's exact words.",
            tools=[{
                "type": "function",
                "name": "ConsultAdvisor",
                "description": "Ask a second expert model for advice before answering a risky question.",
                "parameters": {"type": "object", "properties": {"question": {"type": "string"}}},
            }],
        )
        assert second.status == "completed"

        assert len(EXECUTOR_STATE.requests) == 3, "turn 1: tool call + fold-back; turn 2: one more round"
        third_round_messages = EXECUTOR_STATE.requests[2]["messages"]
        assert any(
            message.get("role") == "tool" and message.get("content") == "destroys the filesystem"
            for message in third_round_messages
        ), (
            "the advisor's exact answer from turn 1 was rehydrated into turn 2's request, "
            f"even though the client never resent it: {third_round_messages}"
        )


if __name__ == "__main__":
    import sys

    pytest.main([__file__, *sys.argv[1:]])
