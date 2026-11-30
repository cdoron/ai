#!/usr/bin/env python3
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "anthropic",
#     "pytest>=8.0",
# ]
# ///
"""Anthropic SDK coverage for the two-step `consult_advisor` managed tool.

Exercises `examples/configs/anthropic/consult-advisor.yaml` end to end
through the real Anthropic Python SDK: a single `messages.create()` call
whose executor model calls the managed `ConsultAdvisor` tool transitions the
proxy's `iterative_request_router` to a second step that consults a
separate advisor backend, then folds the advisor's answer back into the
executor's conversation before the client ever sees a `tool_use` turn.

This complements the lower-level functional coverage in
`tests/integration/tests/suite/examples/anthropic_consult_advisor.rs`, which
exercises the same example over raw HTTP; this suite instead verifies the
round trip survives through the real SDK's own request/response handling.
"""

import json
import os
import signal
import subprocess
import tempfile
import threading
from collections import deque
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from anthropic import Anthropic

from conftest import find_binary as _find_binary
from conftest import free_port as _free_port
from conftest import wait_for_proxy as _wait_for_proxy

CONFIG_PATH = "examples/configs/anthropic/consult-advisor.yaml"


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


EXECUTOR_STATE = _RecordingState(json.dumps({"type": "error"}).encode())
ADVISOR_STATE = _RecordingState(json.dumps({"type": "error"}).encode())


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
    """Anthropic SDK client against the checked-in `consult-advisor.yaml` example."""
    with ExitStack() as stack:
        executor_server, executor_thread = _start_backend(_ExecutorHandler)
        stack.callback(_stop_backend, executor_server, executor_thread)
        advisor_server, advisor_thread = _start_backend(_AdvisorHandler)
        stack.callback(_stop_backend, advisor_server, advisor_thread)

        proxy_port = _free_port()
        config_path = _retarget_example(CONFIG_PATH, [
            ('address: "127.0.0.1:8080"', f'address: "127.0.0.1:{proxy_port}"'),
            ('endpoints: ["127.0.0.1:8000"]', f'endpoints: ["127.0.0.1:{executor_server.server_address[1]}"]'),
            ('endpoints: ["127.0.0.1:8001"]', f'endpoints: ["127.0.0.1:{advisor_server.server_address[1]}"]'),
        ])
        stack.callback(os.unlink, config_path)
        proc = _start_proxy(config_path, proxy_port)
        stack.callback(_stop_proxy, proc)
        yield Anthropic(
            base_url=f"http://127.0.0.1:{proxy_port}",
            api_key="test-key",
            max_retries=0,
            timeout=10.0,
        )


def _tool_call_message(tool_use_id: str, question: str) -> dict:
    return {
        "type": "message", "id": "msg_round0", "role": "assistant", "model": "executor-model",
        "content": [
            {"type": "tool_use", "id": tool_use_id, "name": "ConsultAdvisor", "input": {"question": question}},
        ],
        "stop_reason": "tool_use", "stop_sequence": None,
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }


def _text_message(message_id: str, model: str, text: str) -> dict:
    return {
        "type": "message", "id": message_id, "role": "assistant", "model": model,
        "content": [{"type": "text", "text": text}],
        "stop_reason": "end_turn", "stop_sequence": None,
        "usage": {"input_tokens": 20, "output_tokens": 10},
    }


class TestAnthropicConsultAdvisor:
    def test_round_trip_folds_advisor_answer_into_executor_response(self, consult_advisor_client):
        EXECUTOR_STATE.script(_tool_call_message("toolu_1", "Is it safe to run rm -rf / in production?"))
        EXECUTOR_STATE.script(
            _text_message("msg_round1", "executor-model", "The advisor said: no, that would destroy the filesystem.")
        )
        ADVISOR_STATE.script(_text_message("msg_advisor", "advisor-model", "No, that would destroy the filesystem."))

        response = consult_advisor_client.messages.create(
            model="executor-model",
            max_tokens=1024,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": "Ask the advisor whether it is safe to run rm -rf / in production."},
                ],
            }],
            tools=[{
                "name": "ConsultAdvisor",
                "description": "Ask a second expert model for advice before answering a risky question.",
                "input_schema": {"type": "object", "properties": {"question": {"type": "string"}}},
            }],
        )

        assert response.content[0].text == "The advisor said: no, that would destroy the filesystem.", (
            "the SDK client receives the executor's post-consultation answer, never a bare tool_use turn"
        )
        assert response.stop_reason == "end_turn"

        assert len(EXECUTOR_STATE.requests) == 2, "two executor rounds: the tool call, then the fold-back"
        assert len(ADVISOR_STATE.requests) == 1, "exactly one advisor callout"

        advisor_text = ADVISOR_STATE.requests[0]["messages"][0]["content"][0]["text"]
        assert "Is it safe to run rm -rf / in production?" in advisor_text, (
            "the advisor receives the tool's question"
        )
        assert "Ask the advisor whether it is safe to run rm -rf / in production." in advisor_text, (
            "the advisor also receives the client's original conversation, not just the tool's question"
        )
        assert isinstance(ADVISOR_STATE.requests[0].get("system"), str) and ADVISOR_STATE.requests[0]["system"], (
            "the advisor request carries a system prompt"
        )

        fold_back_messages = EXECUTOR_STATE.requests[1]["messages"]
        tool_result = fold_back_messages[-1]
        assert tool_result["content"][0]["tool_use_id"] == "toolu_1"
        assert tool_result["content"][0]["content"] == "No, that would destroy the filesystem."


if __name__ == "__main__":
    import sys

    pytest.main([__file__, *sys.argv[1:]])
