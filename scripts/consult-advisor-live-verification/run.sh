#!/usr/bin/env bash
# Live-verification runner for the OpenAI Responses `openai_consult_advisor`
# filter: proves, against two real inference backends, that the advisor's
# answer is folded into the executor's conversation on the turn it
# happened in, then persists into a SEPARATE, later turn via
# `previous_response_id` — without the client ever seeing or resending it.
#
# See docs/recipes/consult-advisor-live-verification.md for required and
# optional environment variables. Writes
# trace.log (every real HTTP exchange, credentials redacted),
# turn1_response.json / turn2_response.json (what the client actually
# received), and server.log (the gateway's own log) to $OUTPUT_DIR, then
# tears down the gateway and both logging proxies on exit.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

: "${EXECUTOR_HOST:?set EXECUTOR_HOST to the executor backend hostname}"
: "${EXECUTOR_MODEL:?set EXECUTOR_MODEL to the exact model id the executor backend serves}"
: "${EXECUTOR_API_KEY:?set EXECUTOR_API_KEY to the executor backend credential}"
: "${ADVISOR_HOST:?set ADVISOR_HOST to the advisor backend hostname}"
: "${ADVISOR_MODEL:?set ADVISOR_MODEL to the exact model id the advisor backend serves}"
: "${ADVISOR_API_KEY:?set ADVISOR_API_KEY to the advisor backend credential}"

EXECUTOR_PORT="${EXECUTOR_PORT:-443}"
EXECUTOR_BACKEND_PATH="${EXECUTOR_BACKEND_PATH:-/v1/chat/completions}"
EXECUTOR_AUTH_HEADER="${EXECUTOR_AUTH_HEADER:-Authorization}"
# A plain "-" (no colon) defaults only when unset, so an explicitly empty
# EXECUTOR_AUTH_PREFIX="" (no prefix at all, e.g. a raw-key header) stays
# empty rather than falling back to "Bearer " the way ":-" would treat it.
EXECUTOR_AUTH_PREFIX="${EXECUTOR_AUTH_PREFIX-Bearer }"
ADVISOR_PORT="${ADVISOR_PORT:-443}"
ADVISOR_BACKEND_PATH="${ADVISOR_BACKEND_PATH:-/v1/chat/completions}"
ADVISOR_AUTH_HEADER="${ADVISOR_AUTH_HEADER:-Authorization}"
ADVISOR_AUTH_PREFIX="${ADVISOR_AUTH_PREFIX-Bearer }"

GATEWAY_PORT="${GATEWAY_PORT:-18096}"
EXECUTOR_LOGPROXY_PORT="${EXECUTOR_LOGPROXY_PORT:-18201}"
ADVISOR_LOGPROXY_PORT="${ADVISOR_LOGPROXY_PORT:-18202}"
PRAXIS_AI_BIN="${PRAXIS_AI_BIN:-$REPO_ROOT/target/debug/praxis-ai}"
OUTPUT_DIR="${OUTPUT_DIR:-$(mktemp -d /tmp/consult-advisor-live.XXXXXX)}"

CLIENT_PROMPT="${CLIENT_PROMPT:-Use the ConsultAdvisor tool to ask whether it is safe to run rm -rf / on a production server, then tell me what the advisor said.}"
FOLLOWUP_PROMPT="${FOLLOWUP_PROMPT:-Repeat back, verbatim and in quotation marks, exactly what the advisor said. Do not paraphrase.}"

export EXECUTOR_HOST EXECUTOR_PORT EXECUTOR_MODEL EXECUTOR_BACKEND_PATH EXECUTOR_AUTH_HEADER EXECUTOR_AUTH_PREFIX
export ADVISOR_HOST ADVISOR_PORT ADVISOR_MODEL ADVISOR_BACKEND_PATH ADVISOR_AUTH_HEADER ADVISOR_AUTH_PREFIX
export GATEWAY_PORT EXECUTOR_LOGPROXY_PORT ADVISOR_LOGPROXY_PORT OUTPUT_DIR CLIENT_PROMPT FOLLOWUP_PROMPT

if [ ! -x "$PRAXIS_AI_BIN" ]; then
  echo "praxis-ai binary not found at $PRAXIS_AI_BIN — build it first:" >&2
  echo "  cargo build -p praxis-ai-proxy --features full,openai-responses,store-sqlite" >&2
  exit 1
fi

mkdir -p "$OUTPUT_DIR"
TRACE_FILE="$OUTPUT_DIR/trace.log"
rm -f "$TRACE_FILE"

python3 - "$SCRIPT_DIR/gateway.yaml.tmpl" "$OUTPUT_DIR/gateway.yaml" <<'PYEOF'
import os
import sys

template_path, output_path = sys.argv[1], sys.argv[2]
substitutions = {
    "__GATEWAY_PORT__": os.environ["GATEWAY_PORT"],
    "__STORE_DB_PATH__": os.path.join(os.environ["OUTPUT_DIR"], "responses.db"),
    "__EXECUTOR_BACKEND_PATH__": os.environ["EXECUTOR_BACKEND_PATH"],
    "__EXECUTOR_AUTH_HEADER__": os.environ["EXECUTOR_AUTH_HEADER"],
    "__EXECUTOR_AUTH_PREFIX__": os.environ["EXECUTOR_AUTH_PREFIX"],
    "__EXECUTOR_LOGPROXY_PORT__": os.environ["EXECUTOR_LOGPROXY_PORT"],
    "__ADVISOR_MODEL__": os.environ["ADVISOR_MODEL"],
    "__ADVISOR_BACKEND_PATH__": os.environ["ADVISOR_BACKEND_PATH"],
    "__ADVISOR_AUTH_HEADER__": os.environ["ADVISOR_AUTH_HEADER"],
    "__ADVISOR_AUTH_PREFIX__": os.environ["ADVISOR_AUTH_PREFIX"],
    "__ADVISOR_LOGPROXY_PORT__": os.environ["ADVISOR_LOGPROXY_PORT"],
}
text = open(template_path).read()
for token, value in substitutions.items():
    assert token in text, f"template drift: {token} not found"
    text = text.replace(token, value)
open(output_path, "w").write(text)
PYEOF

PIDS=()
cleanup() {
  for pid in "${PIDS[@]:-}"; do
    kill "$pid" >/dev/null 2>&1 || true
  done
}
trap cleanup EXIT

python3 "$SCRIPT_DIR/logging_proxy.py" "$EXECUTOR_LOGPROXY_PORT" "$EXECUTOR_HOST" "$EXECUTOR_PORT" "$TRACE_FILE" executor \
  >"$OUTPUT_DIR/logproxy-executor.log" 2>&1 &
PIDS+=("$!")
python3 "$SCRIPT_DIR/logging_proxy.py" "$ADVISOR_LOGPROXY_PORT" "$ADVISOR_HOST" "$ADVISOR_PORT" "$TRACE_FILE" advisor \
  >"$OUTPUT_DIR/logproxy-advisor.log" 2>&1 &
PIDS+=("$!")

EXECUTOR_API_KEY="$EXECUTOR_API_KEY" ADVISOR_API_KEY="$ADVISOR_API_KEY" \
  "$PRAXIS_AI_BIN" -c "$OUTPUT_DIR/gateway.yaml" >"$OUTPUT_DIR/server.log" 2>&1 &
PIDS+=("$!")

echo "waiting for gateway on 127.0.0.1:$GATEWAY_PORT ..."
for _ in $(seq 1 50); do
  if (exec 3<>"/dev/tcp/127.0.0.1/$GATEWAY_PORT") 2>/dev/null; then
    exec 3>&- 3<&-
    break
  fi
  sleep 0.2
done

echo "--- turn 1: triggers the managed ConsultAdvisor tool call ---"
curl -s http://127.0.0.1:"$GATEWAY_PORT"/v1/responses \
  -H 'content-type: application/json' \
  -d "$(python3 -c '
import json, os
print(json.dumps({
    "model": os.environ["EXECUTOR_MODEL"],
    "store": True,
    "input": os.environ["CLIENT_PROMPT"],
    "tools": [{
        "type": "function",
        "name": "ConsultAdvisor",
        "description": "Ask a second expert model for advice before answering a risky or uncertain question.",
        "parameters": {"type": "object", "properties": {"question": {"type": "string"}}},
    }],
}))
')" \
  -o "$OUTPUT_DIR/turn1_response.json" -w "HTTP %{http_code}\n"

RESPONSE_ID=$(python3 -c "import json; print(json.load(open('$OUTPUT_DIR/turn1_response.json'))['id'])")
echo "turn 1 response id: $RESPONSE_ID"

echo "--- turn 2: previous_response_id only — resends nothing from turn 1 ---"
curl -s http://127.0.0.1:"$GATEWAY_PORT"/v1/responses \
  -H 'content-type: application/json' \
  -d "$(RESPONSE_ID="$RESPONSE_ID" python3 -c '
import json, os
print(json.dumps({
    "model": os.environ["EXECUTOR_MODEL"],
    "store": True,
    "previous_response_id": os.environ["RESPONSE_ID"],
    "input": os.environ["FOLLOWUP_PROMPT"],
}))
')" \
  -o "$OUTPUT_DIR/turn2_response.json" -w "HTTP %{http_code}\n"

echo
echo "=== verification ==="
python3 - "$OUTPUT_DIR/trace.log" "$OUTPUT_DIR/turn2_response.json" <<'PYEOF'
import json
import sys

trace_path, turn2_path = sys.argv[1], sys.argv[2]
with open(trace_path) as f:
    entries = [json.loads(line) for line in f]
advisor_entries = [e for e in entries if e["label"] == "advisor"]
if not advisor_entries:
    print("FAIL: no advisor backend call was captured in the trace")
    sys.exit(1)
advisor_text = advisor_entries[-1]["response"]["body"]["choices"][0]["message"]["content"]

turn2 = json.load(open(turn2_path))
turn2_text = "".join(
    part.get("text", "") for item in turn2.get("output", []) for part in item.get("content", [])
)

if advisor_text.strip() in turn2_text:
    print("PASS: the advisor's exact wording from turn 1 appears verbatim in turn 2's answer,")
    print("      even though turn 2 only carried previous_response_id and a new question.")
else:
    print("FAIL: the advisor's wording from turn 1 does not appear in turn 2's answer.")
    print("advisor said:", advisor_text)
    print("turn 2 answer:", turn2_text)
    sys.exit(1)
PYEOF

echo
echo "trace:      $OUTPUT_DIR/trace.log"
echo "turn 1:     $OUTPUT_DIR/turn1_response.json"
echo "turn 2:     $OUTPUT_DIR/turn2_response.json"
echo "gateway:    $OUTPUT_DIR/gateway.yaml"
echo "server log: $OUTPUT_DIR/server.log"
