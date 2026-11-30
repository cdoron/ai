# ConsultAdvisor live verification

Runs the `openai_consult_advisor` round trip against two real inference
backends and proves, from the real wire traffic, the property that
distinguishes it from the Anthropic Messages `consult_advisor` filter: the
advisor's answer survives into a **separate, later** request via
`previous_response_id`, reconstructed entirely by Praxis, even though the
client never sees it and never resends it.

This is a manual verification tool, not part of CI. The deterministic,
credential-free test coverage lives in
[`tests/integration/tests/suite/examples/openai_consult_advisor.rs`](../../tests/integration/tests/suite/examples/openai_consult_advisor.rs)
and
[`tests/integration/sdk/openai/test_openai_consult_advisor.py`](../../tests/integration/sdk/openai/test_openai_consult_advisor.py).
Reach for the scripts below when you specifically need to see real models'
real wire traffic, for example after changing how the fold-back is built.

The scripts live in
[`scripts/consult-advisor-live-verification/`](../../scripts/consult-advisor-live-verification/)
(not under `docs/`, which is markdown-only).

## What it does

1. Starts two `logging_proxy.py` instances — plain-HTTP-in, HTTPS-out
   forwarding proxies that log every request/response (headers + body,
   credentials redacted) to one trace file, then relay the real response
   back unchanged.
2. Generates a gateway config from `gateway.yaml.tmpl` that routes the
   executor and advisor legs through those two proxies.
3. Starts the gateway and sends two `POST /v1/responses` requests: turn 1
   asks the executor to consult the advisor; turn 2 carries only
   `previous_response_id` and a brand-new question, deliberately resending
   nothing from turn 1.
4. Checks that the advisor's exact wording from turn 1's trace entry
   appears in turn 2's client-visible answer, and reports PASS/FAIL.
5. Tears down the gateway and both proxies on exit (success or failure).

## Prerequisites

```console
cargo build -p praxis-ai-proxy --features full,openai-responses,store-sqlite
```

Two OpenAI Chat Completions-compatible inference backends you are
authorized to call, each reachable over HTTPS: one to play the executor,
one to play the advisor. They can be the same backend with two different
models.

## Credentials

Set these in your own shell; this tool never writes a credential to disk
or to the trace file (`logging_proxy.py` redacts `Authorization`,
`x-api-key`, `api-key`, and `rits_api_key` headers before logging).

```console
export EXECUTOR_HOST=api.example.com
export EXECUTOR_MODEL='the exact model id your backend serves'
export EXECUTOR_API_KEY='...'
export ADVISOR_HOST=api.example.com
export ADVISOR_MODEL='the exact model id your backend serves'
export ADVISOR_API_KEY='...'
```

If you are not sure of the exact model id a backend serves, check its own
`/v1/models` endpoint first — a wrong model name is rejected by the
backend itself (a `404`), not by Praxis, and will otherwise pollute the
trace with retries before the real round trip. `run.sh` does not probe
this for you, since discovering model ids is backend-specific.

Optional overrides (defaults shown), only needed for a backend that is not
reachable at `<host>:443/v1/chat/completions` with a plain `Bearer` token:

```console
export EXECUTOR_PORT=443
export EXECUTOR_BACKEND_PATH=/v1/chat/completions
export EXECUTOR_AUTH_HEADER=Authorization
export EXECUTOR_AUTH_PREFIX='Bearer '
# ... and the matching ADVISOR_* variables
export GATEWAY_PORT=18096
export EXECUTOR_LOGPROXY_PORT=18201
export ADVISOR_LOGPROXY_PORT=18202
export OUTPUT_DIR=/tmp/consult-advisor-live   # defaults to a fresh mktemp -d
export CLIENT_PROMPT='...'                    # the turn 1 user message
export FOLLOWUP_PROMPT='...'                  # the turn 2 user message
```

A backend that expects the raw key in a custom header, with no prefix
(for example `-H "X-Backend-Key: $KEY"`), needs
`EXECUTOR_AUTH_HEADER=X-Backend-Key` and an explicitly empty
`EXECUTOR_AUTH_PREFIX=""` — set, not merely unset, since an unset variable
still falls back to `Bearer `.

## Run

```console
./scripts/consult-advisor-live-verification/run.sh
```

## Output

Everything lands in `$OUTPUT_DIR` (printed at the end of the run):

- `trace.log` — one JSON object per real HTTP exchange (both legs),
  credentials redacted
- `turn1_response.json` / `turn2_response.json` — exactly what the client
  received each turn
- `gateway.yaml` — the generated config actually used
- `server.log` — the gateway's own process log

## Cleanup

`run.sh` kills the gateway and both logging proxies on exit via a trap.
Delete `$OUTPUT_DIR` yourself afterward; it contains the SQLite response
store and both turns' bodies, which may carry sensitive content depending
on what you asked.
