#!/usr/bin/env bash
# Untrained open-model baseline on a Mac (Apple Silicon) through Ollama, no cloud, no cost.
# One command does everything: installs nothing system-wide except what Ollama itself needs,
# pulls the model, starts the server if needed, and runs the eval through Ollama's NATIVE
# /api/chat with think=false and num_ctx=16384 per request (the OpenAI-compatible /v1 endpoint
# has no thinking parameter and ignores the context length: Qwen3 kept thinking behind
# "/no_think" there, 179 tokens for a 7-token reply), then gates.
#
#   bash scripts/run_local_baseline.sh                  # qwen3:4b, 30 held-out tickets
#   N=120 bash scripts/run_local_baseline.sh            # full 120
#   MODEL=qwen3:8b N=30 bash scripts/run_local_baseline.sh
#
# Expect on an M1 16 GB: 4B ~2-4 min per ticket (30 tickets ~1.5 h), 8B about twice that.
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL=${MODEL:-qwen3:4b}
N=${N:-30}
CTX=${CTX:-16384}
WORKERS=${WORKERS:-2}
LOCAL_NAME="${MODEL//[:\/]/-}-ops"           # qwen3:4b -> qwen3-4b-ops
# macOS has python3 but often no `python`; prefer a repo venv if there is one.
[[ -f .venv/bin/activate ]] && source .venv/bin/activate
PY=${PYTHON:-$(command -v python3 || command -v python)}
$PY -c "import openai, pytest" 2>/dev/null || $PY -m pip install -q openai pytest python-dotenv
TAG=${TAG:-local_${LOCAL_NAME//-/_}_n${N}}

if ! command -v ollama >/dev/null 2>&1; then
  echo "Ollama is not installed. Install it from https://ollama.com/download (macOS app), open it once, then re-run."; exit 2
fi
if ! curl -s http://localhost:11434/api/tags >/dev/null 2>&1; then
  echo "== starting ollama serve in the background"
  (OLLAMA_NUM_PARALLEL=$WORKERS nohup ollama serve > /tmp/ollama.log 2>&1 &)
  for i in $(seq 1 30); do curl -s http://localhost:11434/api/tags >/dev/null 2>&1 && break; sleep 1; done
fi
echo "== gate 0: code"
$PY -m pytest -q tests
$PY -m ops_agent.oracle --seeds 60

echo "== pull $MODEL"
ollama pull "$MODEL"

echo "== gate 1: native /api/chat answers with thinking off and num_ctx=$CTX"
$PY - "$MODEL" "$CTX" <<'PY'
import json, sys, urllib.request
model, ctx = sys.argv[1], int(sys.argv[2])
body = {"model": model, "stream": False, "think": False, "options": {"num_ctx": ctx, "temperature": 0, "num_predict": 1024},
        "messages": [{"role": "system", "content": "Reply with one JSON object only."},
                     {"role": "user", "content": 'Reply {"final": "ok"}'}]}
req = urllib.request.Request("http://localhost:11434/api/chat", data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json"})
r = json.load(urllib.request.urlopen(req, timeout=600))
msg = r["message"]; content = msg.get("content") or ""
print("reply tail:", repr(content[-160:]), "| eval_count:", r.get("eval_count"), "| done_reason:", r.get("done_reason"),
      "| thinking field:", bool(msg.get("thinking")))
assert not msg.get("thinking") and "<think>" not in content, "thinking block present: thinking is still on"
assert r.get("done_reason") == "stop", "reply hit num_predict: the model never reached its answer"
assert '"final"' in content, "no JSON action in the reply"
# An untrained small model may ramble in prose before the JSON; the protocol tolerates that as
# long as the action comes last. We only print the token count here; the eval measures it.
print("GATE OK" + ("" if r.get("eval_count", 0) < 60 else f"  (verbose: {r.get('eval_count')} tokens for a 7-token answer; SFT is what fixes this)"))
PY

echo "== eval: $N held-out tickets, $MODEL via native Ollama API (think=false, num_ctx=$CTX), $WORKERS workers"
export OLLAMA_NUM_CTX=$CTX
$PY scripts/eval.py --model "$MODEL" --split heldout --n "$N" --tag "$TAG" --workers "$WORKERS" --transport ollama
$PY scripts/gate.py eval "results/${TAG}_summary.json" --min-success 0.0 --max-success 1.0 --max-parse-error 1.0 --max-error-rate 0.10
$PY - "results/${TAG}_summary.json" <<'PY'
import json, sys
o = json.load(open(sys.argv[1]))
ov = o["overall"]
print(f"\n{sys.argv[1]}: full_success={ov['full_success']} parse_abort_rate={ov.get('parse_abort_rate')} "
      f"ended_by={ov.get('ended_by')} finish_reasons={ov.get('finish_reasons')} tool_calls={ov.get('tool_calls')} p50_latency_s={ov.get('p50_latency_s')}")
print("by family:", {f: s["full_success"] for f, s in o["by_family"].items()})
PY
echo "done. Keep results/${TAG}_summary.json and results/${TAG}.jsonl; commit them with: git add -f results/${TAG}_*"
