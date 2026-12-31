#!/usr/bin/env bash
# Untrained open-model baseline on a Mac (Apple Silicon) through Ollama, no cloud, no cost.
# One command does everything: installs nothing system-wide except what Ollama itself needs,
# pulls the model, builds a variant with a 16k context (Ollama's default context is too short
# for our prompts + tool outputs), starts the server if needed, runs the eval with Qwen3's
# "/no_think" switch (the OpenAI-compatible endpoint has no thinking parameter), and gates.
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

echo "== pull $MODEL and build $LOCAL_NAME with num_ctx=$CTX"
ollama pull "$MODEL"
printf 'FROM %s\nPARAMETER num_ctx %s\nPARAMETER temperature 0\n' "$MODEL" "$CTX" > /tmp/Modelfile.ops
ollama create "$LOCAL_NAME" -f /tmp/Modelfile.ops
ollama show "$LOCAL_NAME" | grep -i -E "context|num_ctx" || true

echo "== gate 1: the endpoint answers and /no_think takes effect (no <think> content, no reasoning field)"
$PY - "$LOCAL_NAME" <<'PY'
import json, sys, urllib.request
model = sys.argv[1]
body = {"model": model, "messages": [{"role": "system", "content": "Reply with one JSON object only. /no_think"},
                                     {"role": "user", "content": 'Reply {"final": "ok"}'}],
        "max_tokens": 200, "temperature": 0}
req = urllib.request.Request("http://localhost:11434/v1/chat/completions", data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json", "Authorization": "Bearer ollama"})
r = json.load(urllib.request.urlopen(req, timeout=600))
msg = r["choices"][0]["message"]
print("reply:", repr(msg.get("content"))[:200], "| usage:", r.get("usage"))
assert "<think>" not in (msg.get("content") or ""), "thinking leaked into content"
assert r["usage"]["completion_tokens"] < 150, "reply used too many tokens: thinking is probably still on"
print("GATE OK")
PY

echo "== eval: $N held-out tickets, $LOCAL_NAME, $WORKERS workers"
export OPENAI_BASE_URL=http://localhost:11434/v1 OPENAI_API_KEY=ollama
$PY scripts/eval.py --model "$LOCAL_NAME" --split heldout --n "$N" --tag "$TAG" --workers "$WORKERS" --no-think --transport openai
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
