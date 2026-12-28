#!/usr/bin/env bash
# v2.1 step 4 with thinking off: Haiku smoke -> Haiku baseline (redo; the earlier 0.785 was
# depressed by thinking eating max_tokens) -> clean teacher traces -> top-up the two
# hardest families -> teacher gate. Sonnet's baseline (0.825) is not re-run. ~$8.
set -euo pipefail
cd "$(dirname "$0")/.."
CHEAP=${CHEAP_MODEL:-claude-haiku-5-5}
WORKERS=${WORKERS:-8}
BRANCH=${BRANCH:-results/v2.1-teacher}

echo "== gate 0: code"
python -m pytest -q tests
python -m ops_agent.oracle --seeds 120

echo "== smoke (30, $CHEAP, thinking off)"
python scripts/eval.py --model "$CHEAP" --split smoke --tag v21t_smoke_haiku --workers "$WORKERS"
python scripts/gate.py eval results/v21t_smoke_haiku_summary.json --min-success 0.03 --max-success 1.0 --max-parse-error 0.15
python - <<'PY'
import json, sys
o = json.load(open("results/v21t_smoke_haiku_summary.json"))["overall"]
print("empty_or_short_replies:", o.get("empty_or_short_replies"), "thinking_blocks:", o.get("thinking_blocks"), "finish_reasons:", o.get("finish_reasons"))
if o.get("thinking_blocks", 0) > 0 or (o.get("finish_reasons", {}).get("max_tokens", 0) + o.get("finish_reasons", {}).get("length", 0)) > 2:
    sys.exit("GATE FAILED: thinking still on or replies still hitting max_tokens")
print("GATE OK (thinking off)")
PY

echo "== baseline (200 held-out, $CHEAP)"
python scripts/eval.py --model "$CHEAP" --split heldout --n 200 --tag v21t_baseline_haiku --workers "$WORKERS"
python scripts/gate.py eval results/v21t_baseline_haiku_summary.json --min-success 0.05 --max-success 0.95

echo "== teacher traces (2000 train tickets, clean only)"
python scripts/gen_teacher_traces.py --model "$CHEAP" --n 2000 --start 0 --out data/sft.jsonl --workers "$WORKERS"
echo "== top-up: lumper and detention, 400 tickets each (seeds 2000-2799)"
python scripts/gen_teacher_traces.py --model "$CHEAP" --family lumper --n 400 --start 2000 --out data/sft.jsonl --workers "$WORKERS" --append
python scripts/gen_teacher_traces.py --model "$CHEAP" --family detention --n 400 --start 2400 --out data/sft.jsonl --workers "$WORKERS" --append
python scripts/gate.py teacher data/sft.jsonl --min-per-family 100 --min-total 600
python scripts/filter_sft.py data/sft.jsonl --out /tmp/sft_check.jsonl   # must report 0 dropped

echo "== commit results"
find . -maxdepth 1 -name '*:*' | grep -q . && { echo "refusing to commit: stray ':' file in repo root"; exit 1; }
git checkout -B "$BRANCH"
git add -f results/v21t_*.json results/v21t_*.jsonl data/sft.jsonl data/sft_rejects.jsonl
git -c user.name="${GIT_USER:-sugar}" -c user.email="${GIT_EMAIL:-shugelei25@gmail.com}" \
  commit -qm "v2.1 Haiku baseline (thinking off) + clean teacher traces with lumper/detention top-up" || echo "nothing new to commit"
git push -u origin "$BRANCH"
echo "done: results on branch $BRANCH"
