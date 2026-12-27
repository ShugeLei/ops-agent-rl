#!/usr/bin/env bash
# Environment v2.1 re-baseline (plan step 3 redo) followed by step 4, with hard gates.
#
#   bash scripts/run_v2_baseline.sh              # smoke + Haiku 200 + Sonnet 200 + teacher traces
#   TEACHER=0 bash scripts/run_v2_baseline.sh    # stop after the baselines
#
# Gates: smoke must solve something and parse; both baselines must land strictly inside
# (0.05, 0.95) full_success — the v1 environment failed this with Sonnet at 0.99. Teacher
# traces run only if the Sonnet gate passed. A failed gate stops the script before the
# next step spends money. Results are committed on branch results/v2.1-baseline.
set -euo pipefail
cd "$(dirname "$0")/.."

CHEAP=${CHEAP_MODEL:-claude-haiku-5-5}
STRONG=${STRONG_MODEL:-claude-sonnet-5-5}
WORKERS=${WORKERS:-8}
N_TEACHER=${N_TEACHER:-2000}
BRANCH=${BRANCH:-results/v2.1-baseline}

echo "== gate 0: code"
python -m pytest -q tests
python -m ops_agent.oracle --seeds 120

echo "== smoke (30 tickets, $CHEAP)"
python scripts/eval.py --model "$CHEAP" --split smoke --tag v21_smoke_haiku --workers "$WORKERS"
python scripts/gate.py eval results/v21_smoke_haiku_summary.json --min-success 0.03 --max-success 1.0 --max-parse-error 0.25
python scripts/gate.py sample results/v21_smoke_haiku.jsonl --n 5

echo "== baseline (200 held-out, $CHEAP)"
python scripts/eval.py --model "$CHEAP" --split heldout --n 200 --tag v21_baseline_haiku --workers "$WORKERS"
python scripts/gate.py eval results/v21_baseline_haiku_summary.json --min-success 0.05 --max-success 0.95

echo "== baseline (200 held-out, $STRONG)"
python scripts/eval.py --model "$STRONG" --split heldout --n 200 --tag v21_baseline_sonnet --workers "$WORKERS"
python scripts/gate.py eval results/v21_baseline_sonnet_summary.json --min-success 0.05 --max-success 0.95

if [[ "${TEACHER:-1}" == "1" ]]; then
  echo "== step 4: teacher traces ($N_TEACHER train tickets, $CHEAP, keep reward == 1.0)"
  python scripts/gen_teacher_traces.py --model "$CHEAP" --n "$N_TEACHER" --out data/sft.jsonl --workers "$WORKERS"
  python scripts/gate.py teacher data/sft.jsonl --min-per-family 100 --min-total 600
fi

echo "== commit results"
find . -maxdepth 1 -name '*:*' | grep -q . && { echo "refusing to commit: stray ':' file in repo root"; exit 1; }
git checkout -B "$BRANCH"
git add -f results/v21_*.json results/v21_*.jsonl
[[ -f data/sft.jsonl ]] && git add -f data/sft.jsonl data/sft_rejects.jsonl || true
git -c user.name="${GIT_USER:-sugar}" -c user.email="${GIT_EMAIL:-shugelei25@gmail.com}" \
  commit -qm "v2.1 baselines ($CHEAP, $STRONG)$([[ "${TEACHER:-1}" == "1" ]] && echo " + teacher traces")" || echo "nothing new to commit"
git push -u origin "$BRANCH"
echo "done: results on branch $BRANCH"
