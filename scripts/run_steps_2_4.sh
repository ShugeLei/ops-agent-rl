#!/usr/bin/env bash
# Steps 2–4 of the plan with hard gates between steps. Runnable on any machine with
# Python 3.11+ and an Anthropic key in .env.
#
#   bash scripts/run_steps_2_4.sh                      # Haiku only (~$6)
#   SONNET_BASELINE=1 bash scripts/run_steps_2_4.sh    # + 200-ticket Sonnet baseline (~$10 more)
#
# Each step is followed by `scripts/gate.py`; a failed gate stops the script before the
# next step spends money. Results are committed to a branch and pushed.
set -euo pipefail
cd "$(dirname "$0")/.."

CHEAP=${CHEAP_MODEL:-claude-haiku-5-5}
STRONG=${STRONG_MODEL:-claude-sonnet-5-5}
WORKERS=${WORKERS:-8}
N_TEACHER=${N_TEACHER:-2000}
BRANCH=${BRANCH:-results/steps-2-4}

echo "== step 2: smoke (30 tickets, $CHEAP)"
python scripts/eval.py --model "$CHEAP" --split smoke --tag smoke_haiku --workers "$WORKERS"
python scripts/gate.py eval results/smoke_haiku_summary.json --min-success 0.03 --max-success 1.0 --max-parse-error 0.25
python scripts/gate.py sample results/smoke_haiku.jsonl --n 5

echo "== step 3: baseline (200 held-out, $CHEAP)"
python scripts/eval.py --model "$CHEAP" --split heldout --n 200 --tag baseline_haiku --workers "$WORKERS"
python scripts/gate.py eval results/baseline_haiku_summary.json --min-success 0.03 --max-success 0.97
if [[ "${SONNET_BASELINE:-0}" == "1" ]]; then
  echo "== step 3b: baseline (200 held-out, $STRONG)"
  python scripts/eval.py --model "$STRONG" --split heldout --n 200 --tag baseline_sonnet --workers "$WORKERS"
  python scripts/gate.py eval results/baseline_sonnet_summary.json --min-success 0.05 --max-success 0.95
fi

echo "== step 4: teacher traces ($N_TEACHER train tickets, $CHEAP, keep reward == 1.0)"
python scripts/gen_teacher_traces.py --model "$CHEAP" --n "$N_TEACHER" --out data/sft.jsonl --workers "$WORKERS"
python scripts/gate.py teacher data/sft.jsonl --min-per-family 100 --min-total 600

echo "== commit results"
git checkout -B "$BRANCH"
git add -f results/*.json results/*.jsonl data/sft.jsonl data/sft_rejects.jsonl
git -c user.name="${GIT_USER:-sugar}" -c user.email="${GIT_EMAIL:-shugelei25@gmail.com}" \
  commit -qm "Steps 2-4 results: smoke, baselines, teacher traces ($CHEAP${SONNET_BASELINE:+ + $STRONG baseline})" || echo "nothing new to commit"
git push -u origin "$BRANCH"
echo "done: results on branch $BRANCH"
