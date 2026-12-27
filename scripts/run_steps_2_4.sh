#!/usr/bin/env bash
# Steps 2–4 of the plan, runnable on any machine with Python 3.11+ and an Anthropic key.
#
#   git clone https://github.com/ShugeLei/ops-agent-rl && cd ops-agent-rl
#   python3 -m venv .venv && source .venv/bin/activate
#   pip install -e ".[dev]"
#   echo 'ANTHROPIC_API_KEY=sk-ant-...' > .env
#   bash scripts/run_steps_2_4.sh            # Haiku only (~$6)
#   SONNET_BASELINE=1 bash scripts/run_steps_2_4.sh   # also the 200-ticket Sonnet baseline (~+$10)
#
# Results are committed to a branch and pushed, so analysis can continue from GitHub.
set -euo pipefail
cd "$(dirname "$0")/.."

CHEAP=${CHEAP_MODEL:-claude-haiku-5-5}
STRONG=${STRONG_MODEL:-claude-sonnet-5-5}
WORKERS=${WORKERS:-8}
N_TEACHER=${N_TEACHER:-2000}
BRANCH=${BRANCH:-results/steps-2-4}

echo "== step 2: smoke (30 tickets, $CHEAP)"
python scripts/eval.py --model "$CHEAP" --split smoke --tag smoke_haiku --workers "$WORKERS"

echo "== step 3: baseline (200 held-out, $CHEAP)"
python scripts/eval.py --model "$CHEAP" --split heldout --n 200 --tag baseline_haiku --workers "$WORKERS"
if [[ "${SONNET_BASELINE:-0}" == "1" ]]; then
  echo "== step 3b: baseline (200 held-out, $STRONG)"
  python scripts/eval.py --model "$STRONG" --split heldout --n 200 --tag baseline_sonnet --workers "$WORKERS"
fi

echo "== step 4: teacher traces ($N_TEACHER train tickets, $CHEAP, keep reward == 1.0)"
python scripts/gen_teacher_traces.py --model "$CHEAP" --n "$N_TEACHER" --out data/sft.jsonl --workers "$WORKERS"

echo "== commit results"
git checkout -B "$BRANCH"
git add -f results/*.json results/*.jsonl data/sft.jsonl data/sft_rejects.jsonl
git -c user.name="${GIT_USER:-sugar}" -c user.email="${GIT_EMAIL:-shugelei25@gmail.com}" \
  commit -qm "Steps 2-4 results: smoke, baselines, teacher traces ($CHEAP)" || echo "nothing new to commit"
git push -u origin "$BRANCH"
echo "done: results on branch $BRANCH"
