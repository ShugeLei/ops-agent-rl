#!/usr/bin/env bash
# A/B the Anthropic OpenAI-compatible endpoint against the native Messages API on the
# 30-ticket smoke split, to find out whether Haiku's empty/truncated replies come from the
# model or from the compat layer. Costs about $0.15. Needs `pip install anthropic`.
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL=${CHEAP_MODEL:-claude-haiku-5-5}
python -c "import anthropic" 2>/dev/null || pip install -q anthropic
python scripts/eval.py --model "$MODEL" --split smoke --tag ab_compat --transport openai --workers 8
python scripts/eval.py --model "$MODEL" --split smoke --tag ab_native --transport anthropic --workers 8
python - <<'PY'
import json
keys = ["full_success", "parse_error_rate", "parse_abort_rate", "empty_or_short_replies", "finish_reasons", "ended_by", "model_calls_per_ticket"]
for tag in ("ab_compat", "ab_native"):
    o = json.load(open(f"results/{tag}_summary.json"))["overall"]
    print(tag, {k: o.get(k) for k in keys})
PY
echo "Finding (2026-12-27): both transports showed the same empty/truncated replies; the raw native responses held thinking blocks that consumed max_tokens. Fix: thinking disabled on the native path (now the default for claude-* models)."
