#!/usr/bin/env bash
# Step 5: prove the SFT -> GRPO -> eval pipeline end to end on a 2-GPU box with a small model and
# LoRA, before any 8B spend. Every stage has a gate; a failed gate stops the script.
#
#   MODEL=Qwen/Qwen3-4B bash scripts/run_step5_pipeline_check.sh
#
# Needs 2 GPUs (80 GB class): prime-rl's rl entrypoint puts the trainer and the vLLM rollout
# server on separate GPUs (deployment num_train_gpus=1 + num_infer_gpus=1). Expected on 2xH100:
# base eval ~5 min, SFT 40 steps ~10 min, GRPO 20 steps ~45 min, evals ~15 min: ~1.5 h wall,
# ~3 GPU-h.
# Known soft spots (verified by --dry-run, not by a run): CLI flag spellings, the metrics file
# path read by gate_reward_curve.py, and LoRA init-from of a PEFT adapter.
# Requires: prime-rl checked out and `uv sync`'d next to this repo (PRIME_RL=../prime-rl),
# this repo `pip install -e .` into the same environment, data/sft_reasoning.jsonl present.
set -euo pipefail
cd "$(dirname "$0")/.."
PRIME_RL=${PRIME_RL:-../prime-rl}
MODEL=${MODEL:-Qwen/Qwen3-4B}
RUN=${RUN:-step5}

echo "== gate 0: code + configs"
python -m pytest -q tests
python -m ops_agent.oracle --seeds 120

echo "== gate 1: datasets"
python scripts/make_sft_dataset.py data/sft_reasoning.jsonl data/hf/sft_reasoning
python scripts/make_sft_dataset.py data/sft_json_only.jsonl data/hf/sft_json_only
python scripts/gate.py teacher data/sft_reasoning.jsonl --min-per-family 100 --min-total 600

echo "== gate 2: config dry-run (resolves + validates, no GPU)"
(cd "$PRIME_RL" && uv run sft @ "$OLDPWD/configs/sft.toml" --model.name "$MODEL" --max-steps 40 --dry-run)
(cd "$PRIME_RL" && uv run rl  @ "$OLDPWD/configs/rl.toml"  --model.name "$MODEL" --max-steps 20 --dry-run)

echo "== stage A: base-model eval on 120 held-out (the number SFT must beat)"
vllm serve "$MODEL" --served-model-name base --port 8000 --enable-prefix-caching --max-model-len 8192 > /tmp/vllm_base.log 2>&1 &
python scripts/wait_for_port.py 8000
OPENAI_BASE_URL=http://localhost:8000/v1 OPENAI_API_KEY=x python scripts/eval.py --model base --split heldout --n 120 --tag "${RUN}_base" --transport openai
pkill -f "vllm serve" || true; sleep 10
python scripts/gate.py eval "results/${RUN}_base_summary.json" --min-success 0.0 --max-success 0.95

echo "== stage B: SFT (LoRA, 40 steps)"
(cd "$PRIME_RL" && uv run sft @ "$OLDPWD/configs/sft.toml" --model.name "$MODEL" --max-steps 40 \
    --output-dir "$OLDPWD/runs/${RUN}_sft" --monitors.wandb.name "${RUN}-sft")
python scripts/gate_ckpt.py "runs/${RUN}_sft" --require-step 40
SFT_STEP=$(find "runs/${RUN}_sft" -type d -name step_40 | head -1)
(cd "$PRIME_RL" && uv run python tools/convert_dcp_to_bf16.py "$OLDPWD/$SFT_STEP")   # LoRA run -> PEFT adapter in step_40/weights

echo "== stage C: SFT eval (LoRA adapter on the base)"
vllm serve "$MODEL" --served-model-name base --port 8000 --enable-prefix-caching --max-model-len 8192 \
    --enable-lora --max-lora-rank 64 --lora-modules "sft=$SFT_STEP/weights" > /tmp/vllm_sft.log 2>&1 &
python scripts/wait_for_port.py 8000
OPENAI_BASE_URL=http://localhost:8000/v1 OPENAI_API_KEY=x python scripts/eval.py --model sft --split heldout --n 120 --tag "${RUN}_sft" --transport openai
pkill -f "vllm serve" || true; sleep 10
python scripts/gate.py eval "results/${RUN}_sft_summary.json" --min-success 0.05 --max-success 1.0
python scripts/gate_compare.py "results/${RUN}_base_summary.json" "results/${RUN}_sft_summary.json" --min-gain 0.05

echo "== stage D: GRPO 20 steps from the SFT adapter (reward must move)"
(cd "$PRIME_RL" && uv run rl @ "$OLDPWD/configs/rl.toml" --model.name "$MODEL" --tokenizer.name "$MODEL" \
    --trainer.model.lora.init-from "$OLDPWD/$SFT_STEP/weights" \
    --max-steps 20 --orchestrator.batch-size 64 --orchestrator.train.group-size 8 \
    --output-dir "$OLDPWD/runs/${RUN}_rl" --monitors.wandb.name "${RUN}-rl")
python scripts/gate_ckpt.py "runs/${RUN}_rl" --require-step 20
RL_STEP=$(find "runs/${RUN}_rl" -type d -name step_20 | head -1)
python scripts/gate_reward_curve.py "runs/${RUN}_rl" --min-steps 20 --no-nan --max-drop 0.15

echo "== stage E: RL eval"
(cd "$PRIME_RL" && uv run python tools/convert_dcp_to_bf16.py "$OLDPWD/$RL_STEP")
vllm serve "$MODEL" --served-model-name base --port 8000 --enable-prefix-caching --max-model-len 8192 \
    --enable-lora --max-lora-rank 64 --lora-modules "rl=$RL_STEP/weights" > /tmp/vllm_rl.log 2>&1 &
python scripts/wait_for_port.py 8000
OPENAI_BASE_URL=http://localhost:8000/v1 OPENAI_API_KEY=x python scripts/eval.py --model rl --split heldout --n 120 --tag "${RUN}_rl" --transport openai
pkill -f "vllm serve" || true; sleep 10
python scripts/gate.py eval "results/${RUN}_rl_summary.json" --min-success 0.05 --max-success 1.0

echo "== commit"
find . -maxdepth 1 -name '*:*' | grep -q . && { echo "stray ':' file"; exit 1; }
git checkout -B "results/${RUN}"
git add -f "results/${RUN}_"*.json "results/${RUN}_"*.jsonl
git -c user.name="${GIT_USER:-sugar}" -c user.email="${GIT_EMAIL:-shugelei25@gmail.com}" \
  commit -qm "step 5 pipeline check: base / sft / rl evals ($MODEL + LoRA)" || true
git push -u origin "results/${RUN}"
echo "step 5 done. Pass = every gate above printed OK and sft > base by >= 0.05 on 120 held-out."
