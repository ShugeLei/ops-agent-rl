#!/usr/bin/env bash
# Serve the trained agent with native tool calling for eval / production.
#
#   bash configs/serve_vllm.sh checkpoints/ops-agent-8b-rl            # bf16
#   bash configs/serve_vllm.sh checkpoints/ops-agent-8b-rl-awq awq    # INT4 AWQ
#
# Then: python scripts/eval.py --model ops-agent-8b --tag rl
set -euo pipefail
MODEL=${1:?model path}
QUANT=${2:-}
EXTRA=()
if [[ -n "$QUANT" ]]; then EXTRA+=(--quantization "$QUANT"); fi

exec vllm serve "$MODEL" \
  --served-model-name ops-agent-8b \
  --port 8000 \
  --enable-auto-tool-choice --tool-call-parser hermes \
  --enable-prefix-caching \
  --max-model-len 8192 \
  --max-num-seqs 64 \
  --gpu-memory-utilization 0.9 \
  "${EXTRA[@]}"

# Quantize after training (AutoAWQ):
#   python -m awq.entry --model_path checkpoints/ops-agent-8b-rl --w_bit 4 --q_group_size 128 \
#       --calib_data data/sft.jsonl --dump_quant checkpoints/ops-agent-8b-rl-awq
