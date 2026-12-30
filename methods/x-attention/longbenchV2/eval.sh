#!/usr/bin/env bash
set -euo pipefail

# Evaluate Qwen XAttention results
cd "$(dirname -- "${BASH_SOURCE[0]}")"

python eval.py \
  --input res/Qwen2.5-7B-Instruct-1M_xattn_s16_cot.jsonl \
  --output res/Qwen2.5-7B-Instruct-1M_xattn_s16_cot_eval.jsonl

# Evaluate Llama XAttention results (uncomment to use)
# python eval.py \
#   --input res/Llama-3.1-8B-Instruct_xattn_s16.jsonl \
#   --output res/Llama-3.1-8B-Instruct_xattn_s16_eval.jsonl
