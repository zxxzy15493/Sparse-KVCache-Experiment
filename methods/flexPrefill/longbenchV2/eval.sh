#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname -- "${BASH_SOURCE[0]}")"

python eval.py \
  --input res/Qwen2.5-7B-Instruct-1M_cot_50k.jsonl \
  --output res/Qwen2.5-7B-Instruct-1M_cot_50k_eval.jsonl
