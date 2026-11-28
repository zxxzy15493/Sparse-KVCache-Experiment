#!/usr/bin/env bash
# Qwen3-32B，18 个方法，batch=1，全长度 overview。
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/common.sh"

MODELS=(qwen3-32b)

METHODS=(
  full_attention
  h2o
  keyformer
  snapkv
  streaming
  pyramidkv
  headkv
  adakv
  cakekv
  duo-attention
  flexprefill
  minference
  quest
  retroinfer
  sparq
  xattention
  clusterkv
  pqcache
  magicpig
)

BATCH_SIZES=(1)
# INPUT_LENGTHS=(4096 8192 16384 32768 49152 65536)
INPUT_LENGTHS=(81920 98304 114688 131072)
WARMUP=1
MEASURED_ROUNDS=2
EXPERIMENT="qwen3_1127"

run_benchmark "$@"
