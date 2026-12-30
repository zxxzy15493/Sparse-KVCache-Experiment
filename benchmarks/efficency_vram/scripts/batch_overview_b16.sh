#!/usr/bin/env bash
# Overview for 19 methods on both models at batch size 16, with one measured round.
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$SCRIPT_DIR/common.sh"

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
  pqcache
  quest
  retroinfer
  sparq
  xattention
  clusterkv
  magicpig
)

BATCH_SIZES=(16)
INPUT_LENGTHS=(4096 8192 16384 32768 49152 65536)
WARMUP=0
MEASURED_ROUNDS=1
EXPERIMENT="batch_overview_b16"

run_benchmark "$@"
