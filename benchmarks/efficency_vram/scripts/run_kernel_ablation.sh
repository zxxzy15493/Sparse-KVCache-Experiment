#!/usr/bin/env bash
# ── Kernel ablation: memory-management kernel vs pure-PyTorch fallback ──
# Loops over models × input lengths, same as batch_overview.sh.
# Covers: HeadKV, AdaKV, duo  (3 methods with custom kernel memory mgmt)
#
# Activate your Python environment first (python must be on PATH), then run:
#   CUDA_VISIBLE_DEVICES=0 bash run_kernel_ablation.sh
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
BASE=$(cd -- "$SCRIPT_DIR/../../../methods" && pwd)

# ── tunable parameters (from batch_overview.sh) ──
INPUT_LENGTHS=(4096 8192 16384 32768 49152 65536 81920 98304 114688 131072)

G=32          # decode tokens
BUDGET=1024
SAVE_ROOT="${OUTPUT_ROOT:-$SCRIPT_DIR/../output/kernel_ablation}"
IN="${IN:-$SCRIPT_DIR/../../myinput.txt}"
if [[ ! -r "$IN" ]]; then
  printf 'Input file is not readable: %s\n' "$IN" >&2
  exit 1
fi

# ── shared env ──
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false

echo "========================================"
echo "  KERNEL ABLATION  (mem-mgmt kernel vs pure torch)"
echo "  lengths= ${INPUT_LENGTHS[*]}"
echo "  gen=${G}  budget=${BUDGET}"
echo "========================================"

# Model identifiers for the method-specific runners.
declare -A M=(
  [llama_head]="meta-llama/Llama-3.1-8B-Instruct"
  [qwen_head]="Qwen/Qwen2.5-7B-Instruct"
  [llama_adakv]="meta-llama/Llama-3.1-8B-Instruct"
  [qwen_adakv]="Qwen/Qwen2.5-7B-Instruct"
  [llama_duo]="meta-llama/Llama-3.1-8B-Instruct"
  [qwen_duo]="Qwen/Qwen2.5-7B-Instruct"
  [llama_duo_attn]="$BASE/duo-attention/attn_patterns/Meta-Llama-3.1-8B-Instruct"
  [qwen_duo_attn]="$BASE/duo-attention/attn_patterns/Qwen2.5-7B-Instruct"
)

for MODEL in llama qwen; do
  echo ""
  echo "======== ${MODEL} ========"

  # ==========================================================================
  # 1. HeadKV — tiny_api_cuda (0) vs _update_flatten_view_fallback (1)
  #    ReasonSnapKVCluster requires --head_choice reason.
  # ==========================================================================
  echo ""
  echo "--- HeadKV  ${MODEL}  kernel=0 (CUDA ext) ---"
  for W in "${INPUT_LENGTHS[@]}"; do
    PYTHONPATH=$BASE/HeadKV HEADKV_PURE_TORCH_CACHE=0 \
      python "$BASE/HeadKV/experiments/efficiency/efficiency.py" \
      --model "${M[${MODEL}_head]}" --method ReasonKV --head_choice reason \
      --input_file "$IN" --input_max_token "$W" --max_new_tokens "$G" \
      --max_capacity_prompts "$BUDGET" \
      --attn_implementation flash_attention_2 \
      --save_dir "$SAVE_ROOT/${MODEL}/headkv_0_cuda"
  done

  echo ""
  echo "--- HeadKV  ${MODEL}  kernel=1 (torch fallback) ---"
  for W in "${INPUT_LENGTHS[@]}"; do
    PYTHONPATH=$BASE/HeadKV HEADKV_PURE_TORCH_CACHE=1 \
      python "$BASE/HeadKV/experiments/efficiency/efficiency.py" \
      --model "${M[${MODEL}_head]}" --method ReasonKV --head_choice reason \
      --input_file "$IN" --input_max_token "$W" --max_new_tokens "$G" \
      --max_capacity_prompts "$BUDGET" \
      --attn_implementation flash_attention_2 \
      --save_dir "$SAVE_ROOT/${MODEL}/headkv_1_torch"
  done

  # ==========================================================================
  # 2. AdaKV — tiny_api_cuda (0) vs _update_flatten_view_fallback (1)
  # ==========================================================================
  echo ""
  echo "--- AdaKV  ${MODEL}  kernel=0 (CUDA ext) ---"
  for W in "${INPUT_LENGTHS[@]}"; do
    PYTHONPATH=$BASE/Adakv ADAKV_PURE_TORCH_CACHE=0 \
      python "$BASE/Adakv/experiments/efficiency/efficiency.py" \
      --model "${M[${MODEL}_adakv]}" --method AdativeKV \
      --input_file "$IN" --input_max_token "$W" --max_new_tokens "$G" \
      --max_capacity_prompts "$BUDGET" \
      --attn_implementation flash_attention_2 \
      --save_dir "$SAVE_ROOT/${MODEL}/adakv_0_cuda"
  done

  echo ""
  echo "--- AdaKV  ${MODEL}  kernel=1 (torch fallback) ---"
  for W in "${INPUT_LENGTHS[@]}"; do
    PYTHONPATH=$BASE/Adakv ADAKV_PURE_TORCH_CACHE=1 \
      python "$BASE/Adakv/experiments/efficiency/efficiency.py" \
      --model "${M[${MODEL}_adakv]}" --method AdativeKV \
      --input_file "$IN" --input_max_token "$W" --max_new_tokens "$G" \
      --max_capacity_prompts "$BUDGET" \
      --attn_implementation flash_attention_2 \
      --save_dir "$SAVE_ROOT/${MODEL}/adakv_1_torch"
  done

  # ==========================================================================
  # 3. duo — dynamic cache (efficiency.py) vs static cache (benchmark_static.py)
  # ==========================================================================
  DUO_DIR=$BASE/duo-attention/eval/efficiency
  echo ""
  echo "--- duo  ${MODEL}  kernel=dynamic (standard cache) ---"
  for W in "${INPUT_LENGTHS[@]}"; do
    PYTHONPATH=$BASE/duo-attention \
      python "$DUO_DIR/efficiency.py" \
      --model "${M[${MODEL}_duo]}" --method duo_attn \
      --attn_load_dir "${M[${MODEL}_duo_attn]}" \
      --input_file "$IN" --input_max_token "$W" --max_new_tokens "$G" \
      --save_dir "$SAVE_ROOT/${MODEL}/duo_dynamic"
  done

  echo ""
  echo "--- duo  ${MODEL}  kernel=static (static cache) ---"
  for W in "${INPUT_LENGTHS[@]}"; do
    PYTHONPATH=$DUO_DIR:$BASE/duo-attention \
      python "$DUO_DIR/benchmark_static.py" \
      --model_name "${M[${MODEL}_duo]}" \
      --attn_load_dir "${M[${MODEL}_duo_attn]}" \
      --max_length $((W + G)) \
      --prefilling_chunk_size 4096 \
      --sparsity 0.5 \
      --output_dir "$SAVE_ROOT/${MODEL}/duo_static/input_$W"
  done
done

echo ""
echo "========================================"
echo "  KERNEL ABLATION DONE"
echo "  Comparison: mem-mgmt kernel vs pure-PyTorch fallback"
echo "    HeadKV   0→1   (tiny_api_cuda → _update_flatten_view_fallback)"
echo "    AdaKV    0→1   (tiny_api_cuda → _update_flatten_view_fallback)"
echo "    duo      dynamic→static  (standard cache → DuoAttentionStaticKVCache)"
echo "  Results: $SAVE_ROOT/"
echo "========================================"
