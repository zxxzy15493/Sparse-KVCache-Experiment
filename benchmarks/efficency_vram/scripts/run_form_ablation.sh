#!/usr/bin/env bash
# ── Form ablation: original (0) vs uniform padding (2) ──
# Loops over models × input lengths, same as batch_overview.sh.
# Covers: PyramidKV, CakeKV, HeadKV, AdaKV, duo  (5 methods)
#
# Activate your Python environment first (python must be on PATH), then run:
#   CUDA_VISIBLE_DEVICES=0 bash run_form_ablation.sh
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
BASE=$(cd -- "$SCRIPT_DIR/../../../methods" && pwd)

# ── tunable parameters (from batch_overview.sh) ──
INPUT_LENGTHS=(4096 8192 16384 32768 49152 65536 81920 98304 114688 131072)
G=32          # decode tokens
BUDGET=1024
SAVE_ROOT="${OUTPUT_ROOT:-$SCRIPT_DIR/../output/form_ablation}"
IN="${IN:-$SCRIPT_DIR/../../myinput.txt}"
if [[ ! -r "$IN" ]]; then
  printf 'Input file is not readable: %s\n' "$IN" >&2
  exit 1
fi

# ── shared env ──
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false

echo "========================================"
echo "  FORM ABLATION  (original vs uniform)"
echo "  lengths= ${INPUT_LENGTHS[*]}"
echo "  gen=${G}  budget=${BUDGET}"
echo "========================================"

# Model identifiers for the method-specific runners.
# Each method's efficiency harness may use a different --model format.
declare -A M=(
  [llama_cake]="llama3.1-8b-128k"
  [qwen_cake]="qwen2.5-7b-instruct"
  [llama_head]="meta-llama/Llama-3.1-8B-Instruct"
  [qwen_head]="Qwen/Qwen2.5-7B-Instruct"
  [llama_adakv]="meta-llama/Llama-3.1-8B-Instruct"
  [qwen_adakv]="Qwen/Qwen2.5-7B-Instruct"
  [llama_duo]="meta-llama/Llama-3.1-8B-Instruct"
  [qwen_duo]="Qwen/Qwen2.5-7B-Instruct"
  [llama_pyramid]="llama3.1-8b-128k"
  [qwen_pyramid]="qwen2.5-7b-instruct"
  [llama_duo_attn]="$BASE/duo-attention/attn_patterns/Meta-Llama-3.1-8B-Instruct"
  [qwen_duo_attn]="$BASE/duo-attention/attn_patterns/Qwen2.5-7B-Instruct"
)

for MODEL in llama qwen; do
  echo ""
  echo "======== ${MODEL} ========"

  # ==========================================================================
  # 1. PyramidKV — layer-level, eager matmul (0) vs flash_attn-global-max (2)
  # ==========================================================================
  echo ""
  echo "--- PyramidKV  ${MODEL}  form=0 (original) ---"
  for W in "${INPUT_LENGTHS[@]}"; do
    PYTHONPATH=$BASE/PyramidKV PYRAMIDKV_ATTN_FORM=0 \
      python "$BASE/PyramidKV/experiments/efficiency/efficiency.py" \
      --model "${M[${MODEL}_pyramid]}" --method pyramidkv \
      --input_file "$IN" --input_max_token "$W" --max_new_tokens "$G" \
      --max_capacity_prompts "$BUDGET" \
      --attn_implementation flash_attention_2 \
      --save_dir "$SAVE_ROOT/${MODEL}/pyramid_0_original"
  done

  echo ""
  echo "--- PyramidKV  ${MODEL}  form=2 (uniform) ---"
  for W in "${INPUT_LENGTHS[@]}"; do
    PYTHONPATH=$BASE/PyramidKV PYRAMIDKV_ATTN_FORM=2 \
      python "$BASE/PyramidKV/experiments/efficiency/efficiency.py" \
      --model "${M[${MODEL}_pyramid]}" --method pyramidkv \
      --input_file "$IN" --input_max_token "$W" --max_new_tokens "$G" \
      --max_capacity_prompts "$BUDGET" \
      --attn_implementation flash_attention_2 \
      --save_dir "$SAVE_ROOT/${MODEL}/pyramid_2_uniform"
  done

  # ==========================================================================
  # 2. CakeKV — layer-level, flash_attn (0) vs flash_attn-global-max (2)
  # ==========================================================================
  echo ""
  echo "--- CakeKV  ${MODEL}  form=0 (original) ---"
  for W in "${INPUT_LENGTHS[@]}"; do
    PYTHONPATH=$BASE/cakekv:$BASE CAKEKV_ATTN_FORM=0 \
      python "$BASE/cakekv/experiments/efficiency/efficiency.py" \
      --model "${M[${MODEL}_cake]}" \
      --input_file "$IN" --input_max_token "$W" --max_new_tokens "$G" \
      --cache_size "$BUDGET" \
      --save_dir "$SAVE_ROOT/${MODEL}/cake_0_original"
  done

  echo ""
  echo "--- CakeKV  ${MODEL}  form=2 (uniform) ---"
  for W in "${INPUT_LENGTHS[@]}"; do
    PYTHONPATH=$BASE/cakekv:$BASE CAKEKV_ATTN_FORM=2 \
      python "$BASE/cakekv/experiments/efficiency/efficiency.py" \
      --model "${M[${MODEL}_cake]}" \
      --input_file "$IN" --input_max_token "$W" --max_new_tokens "$G" \
      --cache_size "$BUDGET" \
      --save_dir "$SAVE_ROOT/${MODEL}/cake_2_uniform"
  done

  # ==========================================================================
  # 3. HeadKV — head-level, varlen-flash (0) vs SDPA-global-max (2)
  #    ReasonSnapKVCluster requires --head_choice reason.
  # ==========================================================================
  echo ""
  echo "--- HeadKV  ${MODEL}  form=0 (original) ---"
  for W in "${INPUT_LENGTHS[@]}"; do
    PYTHONPATH=$BASE/HeadKV HEADKV_ATTN_FORM=0 \
      python "$BASE/HeadKV/experiments/efficiency/efficiency.py" \
      --model "${M[${MODEL}_head]}" --method ReasonKV --head_choice reason \
      --input_file "$IN" --input_max_token "$W" --max_new_tokens "$G" \
      --max_capacity_prompts "$BUDGET" \
      --attn_implementation flash_attention_2 \
      --save_dir "$SAVE_ROOT/${MODEL}/headkv_0_original"
  done

  echo ""
  echo "--- HeadKV  ${MODEL}  form=2 (uniform) ---"
  for W in "${INPUT_LENGTHS[@]}"; do
    PYTHONPATH=$BASE/HeadKV HEADKV_ATTN_FORM=2 \
      python "$BASE/HeadKV/experiments/efficiency/efficiency.py" \
      --model "${M[${MODEL}_head]}" --method ReasonKV --head_choice reason \
      --input_file "$IN" --input_max_token "$W" --max_new_tokens "$G" \
      --max_capacity_prompts "$BUDGET" \
      --attn_implementation flash_attention_2 \
      --save_dir "$SAVE_ROOT/${MODEL}/headkv_2_uniform"
  done

  # ==========================================================================
  # 4. AdaKV — head-level, varlen-flash (0) vs SDPA-global-max (2)
  # ==========================================================================
  echo ""
  echo "--- AdaKV  ${MODEL}  form=0 (original) ---"
  for W in "${INPUT_LENGTHS[@]}"; do
    PYTHONPATH=$BASE/Adakv ADAKV_ATTN_FORM=0 \
      python "$BASE/Adakv/experiments/efficiency/efficiency.py" \
      --model "${M[${MODEL}_adakv]}" --method AdativeKV \
      --input_file "$IN" --input_max_token "$W" --max_new_tokens "$G" \
      --max_capacity_prompts "$BUDGET" \
      --attn_implementation flash_attention_2 \
      --save_dir "$SAVE_ROOT/${MODEL}/adakv_0_original"
  done

  echo ""
  echo "--- AdaKV  ${MODEL}  form=2 (uniform) ---"
  for W in "${INPUT_LENGTHS[@]}"; do
    PYTHONPATH=$BASE/Adakv ADAKV_ATTN_FORM=2 \
      python "$BASE/Adakv/experiments/efficiency/efficiency.py" \
      --model "${M[${MODEL}_adakv]}" --method AdativeKV \
      --input_file "$IN" --input_max_token "$W" --max_new_tokens "$G" \
      --max_capacity_prompts "$BUDGET" \
      --attn_implementation flash_attention_2 \
      --save_dir "$SAVE_ROOT/${MODEL}/adakv_2_uniform"
  done

  # ==========================================================================
  # 5. duo — head-level, flash_attn-nonuniform (0) vs SDPA-uniform (2)
  # ==========================================================================
  echo ""
  echo "--- duo  ${MODEL}  form=0 (original) ---"
  for W in "${INPUT_LENGTHS[@]}"; do
    PYTHONPATH=$BASE/duo-attention DUO_ATTN_FORM=0 \
      python "$BASE/duo-attention/eval/efficiency/efficiency.py" \
      --model "${M[${MODEL}_duo]}" --method duo_attn \
      --attn_load_dir "${M[${MODEL}_duo_attn]}" \
      --input_file "$IN" --input_max_token "$W" --max_new_tokens "$G" \
      --save_dir "$SAVE_ROOT/${MODEL}/duo_0_original"
  done

  echo ""
  echo "--- duo  ${MODEL}  form=2 (uniform) ---"
  for W in "${INPUT_LENGTHS[@]}"; do
    PYTHONPATH=$BASE/duo-attention DUO_ATTN_FORM=2 \
      python "$BASE/duo-attention/eval/efficiency/efficiency.py" \
      --model "${M[${MODEL}_duo]}" --method duo_attn \
      --attn_load_dir "${M[${MODEL}_duo_attn]}" \
      --input_file "$IN" --input_max_token "$W" --max_new_tokens "$G" \
      --save_dir "$SAVE_ROOT/${MODEL}/duo_2_uniform"
  done
done

echo ""
echo "========================================"
echo "  FORM ABLATION DONE"
echo "  Comparison: 0 (original) vs 2 (uniform)"
echo "  Results: $SAVE_ROOT/"
echo "========================================"
