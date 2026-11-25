#!/usr/bin/env bash
# ── Form ablation: original (0) vs uniform padding (2) ──
# Loops over all input lengths, same as batch_overview.sh.
# Covers: PyramidKV, CakeKV, HeadKV, AdaKV, duo  (5 methods)
#
# Param conventions from: benchmarks/efficency_vram/scripts/batch_overview.sh
# Run outside:  conda activate /home/kv/miniconda3/envs/kv
#   CUDA_VISIBLE_DEVICES=0 bash run_form_ablation.sh
set -euo pipefail

BASE=/data/kvcache/Sparse-KVCache-Experiment/methods
IN=/tmp/kvcache_smoke.txt

# ── tunable parameters (from batch_overview.sh conventions) ──
INPUT_LENGTHS=(4096 8192 16384 32768 49152 65536 81920 98304 114688 131072)
G=32          # decode tokens (batch_overview.sh: OUTPUT_LENGTH=32)
BUDGET=1024
SAVE_ROOT=$SCRIPT_DIR/../output/form_ablation

# ── shared env ──
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

echo "========================================"
echo "  FORM ABLATION  (original vs uniform)"
echo "  lengths= ${INPUT_LENGTHS[*]}"
echo "  gen=${G}  budget=${BUDGET}"
echo "========================================"

# ============================================================================
# 1. PyramidKV  —  layer-level unevenness
#    0 = eager matmul, each layer at exact length   (original, non-uniform)
#    2 = SDPA, every layer padded to global-max     (uniform)
# ============================================================================
echo ""
echo "=== PyramidKV ==="
for W in "${INPUT_LENGTHS[@]}"; do
  echo "  --- PyramidKV  W=$W  form=0 (original) ---"
  PYTHONPATH=$BASE/PyramidKV PYRAMIDKV_ATTN_FORM=0 python "$BASE/PyramidKV/experiments/efficiency/efficiency.py" \
    --model llama3.1-8b-128k --method pyramidkv \
    --input_file "$IN" --input_max_token "$W" --max_new_tokens "$G" \
    --max_capacity_prompts "$BUDGET" \
    --attn_implementation flash_attention_2 \
    --save_dir "$SAVE_ROOT/pyramid_0_original"

  echo "  --- PyramidKV  W=$W  form=2 (uniform) ---"
  PYTHONPATH=$BASE/PyramidKV PYRAMIDKV_ATTN_FORM=2 python "$BASE/PyramidKV/experiments/efficiency/efficiency.py" \
    --model llama3.1-8b-128k --method pyramidkv \
    --input_file "$IN" --input_max_token "$W" --max_new_tokens "$G" \
    --max_capacity_prompts "$BUDGET" \
    --attn_implementation flash_attention_2 \
    --save_dir "$SAVE_ROOT/pyramid_2_uniform"
done

# ============================================================================
# 2. CakeKV  —  layer-level unevenness
#    0 = flash_attn, each layer at exact length   (original, non-uniform)
#    2 = SDPA, every layer padded to global-max   (uniform)
# ============================================================================
echo ""
echo "=== CakeKV ==="
for W in "${INPUT_LENGTHS[@]}"; do
  echo "  --- CakeKV  W=$W  form=0 (original) ---"
  PYTHONPATH=$BASE/cakekv:$BASE CAKEKV_ATTN_FORM=0 python "$BASE/cakekv/experiments/efficiency/efficiency.py" \
    --model llama3.1-8b-128k \
    --input_file "$IN" --input_max_token "$W" --max_new_tokens "$G" \
    --cache_size "$BUDGET" \
    --save_dir "$SAVE_ROOT/cake_0_original"

  echo "  --- CakeKV  W=$W  form=2 (uniform) ---"
  PYTHONPATH=$BASE/cakekv:$BASE CAKEKV_ATTN_FORM=2 python "$BASE/cakekv/experiments/efficiency/efficiency.py" \
    --model llama3.1-8b-128k \
    --input_file "$IN" --input_max_token "$W" --max_new_tokens "$G" \
    --cache_size "$BUDGET" \
    --save_dir "$SAVE_ROOT/cake_2_uniform"
done

# ============================================================================
# 3. HeadKV  —  head-level unevenness
#    0 = flash_attn_varlen_func, per-head exact lengths   (original, non-uniform)
#    2 = SDPA, all heads padded to global max             (uniform)
# ============================================================================
echo ""
echo "=== HeadKV ==="
for W in "${INPUT_LENGTHS[@]}"; do
  echo "  --- HeadKV  W=$W  form=0 (original) ---"
  PYTHONPATH=$BASE/HeadKV HEADKV_ATTN_FORM=0 python "$BASE/HeadKV/experiments/efficiency/efficiency.py" \
    --model meta-llama/Llama-3.1-8B-Instruct --method AdativeKV \
    --input_file "$IN" --input_max_token "$W" --max_new_tokens "$G" \
    --max_capacity_prompts "$BUDGET" \
    --attn_implementation flash_attention_2 \
    --save_dir "$SAVE_ROOT/headkv_0_original"

  echo "  --- HeadKV  W=$W  form=2 (uniform) ---"
  PYTHONPATH=$BASE/HeadKV HEADKV_ATTN_FORM=2 python "$BASE/HeadKV/experiments/efficiency/efficiency.py" \
    --model meta-llama/Llama-3.1-8B-Instruct --method AdativeKV \
    --input_file "$IN" --input_max_token "$W" --max_new_tokens "$G" \
    --max_capacity_prompts "$BUDGET" \
    --attn_implementation flash_attention_2 \
    --save_dir "$SAVE_ROOT/headkv_2_uniform"
done

# ============================================================================
# 4. AdaKV  —  head-level unevenness  (same design as HeadKV)
# ============================================================================
echo ""
echo "=== AdaKV ==="
for W in "${INPUT_LENGTHS[@]}"; do
  echo "  --- AdaKV  W=$W  form=0 (original) ---"
  PYTHONPATH=$BASE/Adakv ADAKV_ATTN_FORM=0 python "$BASE/Adakv/experiments/efficiency/efficiency.py" \
    --model meta-llama/Llama-3.1-8B-Instruct --method AdativeKV \
    --input_file "$IN" --input_max_token "$W" --max_new_tokens "$G" \
    --max_capacity_prompts "$BUDGET" \
    --attn_implementation flash_attention_2 \
    --save_dir "$SAVE_ROOT/adakv_0_original"

  echo "  --- AdaKV  W=$W  form=2 (uniform) ---"
  PYTHONPATH=$BASE/Adakv ADAKV_ATTN_FORM=2 python "$BASE/Adakv/experiments/efficiency/efficiency.py" \
    --model meta-llama/Llama-3.1-8B-Instruct --method AdativeKV \
    --input_file "$IN" --input_max_token "$W" --max_new_tokens "$G" \
    --max_capacity_prompts "$BUDGET" \
    --attn_implementation flash_attention_2 \
    --save_dir "$SAVE_ROOT/adakv_2_uniform"
done

# ============================================================================
# 5. duo  —  head-level unevenness
#    0 = flash_attn_func, full-heads over full seq, streaming-heads sink+recent
#    2 = SDPA, all heads padded to full-length timeline
# ============================================================================
echo ""
echo "=== duo ==="
for W in "${INPUT_LENGTHS[@]}"; do
  echo "  --- duo  W=$W  form=0 (original) ---"
  PYTHONPATH=$BASE/duo-attention DUO_ATTN_FORM=0 python "$BASE/duo-attention/eval/efficiency/efficiency.py" \
    --model meta-llama/Llama-3.1-8B-Instruct --method duo_attn \
    --attn_load_dir "$BASE/duo-attention/attn_patterns/Meta-Llama-3.1-8B-Instruct" \
    --input_file "$IN" --input_max_token "$W" --max_new_tokens "$G" \
    --save_dir "$SAVE_ROOT/duo_0_original"

  echo "  --- duo  W=$W  form=2 (uniform) ---"
  PYTHONPATH=$BASE/duo-attention DUO_ATTN_FORM=2 python "$BASE/duo-attention/eval/efficiency/efficiency.py" \
    --model meta-llama/Llama-3.1-8B-Instruct --method duo_attn \
    --attn_load_dir "$BASE/duo-attention/attn_patterns/Meta-Llama-3.1-8B-Instruct" \
    --input_file "$IN" --input_max_token "$W" --max_new_tokens "$G" \
    --save_dir "$SAVE_ROOT/duo_2_uniform"
done

echo ""
echo "========================================"
echo "  FORM ABLATION DONE"
echo "  Comparison: 0 (original) vs 2 (uniform)"
echo "  Results: $SAVE_ROOT/"
echo "========================================"
