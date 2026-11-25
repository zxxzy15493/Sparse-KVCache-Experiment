#!/usr/bin/env bash
# ── Kernel ablation: memory-management kernel vs pure-PyTorch fallback ──
# Loops over all input lengths, same as batch_overview.sh.
#
#   duo   – static pre-allocated KV cache  vs  standard dynamic cache
#   HeadKV – CUDA extension (tiny_api_cuda) vs  pure-PyTorch fallback
#   AdaKV – CUDA extension (tiny_api_cuda) vs  pure-PyTorch fallback
#
# Param conventions from: benchmarks/efficency_vram/scripts/batch_overview.sh
# Run outside:  conda activate /home/kv/miniconda3/envs/kv
#   CUDA_VISIBLE_DEVICES=0 bash run_kernel_ablation.sh
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
BASE=/data/kvcache/Sparse-KVCache-Experiment/methods
IN=/tmp/kvcache_smoke.txt

# ── tunable parameters (from batch_overview.sh conventions) ──
INPUT_LENGTHS=(4096 8192 16384 32768 49152 65536 81920 98304 114688 131072)
G=32          # decode tokens (batch_overview.sh: OUTPUT_LENGTH=32)
BUDGET=1024
SAVE_ROOT=$SCRIPT_DIR/../output/kernel_ablation

# ── shared env ──
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

echo "========================================"
echo "  KERNEL ABLATION  (memory-management kernel vs pure torch)"
echo "  lengths= ${INPUT_LENGTHS[*]}"
echo "  gen=${G}  budget=${BUDGET}"
echo "========================================"


# ============================================================================
# 3. duo  —  static pre-allocated KV cache vs standard dynamic cache
#    Dynamic: efficiency.py  (standard monkeypatch, dynamic cache)
#    Static:  benchmark_static.py  (DuoAttentionStaticKVCache)
#    NOTE: benchmark_static.py uses --max_length (total sequence) not --input_max_token.
#          benchmark_static.py imports local utils.py; the script's own directory
#          must be on PYTHONPATH before duo-attention to avoid shadowing.
# ============================================================================
echo ""
echo "=== duo ==="
DUO_DIR=$BASE/duo-attention/eval/efficiency
for W in "${INPUT_LENGTHS[@]}"; do
  echo "  --- duo  W=$W  kernel=dynamic (standard cache) ---"
  PYTHONPATH=$BASE/duo-attention python "$DUO_DIR/efficiency.py" \
    --model meta-llama/Llama-3.1-8B-Instruct --method duo_attn \
    --attn_load_dir "$BASE/duo-attention/attn_patterns/Meta-Llama-3.1-8B-Instruct" \
    --input_file "$IN" --input_max_token "$W" --max_new_tokens "$G" \
    --save_dir "$SAVE_ROOT/duo_dynamic"

  echo "  --- duo  W=$W  kernel=static (static cache) ---"
  PYTHONPATH=$DUO_DIR:$BASE/duo-attention python "$DUO_DIR/benchmark_static.py" \
    --model_name meta-llama/Llama-3.1-8B-Instruct \
    --attn_load_dir "$BASE/duo-attention/attn_patterns/Meta-Llama-3.1-8B-Instruct" \
    --max_length $((W + G)) \
    --prefilling_chunk_size 4096 \
    --sparsity 0.5 \
    --output_dir "$SAVE_ROOT/duo_static/input_$W"
done
# ============================================================================
# 1. HeadKV  —  CUDA cache-update extension (tiny_api_cuda) vs pure torch
#    HEADKV_PURE_TORCH_CACHE=0  tiny_api_cuda.update_flatten_view  (CUDA kernel)
#    HEADKV_PURE_TORCH_CACHE=1  _update_flatten_view_fallback      (pure PyTorch)
# ============================================================================
echo ""
echo "=== HeadKV ==="
for W in "${INPUT_LENGTHS[@]}"; do
  echo "  --- HeadKV  W=$W  kernel=0 (CUDA ext) ---"
  PYTHONPATH=$BASE/HeadKV HEADKV_PURE_TORCH_CACHE=0 python "$BASE/HeadKV/experiments/efficiency/efficiency.py" \
    --model meta-llama/Llama-3.1-8B-Instruct --method AdativeKV \
    --input_file "$IN" --input_max_token "$W" --max_new_tokens "$G" \
    --max_capacity_prompts "$BUDGET" \
    --attn_implementation flash_attention_2 \
    --save_dir "$SAVE_ROOT/headkv_0_cuda"

  echo "  --- HeadKV  W=$W  kernel=1 (torch fallback) ---"
  PYTHONPATH=$BASE/HeadKV HEADKV_PURE_TORCH_CACHE=1 python "$BASE/HeadKV/experiments/efficiency/efficiency.py" \
    --model meta-llama/Llama-3.1-8B-Instruct --method AdativeKV \
    --input_file "$IN" --input_max_token "$W" --max_new_tokens "$G" \
    --max_capacity_prompts "$BUDGET" \
    --attn_implementation flash_attention_2 \
    --save_dir "$SAVE_ROOT/headkv_1_torch"
done

# ============================================================================
# 2. AdaKV  —  CUDA cache-update extension (tiny_api_cuda) vs pure torch
# ============================================================================
echo ""
echo "=== AdaKV ==="
for W in "${INPUT_LENGTHS[@]}"; do
  echo "  --- AdaKV  W=$W  kernel=0 (CUDA ext) ---"
  PYTHONPATH=$BASE/Adakv ADAKV_PURE_TORCH_CACHE=0 python "$BASE/Adakv/experiments/efficiency/efficiency.py" \
    --model meta-llama/Llama-3.1-8B-Instruct --method AdativeKV \
    --input_file "$IN" --input_max_token "$W" --max_new_tokens "$G" \
    --max_capacity_prompts "$BUDGET" \
    --attn_implementation flash_attention_2 \
    --save_dir "$SAVE_ROOT/adakv_0_cuda"

  echo "  --- AdaKV  W=$W  kernel=1 (torch fallback) ---"
  PYTHONPATH=$BASE/Adakv ADAKV_PURE_TORCH_CACHE=1 python "$BASE/Adakv/experiments/efficiency/efficiency.py" \
    --model meta-llama/Llama-3.1-8B-Instruct --method AdativeKV \
    --input_file "$IN" --input_max_token "$W" --max_new_tokens "$G" \
    --max_capacity_prompts "$BUDGET" \
    --attn_implementation flash_attention_2 \
    --save_dir "$SAVE_ROOT/adakv_1_torch"
done



echo ""
echo "========================================"
echo "  KERNEL ABLATION DONE"
echo "  Comparison: memory-management kernel  vs  pure-PyTorch fallback"
echo "    HeadKV   0→1   (tiny_api_cuda → _update_flatten_view_fallback)"
echo "    AdaKV    0→1   (tiny_api_cuda → _update_flatten_view_fallback)"
echo "    duo      dynamic→static  (standard cache → DuoAttentionStaticKVCache)"
echo "  Results: $SAVE_ROOT/"
echo "========================================"
