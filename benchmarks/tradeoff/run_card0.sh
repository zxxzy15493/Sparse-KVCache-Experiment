#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ruler_dir=$(cd -- "$script_dir/../ruler" && pwd)
logs_dir="$script_dir/logs"
mkdir -p "$logs_dir"

gpu=0
models=(qwen-2.5-7b-1m)
tasks=(niah_single_3 vt fwe)
lengths=(65536)
budgets=(
    128
    256
    512
    1024
    2048
    3072
    4096
    5120
    6144
    7168
    8192
)
# h2o / keyformer 只测两个端点预算。
short_budgets=(128 8192)
# duo-attention 的参数是 sparsity（对应 RULER 侧的 --fixthreshold），与 efficiency 的 trade_off_b1.sh 一致。
sparsities=(
    0.90
    0.85
    0.80
    0.75
    0.70
    0.65
    0.60
    0.55
    0.50
    0.45
    0.40
)

qwen_methods=(
    topk
    pqcache
    snapkv
    retroinfer
    cakekv
    clusterkv
    headkv
    adakv
    magicpig
    h2o
    streaming
    pyramidkv
    sparq
    quest
    keyformer
    duo-attention
)

export CUDA_VISIBLE_DEVICES="$gpu"
export RULER_BENCHMARK_ROOT="$script_dir/data"
export RULER_BENCHMARK_PRED_ROOT="$script_dir/pred"
export SUBVEC=4
export SUBBITS=8

for model in "${models[@]}"; do
    case "$model" in
        llama-3.1-8b)
            methods=("${llama_methods[@]}")
            ;;
        qwen-2.5-7b-1m)
            methods=("${qwen_methods[@]}")
            ;;
    esac

    for method in "${methods[@]}"; do
        case "$method" in
            duo-attention)
                param_args=(--fixthreshold "${sparsities[@]}")
                param_note="sparsities: ${sparsities[*]}"
                ;;
            h2o|keyformer)
                param_args=(--budgets "${short_budgets[@]}")
                param_note="budgets: ${short_budgets[*]}"
                ;;
            *)
                param_args=(--budgets "${budgets[@]}")
                param_note="budgets: ${budgets[*]}"
                ;;
        esac

        log_file="$logs_dir/${model}_${method}.log"
        {
            printf '\n[%s] card 0 / GPU %s: %s %s\n' \
                "$(date '+%Y-%m-%d %H:%M:%S')" "$gpu" "$model" "$method"
            printf 'tasks: %s\n' "${tasks[*]}"
            printf 'lengths: %s\n' "${lengths[*]}"
            printf '%s\n' "$param_note"
            bash "$ruler_dir/run_experiment.sh" "$method" \
                --models "$model" \
                --tasks "${tasks[@]}" \
                --lengths "${lengths[@]}" \
                "${param_args[@]}"
        } >>"$log_file" 2>&1
    done
done
