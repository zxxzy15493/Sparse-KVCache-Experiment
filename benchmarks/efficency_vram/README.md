# Inference Efficiency and GPU Memory

This benchmark measures time to first token (TTFT), time per output token
(TPOT), throughput, and peak GPU memory for long-context generation.

## Setup

Run the commands below from the repository root. Use Linux, an NVIDIA GPU, and
an activated Python 3.12 environment. The reference setup uses CUDA 12.8,
PyTorch 2.8, and Transformers 4.57.1. Use a CUDA toolkit and a C++ compiler
compatible with the PyTorch build when compiling method extensions.

```bash
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt nltk
python -m pip install flash-attn==2.7.3 --no-build-isolation
python -m pip install flashinfer-python==0.6.1
```

For the full method matrix, install each method's dependencies and build its
CUDA extensions in the same environment. See the method directories under
[`methods/`](../../methods/) for build instructions. The native efficiency
backends use the Quest and ClusterKV extensions. Build the PQCache LFU
extension with CMake:

```bash
cmake -S methods/pqcache/vq_method/retrieval_based/lfu \
  -B methods/pqcache/vq_method/retrieval_based/lfu/build
cmake --build methods/pqcache/vq_method/retrieval_based/lfu/build --parallel
```


## Prepare the input

The matrix uses 4K RULER `niah_single_1` validation prompts. The runner
tokenizes the same prompts for each cell and truncates or repeats tokens to the
requested input length. Prepare at least `batch size × measured rounds`
samples per model. The presets below require at most 16 samples.

```bash
bash benchmarks/ruler/generate_datasets.sh \
  --models llama-3.1-8b qwen-2.5-7b-1m \
  --lengths 4096 --tasks niah_single_1 --num-samples 50
```

For Qwen3-32B, use the Qwen3 prompt template:

```bash
python benchmarks/ruler/data/prepare.py \
  --save_dir benchmarks/ruler/benchmark_root/qwen3-32b/synthetic/4096/data \
  --benchmark synthetic --task niah_single_1 \
  --tokenizer_path Qwen/Qwen3-32B --tokenizer_type hf \
  --max_seq_length 4096 --model_template_type qwen3-chat --num_samples 50
```

The scripts use the generated files by default. Set `DATA_FILE` to use an
existing JSONL file or a path template with `{model}`, which expands to the
model alias. Each record needs an `index` and a nonempty `input` string.

## Run the experiments

Start with a single Full Attention cell to check the setup:

```bash
CUDA_VISIBLE_DEVICES=0 bash benchmarks/efficency_vram/scripts/batch_overview.sh \
  --models llama-3.1-8b --methods full_attention \
  --batch-sizes 1 --input-lengths 4096
```

Run the full overview with `bash benchmarks/efficency_vram/scripts/batch_overview.sh`.
Pass `--dry-run` to inspect resolved arguments without loading a model.

| Script | Models | Methods | Batch sizes | Input lengths (Ki tokens) | Warmup / measured rounds |
| --- | --- | ---: | --- | --- | --- |
| `batch_overview.sh` | Llama-3.1-8B, Qwen2.5-7B-1M | 19 | 1, 4 | 4, 8, 16, 32, 48, 64, 80, 96, 112, 128 | 1 / 3 |
| `batch_overview_b16.sh` | Llama-3.1-8B, Qwen2.5-7B-1M | 19 | 16 | 4, 8, 16, 32, 48, 64 | 0 / 1 |
| `mul_batch.sh` | Llama-3.1-8B, Qwen2.5-7B-1M | 19 | 1 through 16 | 64 | 1 / 1 |
| `trade_off_b1.sh` | Llama-3.1-8B, Qwen2.5-7B-1M | 18 | 1 | 64 | 1 / 1 |
| `trade_off_b4.sh` | Llama-3.1-8B, Qwen2.5-7B-1M | 16 | 4 | 64 | 1 / 1 |
| `qwen3.sh` | Qwen3-32B | 19 | 1 | 4, 8, 16, 32, 40, 48, 64, 80, 96, 112, 128 | 1 / 3 |

The matrix counts include Full Attention. The trade-off scripts omit MInference.
The batch-4 trade-off also omits XAttention and FlexPrefill. The scripts
generate 32 tokens per request and use a default timeout of 1800 seconds per
cell. Set `TIMEOUT_SECONDS=0` to disable the timeout.

Overview and batch sweeps use a 1024-token budget, a threshold of 0.90, or a
DuoAttention sparsity of 0.50, depending on the method. The trade-off scripts
sweep the lists in their headers. The shared XAttention loader supports 0.80,
0.85, 0.90, and 0.95. The runner records a failure for other requested
thresholds and continues with the remaining cells. Thresholds keep their original
precision so 0.825 and 0.875 remain distinguishable.

## Ablations

```bash
CUDA_VISIBLE_DEVICES=0 bash benchmarks/efficency_vram/scripts/run_form_ablation.sh
CUDA_VISIBLE_DEVICES=0 bash benchmarks/efficency_vram/scripts/run_kernel_ablation.sh
```

The form ablation compares the original and uniformly padded layouts for
PyramidKV, CakeKV, HeadKV, AdaKV, and DuoAttention. The kernel ablation compares
CUDA and PyTorch cache updates for HeadKV and AdaKV, and dynamic and static
caches for DuoAttention. These scripts call the method-specific runners with
the model identifiers and parameters declared in each script. The text-based
runners read `benchmarks/myinput.txt` by default. Use `IN` to supply another
input and `OUTPUT_ROOT` to change the destination.

## Measurement and outputs

Each cell uses seed 42 and greedy decoding. TTFT covers the first forward pass
and token selection, including all requests in the batch when prefill runs
serially. TPOT averages the following decode steps. The reported total
generation time also includes work between timed steps, such as merging caches
and updating masks. Model loading, tokenization, input transfer, and conversion
of output tokens to text are outside generation timing. GPU memory measurements
come from the CUDA allocator.

The default `--serial-prefill auto` uses serial prefill and batched decode
where supported. Use `--serial-prefill off` to measure batched prefill. For
AdaKV and HeadKV, a cache merge error fails the cell. When other supported
methods fall back to batched prefill, the output records the fallback and
reports the time from the batched run.

Set `OUTPUT_ROOT` to select an output directory. By default each script writes
under `benchmarks/efficency_vram/output/`. The matrix writes `history.csv` and
`average.csv` per model and method, with generated text in `pred.json` and
worker logs in `logs/`. PQCache generates its machine-specific calibration in
its method output directory. Measurement values are reported to two decimal
places.

The matrix resumes from `history.csv` and skips previously attempted cells.
Use a fresh `OUTPUT_ROOT` when changing a protocol setting or rerunning a
failed cell. To regenerate averages from saved history, pass
`--export-csv-only` to the corresponding matrix script.
