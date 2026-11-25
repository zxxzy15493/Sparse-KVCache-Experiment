# 推理 CPU 内存基准

在仓库根目录运行。`--models`、`--methods`、`--batch-sizes` 和 `--context-lens` 支持传入多个值，脚本逐个执行这些组合。每个组合使用独立的 Python 进程加载模型并执行一轮推理，只统计该进程的 CPU 常驻内存，不统计 GPU 显存和子进程内存。

```bash
conda activate /home/kv/miniconda3/envs/kv
CUDA_VISIBLE_DEVICES=1 python benchmarks/memory/run_memory.py \
  --models llama-3.1-8b \
  --methods full_attention snapkv \
  --context-lens 4096 131072 \
  --data-file 'benchmarks/ruler/benchmark_root/{model}/synthetic/4096/data/niah_single_1/validation.jsonl' \
  --budget 1024 --output-length 32
```

默认 `--batch-sizes 1`、`--context-lens 4096 131072`。每个组合只执行一轮推理，不区分预热轮和测试轮，这一轮就是唯一的测量轮。`--warmup` 和 `--measured-rounds` 已移除。

默认可见的物理 GPU 为 1，进程内使用 `cuda:0`。通过外部 `CUDA_VISIBLE_DEVICES` 选择设备。`run_memory.py` 构造每个组合的加载参数，`inference.py` 和 `serial_prefill.py` 负责输入处理和定长生成。模型加载使用仓库公共 `loaders` 和方法配置。`--efficiency-backend` 为 Quest 和 ClusterKV 选择原生 KV cache 后端。

`--context-lens` 是每条输入的目标 token 数，过长的样本从中间截断，过短的样本通过重复原有 token 补足，因此长度为 4096 的 RULER 样本也可以用于 131072 点的测量。128k 点需要模型上下文窗口覆盖，例如 `llama-3.1-8b`（131072）和 `qwen-2.5-7b-1m`（1000000）；窗口不足时脚本会打印警告，推理可能失败。`--data-file` 接受 RULER JSONL，每个组合需要 `batch_size` 条样本。路径中的 `{model}` 会替换为模型别名。

`--max-seq-length` 覆盖传给加载器的 `max_seq_length`，默认取上下文长度。pqcache 用它预分配 pinned CPU KV cache（按 `max_seq_length + 1024` 块对齐），因此该值直接决定 pqcache 的 CPU 常驻内存：128k 点的 keys 为 fp32、values 为 bf16，合计约 26 GiB。排查 pinned 缓存预留不足或过大时，用这个参数单独调整，例如 `--max-seq-length 139264`。

`--serial-prefill auto` 对支持的多样本 batch 逐条执行 prefill 后合并 KV cache，再按 batch decode。Adakv 和 HeadKV 在 Llama、Qwen 路径上保留批量 forward，并逐样本压缩 KV。`on` 允许其他方法尝试逐条 prefill，`off` 使用批量 prefill。默认 batch size 为 1，逐条 prefill 分支不会触发。实际执行的模式见阶段明细。

## 结果

结果直接写入 `benchmarks/memory/output/`，也可以用 `--output-root` 指定根目录。根目录的汇总表记录最近一次运行，重复测量同一组合时，阶段明细更新为最近一次成功测量的结果。终端显示各组合的推理峰值、最大增量、进程峰值和汇总路径。用等宽字体打开 `.txt` 可查看列对齐的表格，CSV 可用于分析。内存统一用 MiB 表示，保留两位小数。失败的组合在汇总表中标为 `failed`，其余组合继续执行，整次运行最终返回非零退出码。

组合目录使用模型别名，例如 `output/qwen3-0.6b/full_attention/b1_c4096/`。

| 文件 | 内容 |
| --- | --- |
| `summary.txt` / `summary.csv` | 每个组合的状态、模型加载峰值、推理峰值、推理峰值增量和进程峰值 |
| `<模型>/<方法>/b<batch>_c<context>/phases.txt` / `phases.csv` | 运行库初始化、数据加载、模型加载和唯一一轮推理的起始 RSS、结束 RSS、采样峰值和峰值增量，同时记录该轮的实际 prefill 模式 |

`cpu_memory.py` 每隔 0.10 秒及每个阶段的起止点，从 Linux `/proc/self/status` 读取推理进程的 `VmRSS`。推理阶段覆盖输入准备、生成及批次清理。推理峰值增量为该轮采样峰值减去该轮起始 RSS，汇总表直接取这一轮的结果。

进程峰值取 `VmHWM`，覆盖整个推理进程，并可捕捉采样间隔内出现的峰值。RSS 统计范围是单个推理进程的 CPU 常驻内存，包括驻留的模型数据、CPU KV cache、pinned memory 和运行库开销。GPU 显存和子进程内存独立于这一统计口径。
