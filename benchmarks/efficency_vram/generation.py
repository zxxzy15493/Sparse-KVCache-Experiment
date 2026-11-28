"""长上下文效率与显存 runner 使用的预测函数。"""

from __future__ import annotations

import gc
import inspect
import json
import math
from contextlib import ExitStack, contextmanager, nullcontext
from itertools import islice
from pathlib import Path

import torch

from benchmarks.common import model_alias
from benchmarks.efficency_vram.metrics import EfficiencyMeter
from benchmarks.efficency_vram.metrics import MemoryMonitor
from benchmarks.efficency_vram.report import make_prediction_record
from benchmarks.efficency_vram.adaptive import (
    ADAPTIVE_METHODS,
    adaptive_prefill_adapter,
    serial_adaptive_compression,
)


NATIVE_METHODS = {"retroinfer", "magicpig"}
# --efficiency-backend 下使用 Quest 分页 KV 和 ClusterKV kernel cache；
# 这两个实现按单请求方式调用。
NATIVE_EFFICIENCY_METHODS = {"quest", "clusterkv"}

# 串行 prefill：batch 测试仍然按 batch decode，但 prefill 逐条执行（与 RetroInfer 相同），
# 因此 prefill 阶段的显存只与单条序列有关，TTFT 记录整个 batch 的串行 prefill 总时长。
# 这些方法在 prefill 后只把 KV 留在 cache 对象里，逐条 prefill 后合并 cache 即可批量 decode。
SERIAL_PREFILL_CACHE_METHODS = frozenset({
    "full_attention", "snapkv", "streaming", "pyramidkv", "headkv", "adakv",
    "duo-attention", "flexprefill", "minference", "sparq", "xattention",
})
# 这些方法另外在 attention 模块上保存逐条样本的分数，合并 cache 之外还要合并这些张量。
SERIAL_PREFILL_STATE_METHODS = {
    "h2o": (("kv_cache", "hh_score"),),
    "keyformer": (("kv_cache", "key_score"), ("kv_cache_evictor", "key_score")),
    "cakekv": (),
}
# 保持批量 prefill：自带 generate 的原生方法，以及把 KV 副本或分数放在模块/CPU 上的 PQCache 家族。
SERIAL_PREFILL_BATCH_ONLY_METHODS = frozenset(NATIVE_METHODS) | frozenset({
    "pqcache", "topk", "topk32", "topp", "topp32",
})

# 每个 worker 进程内只探测一次：None 表示可以合并，字符串表示回退原因。
_SERIAL_PREFILL_SUPPORT: dict[tuple, str | None] = {}
_SERIAL_PREFILL_VERIFIED: set[tuple] = set()


class SerialPrefillUnsupported(RuntimeError):
    """逐条 prefill 得到的 cache 不能按 batch 维合并。"""


def read_samples(path, limit):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in islice(handle, limit)]


def iter_batches(samples, batch_size):
    for start in range(0, len(samples), batch_size):
        yield samples[start:start + batch_size]


def normalize_tokens(tokens, length):
    if len(tokens) == length:
        return tokens, "unchanged"
    if len(tokens) > length:
        first = length // 2
        return tokens[:first] + tokens[-(length - first):], "middle_truncated"
    missing = length - len(tokens)
    filler = (tokens * math.ceil(missing / len(tokens)))[:missing]
    split = len(tokens) // 2
    return tokens[:split] + filler + tokens[split:], "repeated"


def prepare_batch(samples, tokenizer, input_length, device):
    # RULER inputs already include their prompt template.
    encoded = tokenizer([sample["input"] for sample in samples], add_special_tokens=False,
                        truncation=False, padding=False)["input_ids"]
    normalized = [normalize_tokens(row, input_length) for row in encoded]
    input_ids = torch.tensor([row for row, _ in normalized], dtype=torch.long, device=device)
    metadata = {"indices": [sample["index"] for sample in samples],
                "original_input_tokens": [len(row) for row in encoded],
                "input_adjustments": [adjustment for _, adjustment in normalized],
                "input_tokens": [input_length] * len(samples)}
    return input_ids, torch.ones_like(input_ids), metadata


def model_devices(model, method):
    if method == "retroinfer":
        devices = {torch.device(layer.device) for layer in model.layers}
        input_device = torch.device(model.layers[0].device)
    elif method == "magicpig":
        input_device = torch.device(model.device)
        devices = {input_device}
    else:
        input_device = model.get_input_embeddings().weight.device
        devices = {parameter.device for parameter in model.parameters()}
    return input_device, tuple(sorted((device for device in devices if device.type == "cuda"), key=str))


def prepare_sample(args, model, input_length):
    if args.efficiency_backend and args.method == "quest":
        model.quest_clear()
    elif args.efficiency_backend and args.method == "clusterkv":
        model.clusterkv_clear()
    elif args.method == "cakekv":
        # CakeKV 会在 prefill 中修改这些配置；每个 batch 都从同一状态开始。
        layer_count = len(model.config.prefill)
        model.config.prefill = [True] * layer_count
        model.config.decoding_evict = [None] * layer_count
    elif args.method == "clusterkv":
        cluster_args = args._method_args
        cluster_args.nlist = max(args._base_nlist, math.ceil(input_length / 80))
        for module in model.modules():
            if hasattr(module, "flash_forward"):
                args._cluster_attention.apply_cluster_config(module, cluster_args)
                module.token_budget = cluster_args.token_budget
                module.cluster_cache = None
        args._cluster_attention.cluster_reset(model)
    elif args.method == "retroinfer":
        model.kv_cache = None


def finish_sample(args, model):
    if args.efficiency_backend and args.method == "quest":
        model.quest_clear()
    elif args.efficiency_backend and args.method == "clusterkv":
        model.clusterkv_clear()
    elif args.method == "clusterkv":
        args._cluster_attention.cluster_reset(model)
    elif args.method == "retroinfer":
        model.kv_cache = None

def serial_prefill_mode(args, method, batch_size, native_backend=False):
    """决定这一次 batch 的 prefill 走逐条串行还是批量。"""
    policy = getattr(args, "serial_prefill", "auto")
    if policy == "off" or batch_size < 2 or native_backend:
        return "batched"
    if method == "cakekv":
        model_name = getattr(args, "model", "").lower()
        is_llama = "llama" in model_name
        is_qwen25 = "qwen2.5" in model_name or "qwen-2.5" in model_name
        return "serial" if is_llama or is_qwen25 else "batched"
    if method in SERIAL_PREFILL_BATCH_ONLY_METHODS:
        return "batched"
    if method in ADAPTIVE_METHODS:
        if "glm" in getattr(args, "model", "").lower():
            # ChatGLM 使用不同的 QKV 接口，不套用 Llama/Qwen 的运行时包装。
            return "batched"
        # 每条请求完成整个模型的 prefill，再合并各层 packed KV 和 head 元数据。
        return "serial"
    if method in SERIAL_PREFILL_CACHE_METHODS or policy == "on":
        return "serial"
    return "batched"


def logits_keep_kwargs(model):
    """只取最后一个位置的 logits，省掉 prefill 位置的输出。"""
    parameters = inspect.signature(model.forward).parameters
    for name in ("logits_to_keep", "num_logits_to_keep"):
        if name in parameters:
            return {name: 1}
    return {}


def merge_sample_caches(caches):
    """把逐条 prefill 得到的 cache 沿 batch 维合并；结构不支持时返回 None。

    逐层合并并立即释放该层逐条张量，合并期的显存峰值约等于最终 cache 加一层临时副本。
    """
    if not caches:
        return None
    if len(caches) == 1:
        return caches[0]
    first = caches[0]
    layers = getattr(first, "layers", None)
    if layers is not None:
        if not layers or any(len(getattr(cache, "layers", ())) != len(layers) for cache in caches):
            return None
        for index, layer in enumerate(layers):
            keys = [cache.layers[index].keys for cache in caches]
            values = [cache.layers[index].values for cache in caches]
            if not _mergeable(keys, values):
                return None
            merged_keys = torch.empty(
                (len(keys),) + tuple(keys[0].shape[1:]),
                dtype=keys[0].dtype,
                device=keys[0].device,
            )
            merged_values = torch.empty(
                (len(values),) + tuple(values[0].shape[1:]),
                dtype=values[0].dtype,
                device=values[0].device,
            )
            for position, (key, value) in enumerate(zip(keys, values)):
                merged_keys[position].copy_(key[0])
                merged_values[position].copy_(value[0])
                caches[position].layers[index].keys = None
                caches[position].layers[index].values = None
            layer.keys = merged_keys
            layer.values = merged_values
            layer.is_initialized = True
        return first
    key_cache = getattr(first, "key_cache", None)
    value_cache = getattr(first, "value_cache", None)
    if isinstance(key_cache, list) and isinstance(value_cache, list) and key_cache:
        if any(len(cache.key_cache) != len(key_cache) for cache in caches):
            return None
        for index in range(len(key_cache)):
            keys = [cache.key_cache[index] for cache in caches]
            values = [cache.value_cache[index] for cache in caches]
            if not _mergeable(keys, values):
                return None
            merged_keys = torch.empty(
                (len(keys),) + tuple(keys[0].shape[1:]),
                dtype=keys[0].dtype,
                device=keys[0].device,
            )
            merged_values = torch.empty(
                (len(values),) + tuple(values[0].shape[1:]),
                dtype=values[0].dtype,
                device=values[0].device,
            )
            for position, (key, value) in enumerate(zip(keys, values)):
                merged_keys[position].copy_(key[0])
                merged_values[position].copy_(value[0])
                caches[position].key_cache[index] = None
                caches[position].value_cache[index] = None
            key_cache[index] = merged_keys
            value_cache[index] = merged_values
        return first
    return None


def merge_cakekv_caches(caches):
    """按逐层有效长度 padding CakeKV cache，供 batch decode 使用。"""
    if not caches:
        return None

    from cakekv.cake.cake_cache import CakeCache

    if any(not isinstance(cache, CakeCache) for cache in caches):
        return None

    first = caches[0]
    layer_count = len(first.key_cache)
    if not layer_count or any(
        len(cache.key_cache) != layer_count or len(cache.value_cache) != layer_count
        for cache in caches
    ):
        return None

    layer_lengths = []
    for cache in caches:
        lengths = []
        for layer_idx in range(layer_count):
            key = cache.key_cache[layer_idx]
            value = cache.value_cache[layer_idx]
            if (
                not torch.is_tensor(key)
                or not torch.is_tensor(value)
                or key.shape != value.shape
                or key.shape[0] != 1
                or key.ndim != 4
            ):
                return None
            lengths.append(key.shape[-2])
        layer_lengths.append(lengths)

    for layer_idx in range(layer_count):
        first_key = caches[0].key_cache[layer_idx]
        first_value = caches[0].value_cache[layer_idx]
        for cache in caches[1:]:
            key = cache.key_cache[layer_idx]
            value = cache.value_cache[layer_idx]
            if (
                key.shape[1:-2] != first_key.shape[1:-2]
                or key.shape[-1] != first_key.shape[-1]
                or key.device != first_key.device
                or key.dtype != first_key.dtype
                or value.shape[1:-2] != first_value.shape[1:-2]
                or value.shape[-1] != first_value.shape[-1]
                or value.device != first_value.device
                or value.dtype != first_value.dtype
            ):
                return None

    layer_padded_lengths = [
        max(sample_lengths[layer_idx] for sample_lengths in layer_lengths)
        for layer_idx in range(layer_count)
    ]
    padded_length = max(layer_padded_lengths)
    batch_size = len(caches)
    merged = first
    for layer_idx in range(layer_count):
        first_key = caches[0].key_cache[layer_idx]
        first_value = caches[0].value_cache[layer_idx]
        layer_padded_length = layer_padded_lengths[layer_idx]
        merged_key = first_key.new_zeros(
            (batch_size, *first_key.shape[1:-2], layer_padded_length, first_key.shape[-1])
        )
        merged_value = first_value.new_zeros(
            (batch_size, *first_value.shape[1:-2], layer_padded_length, first_value.shape[-1])
        )

        for sample_idx, cache in enumerate(caches):
            key = cache.key_cache[layer_idx]
            value = cache.value_cache[layer_idx]
            valid_length = layer_lengths[sample_idx][layer_idx]
            merged_key[sample_idx, ..., :valid_length, :].copy_(key[0])
            merged_value[sample_idx, ..., :valid_length, :].copy_(value[0])
            cache.key_cache[layer_idx] = None
            cache.value_cache[layer_idx] = None

        merged.key_cache[layer_idx] = merged_key
        merged.value_cache[layer_idx] = merged_value

    merged._seen_tokens = max(cache._seen_tokens for cache in caches)
    merged.pref_scores.clear()
    merged.evict_scores.clear()
    merged.layer_budget.clear()
    merged.serial_layer_lengths = torch.tensor(layer_lengths, dtype=torch.int32).T.contiguous()
    merged.serial_layer_padded_lengths = layer_padded_lengths
    merged.serial_padded_length = padded_length
    return merged


def cakekv_serial_attention_mask(cache, layer_idx, sequence_length, device):
    """为 CakeKV 的逐层 padded cache 生成 batch decode mask。"""
    positions = torch.arange(sequence_length, device=device)
    valid_lengths = cache.serial_layer_lengths[layer_idx, :].to(device=device)
    mask = positions.unsqueeze(0) < valid_lengths.unsqueeze(1)
    mask |= (positions >= cache.serial_layer_padded_lengths[layer_idx]).unsqueeze(0)
    return mask


def reset_cakekv_prefill_state(model):
    """恢复 CakeKV 的 prefill 标记。

    CakeKV 的 attention 只在 ``config.prefill[layer]`` 为真时做 prefill 阶段的
    逐层淘汰，并在第一次 prefill 后把它置为假。benchmark 会在同一个进程里
    反复 prefill（warmup、多轮测量、多个长度），若不重置，第二次及以后的
    prefill 会把整段 prompt 的 KV 全量留在显存里，既会 OOM，也会让测到的
    TTFT 不再是 CakeKV 的真实行为。
    """
    config = getattr(model, "config", None)
    prefill = getattr(config, "prefill", None)
    if prefill is None:
        return
    config.prefill = [True] * len(prefill)
    decoding_evict = getattr(config, "decoding_evict", None)
    if decoding_evict is not None:
        config.decoding_evict = [None] * len(decoding_evict)


@contextmanager
def cakekv_serial_decode_runtime(model):
    """在 benchmark 运行时给 Cake Llama/Qwen2 注入逐层 mask。"""
    core_model = getattr(model, "model", None)
    layers = getattr(core_model, "layers", None)
    if core_model is None or not layers:
        raise SerialPrefillUnsupported("CakeKV 串行 prefill 仅支持 Llama decoder layers")

    original_layers = []
    for layer_idx, decoder_layer in enumerate(layers):
        had_instance_forward = "forward" in decoder_layer.__dict__
        instance_forward = decoder_layer.__dict__.get("forward")
        original_forward = decoder_layer.forward

        def wrap_layer_forward(original, index):
            def forward(*args, **kwargs):
                hidden_states = kwargs.get("hidden_states")
                if hidden_states is None and args:
                    hidden_states = args[0]
                cache = kwargs.get("past_key_values")
                if (
                    hidden_states is not None
                    and hidden_states.shape[1] == 1
                    and getattr(cache, "serial_layer_lengths", None) is not None
                ):
                    sequence_length = cache.get_seq_length(index) + hidden_states.shape[1]
                    kwargs["attention_mask"] = cakekv_serial_attention_mask(
                        cache,
                        index,
                        sequence_length,
                        hidden_states.device,
                    )
                return original(*args, **kwargs)

            return forward

        decoder_layer.forward = wrap_layer_forward(original_forward, layer_idx)
        original_layers.append((decoder_layer, had_instance_forward, instance_forward))

    forward = core_model.forward
    forward_function = getattr(forward, "__func__", forward)
    namespace = getattr(forward_function, "__globals__", None)
    original_create_causal_mask = None
    if namespace is not None and "create_causal_mask" in namespace:
        original_create_causal_mask = namespace["create_causal_mask"]

        def create_causal_mask(*args, **kwargs):
            cache = kwargs.get("past_key_values")
            input_embeds = kwargs.get("input_embeds")
            if (
                input_embeds is not None
                and input_embeds.shape[1] == 1
                and getattr(cache, "serial_layer_lengths", None) is not None
            ):
                return None
            return original_create_causal_mask(*args, **kwargs)

        namespace["create_causal_mask"] = create_causal_mask

    try:
        yield
    finally:
        if namespace is not None and original_create_causal_mask is not None:
            namespace["create_causal_mask"] = original_create_causal_mask
        for decoder_layer, had_instance_forward, instance_forward in reversed(original_layers):
            if had_instance_forward:
                decoder_layer.forward = instance_forward
            else:
                del decoder_layer.forward


def _mergeable(keys, values):
    if any(not torch.is_tensor(key) for key in keys):
        return False
    if any(not torch.is_tensor(value) for value in values):
        return False
    shapes = [tuple(key.shape) for key in keys]
    return len(set(shapes)) == 1 and keys[0].shape[0] == 1


def _read_attribute(module, path):
    owner = module
    for name in path[:-1]:
        owner = getattr(owner, name, None)
        if owner is None:
            return None
    return getattr(owner, path[-1], None)


def _write_attribute(module, path, value):
    owner = module
    for name in path[:-1]:
        owner = getattr(owner, name, None)
        if owner is None:
            return
    setattr(owner, path[-1], value)


class SampleStateTracker:
    """收集逐条 prefill 后写在 attention 模块上的分数，批量 decode 前按 batch 维合并。"""

    def __init__(self, model, attribute_paths):
        self.attribute_paths = tuple(attribute_paths)
        self.modules = dict(model.named_modules())
        self.parts = {}

    def capture(self, index):
        for name, module in self.modules.items():
            for path in self.attribute_paths:
                value = _read_attribute(module, path)
                if torch.is_tensor(value):
                    self.parts.setdefault((name, path), {})[index] = value

    def merge(self, batch_size):
        for (name, path), parts in self.parts.items():
            if len(parts) != batch_size:
                continue
            values = [parts[index] for index in range(batch_size)]
            if any(value.shape[0] != 1 for value in values):
                continue
            if len({value.shape[1:] for value in values}) != 1:
                continue
            _write_attribute(self.modules[name], path, torch.cat(values, dim=0))
            parts.clear()
        self.parts.clear()


def serial_prefill_supported(model, input_ids, attention_mask, mode, method):
    """用两条真实样本探测该方法能否合并逐条 cache；结果按进程缓存，失败返回原因。"""
    if method == "cakekv":
        return None

    key = (method, mode)
    if key in _SERIAL_PREFILL_SUPPORT:
        return _SERIAL_PREFILL_SUPPORT[key]
    cache_position = torch.arange(input_ids.shape[1], device=input_ids.device)
    logits_kwargs = logits_keep_kwargs(model)
    adapter = adaptive_prefill_adapter(model, method)
    caches, reason = [], None
    try:
        with torch.inference_mode():
            for index in range(2):
                if adapter is not None:
                    adapter.reset_sample()
                outputs = model(
                    input_ids=input_ids[index:index + 1],
                    attention_mask=attention_mask[index:index + 1],
                    use_cache=True,
                    cache_position=cache_position,
                    return_dict=True,
                    **logits_kwargs,
                )
                caches.append(outputs.past_key_values)
                if adapter is not None:
                    adapter.capture()
                del outputs
        cache = adapter.merge(caches) if adapter is not None else merge_sample_caches(caches)
        if cache is None:
            reason = "该方法的 cache 结构不支持按 batch 维合并"
        del cache
    except Exception as error:  # noqa: BLE001 - 探测失败一律回退批量 prefill
        reason = f"逐条 prefill 探测失败：{type(error).__name__}: {error}"
    finally:
        if adapter is not None:
            adapter.reset_sample()
        caches.clear()
        del caches
        gc.collect()
        if input_ids.device.type == "cuda":
            torch.cuda.empty_cache()
    _SERIAL_PREFILL_SUPPORT[key] = reason
    return reason


@torch.inference_mode()
def generate_serial_prefill(
    model,
    input_ids,
    attention_mask,
    output_length,
    method="full_attention",
    step_context=nullcontext,
    decode_start_callback=None,
    state_paths=None,
):
    """逐条 prefill 并合并 cache，再按 batch decode。"""
    batch_size, prompt_length = input_ids.shape
    device = input_ids.device
    cache_position = torch.arange(prompt_length, device=device)
    logits_kwargs = logits_keep_kwargs(model)
    tracker = SampleStateTracker(model, state_paths) if state_paths else None
    adapter = adaptive_prefill_adapter(model, method)
    serial_cakekv = method == "cakekv"
    cake_cache_type = None
    if serial_cakekv:
        from cakekv.cake.cake_cache import CakeCache

        cake_cache_type = CakeCache
    caches, first_tokens = [], []
    with step_context():
        # 整个 batch 的串行 prefill 记为一步，TTFT 是各条 prefill 之和。
        for index in range(batch_size):
            if serial_cakekv:
                layer_count = len(model.config.prefill)
                model.config.prefill = [True] * layer_count
                model.config.decoding_evict = [None] * layer_count
            if adapter is not None:
                adapter.reset_sample()
            model_inputs = {
                "input_ids": input_ids[index:index + 1],
                "attention_mask": attention_mask[index:index + 1],
                "use_cache": True,
                "cache_position": cache_position,
                **logits_kwargs,
            }
            if serial_cakekv:
                model_inputs["past_key_values"] = cake_cache_type()
            if adapter is not None:
                model_inputs = model.prepare_inputs_for_generation(**model_inputs)
            outputs = model(**model_inputs, return_dict=True)
            caches.append(outputs.past_key_values)
            if adapter is not None:
                adapter.capture()
            first_tokens.append(outputs.logits[:, -1, :].argmax(dim=-1))
            if tracker is not None:
                tracker.capture(index)
            del outputs
    if serial_cakekv:
        cache = merge_cakekv_caches(caches)
    else:
        cache = adapter.merge(caches) if adapter is not None else merge_sample_caches(caches)
    caches.clear()
    del caches
    if cache is None:
        raise SerialPrefillUnsupported("逐条 prefill 的 cache 无法按 batch 维合并")
    if serial_cakekv:
        model.config.decoding_evict = [None] * len(model.config.prefill)
    if tracker is not None:
        tracker.merge(batch_size)
    first = torch.cat(first_tokens, dim=0).to(device)
    first_tokens.clear()
    generated = [first]
    if decode_start_callback is not None:
        decode_start_callback()
    sequence = torch.cat([input_ids, first[:, None]], dim=1)
    # 手写 decode 循环需要扩展 mask；单次 forward 不会更新下一步的 mask。
    for step in range(1, output_length):
        if serial_cakekv:
            mask = torch.cat(
                [attention_mask, attention_mask.new_ones((batch_size, step))],
                dim=1,
            )
        else:
            if step == 1:
                mask = torch.cat(
                    [attention_mask, attention_mask.new_ones((batch_size, 1))],
                    dim=1,
                )
            else:
                mask = torch.cat(
                    [mask, mask.new_ones((batch_size, 1))],
                    dim=1,
                )
        cache_position = torch.arange(sequence.shape[1] - 1, sequence.shape[1], device=device)
        model_inputs = model.prepare_inputs_for_generation(
            sequence,
            past_key_values=cache,
            attention_mask=mask,
            cache_position=cache_position,
            use_cache=True,
            **logits_kwargs,
        )
        if serial_cakekv:
            model_inputs["position_ids"] = cache_position.unsqueeze(0).expand(
                batch_size, -1
            )
        with step_context():
            outputs = model(**model_inputs, return_dict=True)
            next_tokens = outputs.logits[:, -1, :].argmax(dim=-1).to(device)
        generated.append(next_tokens)
        del outputs
        if step + 1 < output_length:
            sequence = torch.cat([sequence, next_tokens[:, None]], dim=1)
    return torch.stack(generated, dim=1)


@torch.inference_mode()
def generate(
    model,
    input_ids,
    attention_mask,
    output_length,
    method="full_attention",
    step_context=nullcontext,
    decode_start_callback=None,
    efficiency_backend=False,
):
    """定长贪心解码；可通过 step_context 观测每次前向。"""
    if efficiency_backend and method == "quest":
        return generate_quest(model, input_ids, output_length, step_context, decode_start_callback)
    if efficiency_backend and method == "clusterkv":
        return generate_clusterkv(model, input_ids, output_length, step_context, decode_start_callback)
    if method in NATIVE_METHODS:
        kwargs = dict(input_ids=input_ids, attention_mask=attention_mask,
                      max_new_tokens=output_length, do_sample=False, num_beams=1)
        if method == "retroinfer":
            output = model.generate(
                **kwargs,
                fixed_output_length=output_length,
                decode_start_callback=decode_start_callback,
                step_context=step_context,
            )
        else:
            previous = model.fixed_output_length
            hooks = {
                "_efficiency_step_context": step_context,
                "_efficiency_decode_start_callback": decode_start_callback,
            }
            missing = object()
            previous_hooks = {name: getattr(model, name, missing) for name in hooks}
            try:
                model.fixed_output_length = output_length
                for name, hook in hooks.items():
                    setattr(model, name, hook)
                output = model.generate(**kwargs)
            finally:
                model.fixed_output_length = previous
                for name, hook in previous_hooks.items():
                    if hook is missing:
                        delattr(model, name)
                    else:
                        setattr(model, name, hook)
        return output[:, input_ids.shape[1]:]

    model_kwargs = dict(attention_mask=attention_mask, use_cache=True,
                        cache_position=torch.arange(input_ids.shape[1], device=input_ids.device))
    if method == "cakekv":
        from cakekv.cake.cake_cache import CakeCache

        model_kwargs["past_key_values"] = CakeCache()
    model_kwargs.update(logits_keep_kwargs(model))
    sequence, generated = input_ids, []
    for step in range(output_length):
        if step == 1 and decode_start_callback is not None:
            decode_start_callback()
        model_inputs = model.prepare_inputs_for_generation(sequence, **model_kwargs)
        with step_context():
            outputs = model(**model_inputs, return_dict=True)
            next_tokens = outputs.logits[:, -1, :].argmax(dim=-1).to(input_ids.device)
        if method == "cakekv" and step == 0:
            from cakekv.cake.cake_cache import initialize_decoding_evictors

            initialize_decoding_evictors(model.config, outputs.past_key_values)
        generated.append(next_tokens)
        if step + 1 < output_length:
            model_kwargs = model._update_model_kwargs_for_generation(outputs, model_kwargs, is_encoder_decoder=False)
            sequence = torch.cat([sequence, next_tokens[:, None]], dim=1)
        del outputs
    return torch.stack(generated, dim=1)


@torch.inference_mode()
def generate_quest(model, input_ids, output_length, step_context=nullcontext,
                   decode_start_callback=None):
    """通过 Quest 原生分页 KV 模型进行贪心解码。"""
    resize = getattr(model, "quest_resize", None)
    if resize is not None:
        # 分页池按本条序列的实际长度分配，避免整轮 sweep 都按最长 prompt 占显存。
        resize(int(input_ids.shape[1]) + int(output_length))
    model.quest_clear()
    past_key_values = None
    sequence = input_ids
    generated = []
    for step in range(output_length):
        if step == 1 and decode_start_callback is not None:
            decode_start_callback()
        with step_context():
            outputs = model(input_ids=sequence, past_key_values=past_key_values,
                            use_cache=True, logits_to_keep=1)
            next_tokens = outputs.logits[:, -1, :].argmax(dim=-1).to(input_ids.device)
        past_key_values = outputs.past_key_values
        generated.append(next_tokens)
        sequence = next_tokens[:, None]
        del outputs
    model.quest_clear()
    return torch.stack(generated, dim=1)


@torch.inference_mode()
def generate_clusterkv(model, input_ids, output_length, step_context=nullcontext,
                       decode_start_callback=None):
    """通过 ClusterKV 原生 kernel cache 进行贪心解码。"""
    model.clusterkv_clear()
    sequence = input_ids
    generated = []
    for step in range(output_length):
        if step == 1 and decode_start_callback is not None:
            decode_start_callback()
        with step_context():
            outputs = model(input_ids=sequence)
            logits = outputs[0]
            next_tokens = logits[:, -1, :].argmax(dim=-1).to(input_ids.device)
        generated.append(next_tokens)
        sequence = next_tokens[:, None]
        del outputs
    model.clusterkv_clear()
    return torch.stack(generated, dim=1)


def verify_serial_prefill(args, model, input_ids, attention_mask, tokens):
    """用一次未计量的批量 prefill 解码做对照，核对串行 prefill 的 token 是否一致。"""
    key = (args.method, input_ids.shape[1], args.input_length)
    if key in _SERIAL_PREFILL_VERIFIED:
        return {}
    _SERIAL_PREFILL_VERIFIED.add(key)
    prepare_sample(args, model, args.input_length)
    try:
        with torch.inference_mode():
            reference = generate(model, input_ids, attention_mask, args.fixed_output_length,
                                 args.method).cpu()
    except torch.cuda.OutOfMemoryError as error:
        # 对照需要批量 prefill 的显存，OOM 恰好说明串行 prefill 有用。
        return {"serial_prefill_verify": "reference_oom",
                "serial_prefill_verify_error": str(error).splitlines()[0][:120]}
    except Exception as error:  # noqa: BLE001 - 对照失败不影响已有测量
        return {"serial_prefill_verify": "reference_error",
                "serial_prefill_verify_error": f"{type(error).__name__}: {error}"[:120]}
    finally:
        gc.collect()
        if input_ids.device.type == "cuda":
            torch.cuda.empty_cache()
    mismatch = int((reference != tokens.cpu()).sum())
    return {"serial_prefill_verify": "match" if mismatch == 0 else "mismatch",
            "serial_prefill_mismatch_tokens": mismatch}


def run_generation(args, model, input_ids, attention_mask, devices, measured, mode, state_paths):
    """按 prefill 模式跑一次生成，返回 (tokens, 监控器列表)。"""
    if args.method == "cakekv":
        reset_cakekv_prefill_state(model)
    memory_monitor = MemoryMonitor(devices) if measured else None
    timer = EfficiencyMeter(devices, input_ids.shape[0], args.fixed_output_length) if measured else None
    monitors = [monitor for monitor in (memory_monitor, timer) if monitor is not None]
    step_context = timer.step if timer else nullcontext
    decode_start_callback = memory_monitor.begin_decode_phase if memory_monitor else None
    with ExitStack() as stack:
        for monitor in monitors:
            stack.enter_context(monitor)
        if mode in {"batched", "serial_kv_compression"}:
            if mode == "serial_kv_compression":
                stack.enter_context(serial_adaptive_compression(model, args.method))
            tokens = generate(model, input_ids, attention_mask, args.fixed_output_length,
                              args.method, step_context, decode_start_callback,
                              efficiency_backend=args.efficiency_backend)
        else:
            if args.method == "cakekv":
                with cakekv_serial_decode_runtime(model):
                    tokens = generate_serial_prefill(
                        model, input_ids, attention_mask, args.fixed_output_length,
                        args.method, step_context, decode_start_callback,
                        state_paths=state_paths,
                    )
            else:
                tokens = generate_serial_prefill(
                    model, input_ids, attention_mask, args.fixed_output_length,
                    args.method, step_context, decode_start_callback,
                    state_paths=state_paths,
                )
    return tokens, monitors


def predict_batch(args, model, tokenizer, batch, input_device, devices, measured=True):
    input_ids, attention_mask, record = prepare_batch(
        batch,
        tokenizer,
        args.input_length,
        input_device,
    )
    native_backend = args.method in NATIVE_METHODS or (
        args.efficiency_backend and args.method in NATIVE_EFFICIENCY_METHODS)
    mode = serial_prefill_mode(args, args.method, len(batch), native_backend)
    state_paths = SERIAL_PREFILL_STATE_METHODS.get(args.method)
    prepare_sample(args, model, args.input_length)
    try:
        # AdaptivePrefillAdapter 已检查 packed cache 结构，无需再额外 prefill 两条样本探测。
        if mode == "serial" and args.method not in ADAPTIVE_METHODS:
            reason = serial_prefill_supported(model, input_ids, attention_mask, mode, args.method)
            if reason is not None:
                # 探测消耗了方法状态，回退前重置一次再走批量 prefill。
                record["serial_prefill_fallback"] = reason
                mode = "batched"
                finish_sample(args, model)
                prepare_sample(args, model, args.input_length)
        try:
            tokens, monitors = run_generation(args, model, input_ids, attention_mask, devices,
                                              measured, mode, state_paths)
        except SerialPrefillUnsupported as error:
            if args.method in ADAPTIVE_METHODS:
                # 自适应方法合并失败应明确报错，不能把串行测试悄悄变为批量测试。
                raise
            # 合并失败时重新计时再跑批量 prefill，避免半次串行 prefill 污染 TTFT。
            record["serial_prefill_fallback"] = str(error)
            mode = "batched"
            finish_sample(args, model)
            prepare_sample(args, model, args.input_length)
            tokens, monitors = run_generation(args, model, input_ids, attention_mask, devices,
                                              measured, mode, state_paths)
        if measured and mode != "batched" and getattr(args, "serial_prefill_verify", False):
            record.update(verify_serial_prefill(args, model, input_ids, attention_mask, tokens))
        for monitor in monitors:
            record.update(monitor.metrics())
        record.update(backend="native_generate" if native_backend else "forward",
                      batch_size=len(batch), input_length=args.input_length,
                      fixed_output_length=args.fixed_output_length, prefill_mode=mode)
        return tokens.cpu(), record
    finally:
        finish_sample(args, model)
        del input_ids, attention_mask
        gc.collect()
        for device in devices:
            with torch.cuda.device(device):
                torch.cuda.empty_cache()


def result_paths(args):
    predictions_dir = (
        args.output_root
        / model_alias(args.model)
        / args.experiment
        / args.method
        / args.task
    )
    return {"predictions": predictions_dir / "pred.json"}


def prediction_records(
    batch,
    decoded,
    round_index,
    input_length,
    output_length,
    prefill_mode=None,
    budget=None,
    threshold=None,
    sparsity=None,
):
    """生成用于核对预测文本的最小记录。"""
    batch_size = len(batch)
    records = [
        make_prediction_record(
            sample_index=sample["index"],
            output=output,
            round_index=round_index,
            batch_size=batch_size,
            input_length=input_length,
            output_length=output_length,
        )
        for sample, output in zip(batch, decoded)
    ]
    if prefill_mode is not None:
        for record in records:
            record["prefill_mode"] = prefill_mode
    if budget is not None:
        for record in records:
            record["budget"] = budget
    if threshold is not None:
        for record in records:
            record["threshold"] = threshold
    if sparsity is not None:
        for record in records:
            record["sparsity"] = sparsity
    return records
