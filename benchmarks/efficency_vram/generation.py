"""Generation for long-context latency and GPU memory measurements."""

from __future__ import annotations

import gc
import inspect
import json
import math
from contextlib import ExitStack, contextmanager, nullcontext
from itertools import islice

import torch

from benchmarks.common import model_alias
from benchmarks.efficency_vram.metrics import EfficiencyMeter
from benchmarks.efficency_vram.metrics import MemoryMonitor
from benchmarks.efficency_vram.report import make_prediction_record
from benchmarks.efficency_vram.adaptive import (
    ADAPTIVE_METHODS,
    adaptive_prefill_adapter,
)


NATIVE_METHODS = {"retroinfer", "magicpig"}
# The native Quest and ClusterKV efficiency backends handle one request at a time.
NATIVE_EFFICIENCY_METHODS = {"quest", "clusterkv"}

# These methods can prefill one request at a time and merge their caches for batched decode.
# TTFT includes prefill for every request in the batch.
SERIAL_PREFILL_CACHE_METHODS = frozenset({
    "full_attention", "snapkv", "streaming", "pyramidkv", "headkv", "adakv",
    "duo-attention", "flexprefill", "minference", "sparq", "xattention",
})
# Merge per-sample attention state along with the caches for these methods.
SERIAL_PREFILL_STATE_METHODS = {
    "h2o": (("kv_cache", "hh_score"),),
    "keyformer": (("kv_cache", "key_score"), ("kv_cache_evictor", "key_score")),
    "cakekv": (),
}
# Use batched prefill for native generators and PQCache methods with separate KV or score state.
SERIAL_PREFILL_BATCH_ONLY_METHODS = frozenset(NATIVE_METHODS) | frozenset({
    "pqcache", "topk", "topk32", "topp", "topp32",
})

class SerialPrefillUnsupported(RuntimeError):
    """The per-sample caches cannot be merged into a batch."""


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
        # Reset CakeKV flags because prefill mutates them.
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
    """Select the prefill mode for this batch."""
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
            # ChatGLM has a different QKV interface from Llama and Qwen.
            return "batched"
        # Run full prefill per request, then merge packed KV and head metadata.
        return "serial"
    if method in SERIAL_PREFILL_CACHE_METHODS or policy == "on":
        return "serial"
    return "batched"


def logits_keep_kwargs(model):
    """Request logits only for the final position when supported."""
    parameters = inspect.signature(model.forward).parameters
    for name in ("logits_to_keep", "num_logits_to_keep"):
        if name in parameters:
            return {name: 1}
    return {}


def merge_sample_caches(caches):
    """Merge per-sample caches along the batch dimension, or return None for an unsupported layout.

    Release the source tensors one layer at a time as each merged layer is built.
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
    """Pad each CakeKV cache layer to a common length for batched decode."""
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
    """Build batched decode masks for CakeKV's padded cache layers."""
    positions = torch.arange(sequence_length, device=device)
    valid_lengths = cache.serial_layer_lengths[layer_idx, :].to(device=device)
    mask = positions.unsqueeze(0) < valid_lengths.unsqueeze(1)
    mask |= (positions >= cache.serial_layer_padded_lengths[layer_idx]).unsqueeze(0)
    return mask


def reset_cakekv_prefill_state(model):
    """Reset CakeKV's prefill flags.

    CakeKV clears the per-layer flag after evicting KV in prefill. Reset it before
    each request so that warmup and measurement rounds apply the same eviction.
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
    """Install per-layer decode masks for CakeKV on Llama and Qwen2."""
    core_model = getattr(model, "model", None)
    layers = getattr(core_model, "layers", None)
    if core_model is None or not layers:
        raise SerialPrefillUnsupported("CakeKV serial prefill requires Llama or Qwen2 decoder layers")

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
    """Collect attention scores from each prefill and merge them before batched decode."""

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
    """Prefill each request, merge the caches, and decode the batch."""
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
        # Time serial prefill for the whole batch as the first step.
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
        raise SerialPrefillUnsupported("The per-sample caches cannot be merged into a batch")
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
    # Extend the attention mask for the next decode step.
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
    """Run fixed-length greedy decoding with optional per-step measurement."""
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
    """Run greedy decoding with Quest's native paged KV cache."""
    resize = getattr(model, "quest_resize", None)
    if resize is not None:
        # Size the page pool for the current sequence length.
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
    """Run greedy decoding with ClusterKV's native cache kernels."""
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


def run_generation(args, model, input_ids, attention_mask, devices, measured, mode, state_paths):
    """Generate tokens using the selected prefill mode and return the monitors."""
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
        if mode == "batched":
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
        try:
            tokens, monitors = run_generation(args, model, input_ids, attention_mask, devices,
                                              measured, mode, state_paths)
        except SerialPrefillUnsupported as error:
            if args.method in ADAPTIVE_METHODS:
                # Report merge failures for AdaKV and HeadKV.
                raise
            # Use a fresh timer for the fallback to batched prefill.
            record["serial_prefill_fallback"] = str(error)
            mode = "batched"
            finish_sample(args, model)
            prepare_sample(args, model, args.input_length)
            tokens, monitors = run_generation(args, model, input_ids, attention_mask, devices,
                                              measured, mode, state_paths)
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
    """Build records for the generated text and its run parameters."""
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
