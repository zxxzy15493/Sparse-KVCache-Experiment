"""Adapt AdaKV and HeadKV to serial prefill for efficiency experiments."""

import torch


ADAPTIVE_METHODS = frozenset({"adakv", "headkv"})


def rebuild_decode_metadata(cluster, lengths):
    """Rebuild varlen decode metadata from lengths in [sample, head] order."""
    lengths = lengths.to(dtype=torch.int32)
    cluster.head_lens = lengths
    cluster.klen_sum = int(lengths.sum().item())
    cluster.max_seqlen_k = int(lengths.max().item())
    cluster.cu_headlens = torch.cumsum(lengths, dim=0, dtype=torch.int32)
    cluster.cu_klen = torch.cat([lengths.new_zeros(1), cluster.cu_headlens])
    head_count = lengths.numel()
    cluster.layer_qlens = torch.ones_like(lengths)
    cluster.qlen_sum = head_count
    cluster.cu_qlen = torch.arange(
        head_count + 1, dtype=torch.int32, device=lengths.device
    )
    cluster.cu_offset = cluster.cu_qlen.clone()
    cluster.cu_head_offset = cluster.cu_qlen[1:].clone()


class AdaptivePrefillAdapter:
    """Merge packed KV in [sample, head] order and restore batched decode metadata."""

    def __init__(self, model):
        self.attentions = sorted(
            (
                module
                for module in model.modules()
                if hasattr(module, "q_proj") and hasattr(module, "layer_idx")
            ),
            key=lambda module: module.layer_idx,
        )
        self.sample_lengths = []

    def reset_sample(self):
        # Clear the previous sample's cache lengths before the next prefill.
        for attention in self.attentions:
            attention.kv_seq_len = 0

    def capture(self):
        # Save each sample's metadata before the next prefill overwrites it.
        self.sample_lengths.append([
            attention.kv_cluster.head_lens.clone()
            for attention in self.attentions
        ])

    def merge(self, caches):
        if not caches or len(caches) != len(self.sample_lengths):
            return None
        layer_count = len(self.attentions)
        if not layer_count:
            return None
        for cache in caches:
            if len(getattr(cache, "key_cache", ())) != layer_count:
                return None
            if len(getattr(cache, "value_cache", ())) != layer_count:
                return None
        seen_tokens = [cache.get_seq_length() for cache in caches]
        if len(set(seen_tokens)) != 1:
            return None

        # Validate every layer before changing any source cache.
        for layer_index, attention in enumerate(self.attentions):
            if attention.layer_idx != layer_index:
                return None
            first_key = caches[0].key_cache[layer_index]
            if not torch.is_tensor(first_key) or first_key.ndim != 2:
                return None
            for sample_index, cache in enumerate(caches):
                key = cache.key_cache[layer_index]
                value = cache.value_cache[layer_index]
                lengths = self.sample_lengths[sample_index][layer_index]
                if not torch.is_tensor(key) or not torch.is_tensor(value):
                    return None
                if key.ndim != 2 or value.shape != key.shape:
                    return None
                if key.shape[1] != first_key.shape[1]:
                    return None
                if key.device != first_key.device or key.dtype != first_key.dtype:
                    return None
                if value.device != key.device or value.dtype != key.dtype:
                    return None
                if lengths.ndim != 1 or lengths.numel() != attention.num_heads:
                    return None
                if int(lengths.sum().item()) != key.shape[0]:
                    return None

        merged = caches[0]
        for layer_index, attention in enumerate(self.attentions):
            # Release each layer's source tensors after merging that layer.
            for name in ("key_cache", "value_cache"):
                parts = [getattr(cache, name)[layer_index] for cache in caches]
                combined = torch.cat(parts, dim=0)
                for cache in caches:
                    getattr(cache, name)[layer_index] = None
                parts.clear()
                getattr(merged, name)[layer_index] = combined

            lengths = torch.cat([
                sample[layer_index] for sample in self.sample_lengths
            ])
            rebuild_decode_metadata(attention.kv_cluster, lengths)
            attention.kv_seq_len = seen_tokens[0]
        self.sample_lengths.clear()
        return merged


def adaptive_prefill_adapter(model, method):
    if method in ADAPTIVE_METHODS:
        return AdaptivePrefillAdapter(model)
    return None
