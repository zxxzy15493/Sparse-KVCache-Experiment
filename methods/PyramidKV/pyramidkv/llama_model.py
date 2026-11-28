import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Tuple, Union
import torch.nn.functional as F
import warnings
from transformers.cache_utils import Cache, DynamicCache
from transformers.models.llama.modeling_llama import (
    apply_rotary_pos_emb,
    repeat_kv,
)
from transformers.modeling_outputs import BaseModelOutputWithPast
from transformers.utils import (
    logging,
)
from .pyramidkv_utils import init_pyramidkv, global_kv_len, sdpa_decode_with_form
import math
from flash_attn import flash_attn_func, flash_attn_varlen_func
from flash_attn.bert_padding import index_first_axis, pad_input, unpad_input

logger = logging.get_logger(__name__)


def _flash_attention_forward(
    self, query_states, key_states, value_states, attention_mask, query_length, dropout=0.0, softmax_scale=None
):
    """
    Calls the forward method of Flash Attention - if the input hidden states contain at least one padding token
    first unpad the input, then computes the attention scores and pad the final attention scores.

    Args:
        query_states (`torch.Tensor`):
            Input query states to be passed to Flash Attention API
        key_states (`torch.Tensor`):
            Input key states to be passed to Flash Attention API
        value_states (`torch.Tensor`):
            Input value states to be passed to Flash Attention API
        attention_mask (`torch.Tensor`):
            The padding mask - corresponds to a tensor of size `(batch_size, seq_len)` where 0 stands for the
            position of padding tokens and 1 for the position of non-padding tokens.
        dropout (`float`):
            Attention dropout
        softmax_scale (`float`, *optional*):
            The scaling of QK^T before applying softmax. Default to 1 / sqrt(head_dim)
    """
    if not self._flash_attn_uses_top_left_mask:
        causal = self.is_causal
    else:
        # TODO: Remove the `query_length != 1` check once Flash Attention for RoCm is bumped to 2.1. For details, please see the comment in LlamaFlashAttention2 __init__.
        causal = self.is_causal and query_length != 1

    # Contains at least one padding token in the sequence
    if attention_mask is not None:
        batch_size = query_states.shape[0]
        query_states, key_states, value_states, indices_q, cu_seq_lens, max_seq_lens = self._upad_input(
            query_states, key_states, value_states, attention_mask, query_length
        )

        cu_seqlens_q, cu_seqlens_k = cu_seq_lens
        max_seqlen_in_batch_q, max_seqlen_in_batch_k = max_seq_lens

        attn_output_unpad = flash_attn_varlen_func(
            query_states,
            key_states,
            value_states,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_in_batch_q,
            max_seqlen_k=max_seqlen_in_batch_k,
            dropout_p=dropout,
            softmax_scale=softmax_scale,
            causal=causal,
        )

        attn_output = pad_input(attn_output_unpad, indices_q, batch_size, query_length)
    else:
        attn_output = flash_attn_func(
            query_states, key_states, value_states, dropout, softmax_scale=softmax_scale, causal=causal
        )

    # if self.layer_idx == 0:
    #     import pdb; pdb.set_trace()

    return attn_output


def llama_attn_forward_PyramidKV(
    self,
    hidden_states: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_value: Optional[Cache] = None,
    output_attentions: bool = False,
    use_cache: bool = False,
    cache_position: Optional[torch.LongTensor] = None,
    **kwargs,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
    import time
    past_key_value = kwargs.get("past_key_values", past_key_value)
    position_embeddings = kwargs.get("position_embeddings")
    self.num_heads = getattr(self, "num_heads", self.config.num_attention_heads)
    self.num_key_value_heads = getattr(
        self, "num_key_value_heads", getattr(self.config, "num_key_value_heads", self.num_heads)
    )
    self.num_key_value_groups = getattr(
        self, "num_key_value_groups", self.num_heads // self.num_key_value_heads
    )
    self.hidden_size = getattr(self, "hidden_size", self.config.hidden_size)
    call_start = time.perf_counter()
    tm = getattr(self.config, "_time_manager", None)
    bsz, q_len, _ = hidden_states.size()
    timing = getattr(self, "_cake_timing", None)
    # re-init timing on every prefill or first decode
    if timing is None or q_len > 1:
        timing = {
            "request_start": call_start,
            "prefill_time": 0.0,
            "decode_time": 0.0,
            "decode_steps": 0,
            "ttft": None,
            "tpot": None,
            "latency": None,
        }
        self._cake_timing = timing

    init_pyramidkv(self, num_hidden_layers=self.config.num_hidden_layers)

    if self.config.pretraining_tp > 1:
        key_value_slicing = (self.num_key_value_heads * self.head_dim) // self.config.pretraining_tp
        query_slices = self.q_proj.weight.split(
            (self.num_heads * self.head_dim) // self.config.pretraining_tp, dim=0
        )
        key_slices = self.k_proj.weight.split(key_value_slicing, dim=0)
        value_slices = self.v_proj.weight.split(key_value_slicing, dim=0)

        query_states = [F.linear(hidden_states, query_slices[i]) for i in range(self.config.pretraining_tp)]
        query_states = torch.cat(query_states, dim=-1)

        key_states = [F.linear(hidden_states, key_slices[i]) for i in range(self.config.pretraining_tp)]
        key_states = torch.cat(key_states, dim=-1)

        value_states = [F.linear(hidden_states, value_slices[i]) for i in range(self.config.pretraining_tp)]
        value_states = torch.cat(value_states, dim=-1)

    else:
        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

    query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
    key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
    value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

    kv_seq_len = key_states.shape[-2]
    # if past_key_value is not None:
    #     kv_seq_len += past_key_value.get_usable_length(kv_seq_len, self.layer_idx)
    is_prefill = past_key_value is None or q_len > 1
    if past_key_value is not None:
        if self.layer_idx is None:
            raise ValueError(
                f"The cache structure has changed since version v4.36. If you are using {self.__class__.__name__} "
                "for auto-regressive decoding with k/v caching, please make sure to initialize the attention class "
                "with a layer index."
            )
        if hasattr(self, "kv_seq_len"):
            if self.kv_seq_len != 0:
                kv_seq_len += self.kv_seq_len
            else:
                kv_seq_len += (
                    past_key_value.get_usable_length(kv_seq_len, self.layer_idx)
                    if hasattr(past_key_value, "get_usable_length")
                    else past_key_value.get_seq_length(self.layer_idx)
                )
        else:
            kv_seq_len += (
                past_key_value.get_usable_length(kv_seq_len, self.layer_idx)
                if hasattr(past_key_value, "get_usable_length")
                else past_key_value.get_seq_length(self.layer_idx)
            )

    if position_embeddings is None:
        cos, sin = self.rotary_emb(value_states, position_ids)
    else:
        cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

    if past_key_value is not None:
        # sin and cos are specific to RoPE models; cache_position needed for the static cache
        cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}

        if past_key_value.get_seq_length(self.layer_idx) == 0:
            # ── prefill ──
            self.kv_seq_len = key_states.shape[-2]
            key_states_compress, value_states_compress = self.kv_cluster.update_kv(key_states, query_states, value_states, attention_mask, self.num_key_value_groups, tm=tm)
            if tm is not None:
                tm.record_write_cache_start(self.layer_idx)
            past_key_value.update(key_states_compress, value_states_compress, self.layer_idx, cache_kwargs)
            if tm is not None:
                tm.record_write_cache_end(self.layer_idx)
        else:
            # ── decode ──
            self.kv_seq_len += q_len
            if tm is not None:
                tm.record_write_cache_start(self.layer_idx)
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)
            if tm is not None:
                tm.record_write_cache_end(self.layer_idx)
            if tm is not None:
                tm.record_dec_retrieve_start(self.layer_idx)
                tm.record_dec_retrieve_end(self.layer_idx)
            # Save key/query on kv_cluster for recall tracking (decode path bypasses update_kv)
            self.kv_cluster._recall_key = key_states
            self.kv_cluster._recall_query = query_states

    key_states = repeat_kv(key_states, self.num_key_value_groups)
    value_states = repeat_kv(value_states, self.num_key_value_groups)

    # [attn-form ablation] decode-only switch; retained tokens and their order are unchanged.
    #   0 (default): eager attention at each layer's exact length
    #   1:          native SDPA at each layer's exact length (kernel control)
    #   2:          native SDPA after right-padding every layer's KV to the global max
    #               KV length (uniform form; padded slots are masked out)
    # Padding is compute-only: the KV cache storage is left untouched.
    attn_form = "0"
    if (not is_prefill) and q_len == 1:
        attn_form = os.environ.get("PYRAMIDKV_ATTN_FORM", "0")

    if attn_form in ("1", "2"):
        target_len = key_states.shape[-2]
        if attn_form == "2":
            target_len = global_kv_len(past_key_value, key_states.shape[-2])
        attn_output = sdpa_decode_with_form(
            query_states.transpose(1, 2),
            key_states.transpose(1, 2),
            value_states.transpose(1, 2),
            attention_mask,
            target_len,
        ).transpose(1, 2)
        attn_weights = None
    else:
        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)

        if attention_mask is not None:  # no matter the length, we just slice it
            if attention_mask.dim() == 2:
                key_length = key_states.shape[-2]
                key_padding = attention_mask[:, -key_length:].to(torch.bool)
                query_positions = torch.arange(q_len, device=attn_weights.device) + key_length - q_len
                key_positions = torch.arange(key_length, device=attn_weights.device)
                allowed = key_positions.unsqueeze(0) <= query_positions.unsqueeze(1)
                causal_mask = torch.full(
                    (bsz, 1, q_len, key_length), torch.finfo(attn_weights.dtype).min,
                    device=attn_weights.device, dtype=attn_weights.dtype,
                )
                causal_mask.masked_fill_(allowed[None, None] & key_padding[:, None, None, :], 0)
            else:
                causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
            attn_weights = attn_weights + causal_mask

        # upcast attention to fp32
        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_weights = torch.nan_to_num(attn_weights)
        attn_weights = nn.functional.dropout(attn_weights, p=self.attention_dropout, training=self.training)
        attn_output = torch.matmul(attn_weights, value_states)

    if attn_output.size() != (bsz, self.num_heads, q_len, self.head_dim):
        raise ValueError(
            f"`attn_output` should be of size {(bsz, self.num_heads, q_len, self.head_dim)}, but is"
            f" {attn_output.size()}"
        )

    attn_output = attn_output.transpose(1, 2).contiguous()

    attn_output = attn_output.reshape(bsz, q_len, self.hidden_size)

    if self.config.pretraining_tp > 1:
        attn_output = attn_output.split(self.hidden_size // self.config.pretraining_tp, dim=2)
        o_proj_slices = self.o_proj.weight.split(self.hidden_size // self.config.pretraining_tp, dim=1)
        attn_output = sum([F.linear(attn_output[i], o_proj_slices[i]) for i in range(self.config.pretraining_tp)])
    else:
        attn_output = self.o_proj(attn_output)

    if not output_attentions:
        attn_weights = None

    # efficiency stats
    if is_prefill:
        timing["prefill_time"] = time.perf_counter() - call_start
        if timing["ttft"] is None:
            timing["ttft"] = time.perf_counter() - timing["request_start"]
        timing["latency"] = time.perf_counter() - timing["request_start"]
    else:
        decode_t = time.perf_counter() - call_start
        timing["decode_time"] += decode_t
        timing["decode_steps"] += 1
        if timing["ttft"] is None:
            timing["ttft"] = time.perf_counter() - timing["request_start"]
        timing["latency"] = time.perf_counter() - timing["request_start"]
        timing["tpot"] = timing["decode_time"] / max(timing["decode_steps"], 1)

    return attn_output, attn_weights



def llama_flash_attn2_forward_PyramidKV(
    self,
    hidden_states: torch.Tensor,
    attention_mask: Optional[torch.LongTensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_value: Optional[Cache] = None,
    output_attentions: bool = False,
    use_cache: bool = False,
    **kwargs,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
    tm = getattr(getattr(self, "config", None), "_time_manager", None)
    init_pyramidkv(self, num_hidden_layers=self.config.num_hidden_layers)
    self.num_heads = getattr(self, "num_heads", self.config.num_attention_heads)
    self.num_key_value_heads = getattr(
        self, "num_key_value_heads", getattr(self.config, "num_key_value_heads", self.num_heads)
    )
    self.num_key_value_groups = getattr(
        self, "num_key_value_groups", self.num_heads // self.num_key_value_heads
    )
    self.hidden_size = getattr(self, "hidden_size", self.config.hidden_size)
    # 4.57 compat: the decoder layer passes 'past_key_values' (new name),
    # but this function's parameter is 'past_key_value' (old name).
    past_key_value = kwargs.get("past_key_values", past_key_value)
    # LlamaFlashAttention2 attention does not support output_attentions
    if "padding_mask" in kwargs:
        warnings.warn(
            "Passing `padding_mask` is deprecated and will be removed in v4.37. Please make sure use `attention_mask` instead.`"
        )

        # overwrite attention_mask with padding_mask
        attention_mask = kwargs.pop("padding_mask")

    output_attentions = False

    bsz, q_len, _ = hidden_states.size()

    if tm is not None:
        tm.record_qkv_proj_start(self.layer_idx)
    query_states = self.q_proj(hidden_states)
    key_states = self.k_proj(hidden_states)
    value_states = self.v_proj(hidden_states)
    if tm is not None:
        tm.record_qkv_proj_end(self.layer_idx)

    # Flash attention requires the input to have the shape
    # batch_size x seq_length x head_dim x hidden_dim
    # therefore we just need to keep the original shape
    query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
    key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
    value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

    kv_seq_len = key_states.shape[-2]
    # if past_key_value is not None:
    #     kv_seq_len += past_key_value.get_usable_length(kv_seq_len, self.layer_idx)
    if past_key_value is not None:
        if self.layer_idx is None:
            raise ValueError(
                f"The cache structure has changed since version v4.36. If you are using {self.__class__.__name__} "
                "for auto-regressive decoding with k/v caching, please make sure to initialize the attention class "
                "with a layer index."
            )
        if hasattr(self, "kv_seq_len"):
            if self.kv_seq_len != 0:
                kv_seq_len += self.kv_seq_len
            else:
                kv_seq_len += past_key_value.get_seq_length(self.layer_idx)
        else:
            kv_seq_len += past_key_value.get_seq_length(self.layer_idx)

    position_embeddings = kwargs.get("position_embeddings")
    if position_embeddings is None:
        cos, sin = self.rotary_emb(value_states, position_ids)
    else:
        cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids)

    if past_key_value is not None:
        cache_kwargs = {"sin": sin, "cos": cos, "cache_position": kwargs.get("cache_position")}  # Specific to RoPE models
        # key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)
        # print('kv_seq_len:', kv_seq_len)
        # print('key_states.shape:', key_states.shape)

        # print(f"self.layer_idx {self.layer_idx}")
        # print(f"key_states {key_states.device}")
        # print(f"value_states {value_states.device}")

        # if self.layer_idx < len(past_key_value.key_cache):
        #     for index in range(len(past_key_value.key_cache)):
        #         print(f"past_key_value.key_cache[{index}] {past_key_value.key_cache[index].device}")
        #         print(f"past_key_value.value_cache[{index}] {past_key_value.value_cache[index].device}")

        if past_key_value.get_seq_length(self.layer_idx) == 0:
            # ── prefill ──
            self.kv_seq_len = key_states.shape[-2]
            key_states_compress, value_states_compress = self.kv_cluster.update_kv(key_states, query_states, value_states, attention_mask, self.num_key_value_groups, tm=tm)
            if tm is not None:
                tm.record_write_cache_start(self.layer_idx)
            past_key_value.update(key_states_compress, value_states_compress, self.layer_idx, cache_kwargs)
            if tm is not None:
                tm.record_write_cache_end(self.layer_idx)
        else:
            # ── decode ──
            self.kv_seq_len += q_len
            if tm is not None:
                tm.record_write_cache_start(self.layer_idx)
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)
            if tm is not None:
                tm.record_write_cache_end(self.layer_idx)
            if tm is not None:
                tm.record_dec_retrieve_start(self.layer_idx)
                tm.record_dec_retrieve_end(self.layer_idx)

    key_states = repeat_kv(key_states, self.num_key_value_groups)
    value_states = repeat_kv(value_states, self.num_key_value_groups)

    # TODO: These transpose are quite inefficient but Flash Attention requires the layout [batch_size, sequence_length, num_heads, head_dim]. We would need to refactor the KV cache
    # to be able to avoid many of these transpose/reshape/view.
    query_states = query_states.transpose(1, 2)
    key_states = key_states.transpose(1, 2)
    value_states = value_states.transpose(1, 2)

    dropout_rate = self.attention_dropout if self.training else 0.0

    # In PEFT, usually we cast the layer norms in float32 for training stability reasons
    # therefore the input hidden states gets silently casted in float32. Hence, we need
    # cast them back in the correct dtype just to be sure everything works as expected.
    # This might slowdown training & inference so it is recommended to not cast the LayerNorms
    # in fp32. (LlamaRMSNorm handles it correctly)

    input_dtype = query_states.dtype
    if input_dtype == torch.float32:
        if torch.is_autocast_enabled():
            target_dtype = torch.get_autocast_gpu_dtype()
        # Handle the case where the model is quantized
        elif hasattr(self.config, "_pre_quantization_dtype"):
            target_dtype = self.config._pre_quantization_dtype
        else:
            target_dtype = self.q_proj.weight.dtype

        logger.warning_once(
            f"The input hidden states seems to be silently casted in float32, this might be related to"
            f" the fact you have upcasted embedding or layer norm layers in float32. We will cast back the input in"
            f" {target_dtype}."
        )

        query_states = query_states.to(target_dtype)
        key_states = key_states.to(target_dtype)
        value_states = value_states.to(target_dtype)

    is_prefill = q_len > 1
    if tm is not None:
        if is_prefill:
            tm.record_pref_pure_start(self.layer_idx)
        else:
            tm.record_dec_pure_start(self.layer_idx)
    # [attn-form ablation] Decode-only switch that changes only the *shape* of the
    # attention computation (retained tokens and their order stay identical):
    #   0 (default): original flash attention at each layer's exact length
    #   1:          native SDPA at each layer's exact length
    #   2:          native SDPA after right-padding every layer's KV to the global
    #               max KV length (uniform form; padded slots are masked out)
    # Padding is compute-only: the KV cache storage is left untouched.
    attn_form = "0"
    if (not is_prefill) and q_len == 1:
        attn_form = os.environ.get("PYRAMIDKV_ATTN_FORM", "0")
    if attn_form == "1":
        attn_output = sdpa_decode_with_form(
            query_states, key_states, value_states, attention_mask, key_states.shape[1]
        )
    elif attn_form == "2":
        target_len = global_kv_len(past_key_value, key_states.shape[1])
        if target_len > key_states.shape[1]:
            pad = target_len - key_states.shape[1]
            key_states = torch.cat(
                [key_states, key_states.new_zeros(bsz, pad, self.num_heads, self.head_dim)],
                dim=1,
            )
            value_states = torch.cat(
                [value_states, value_states.new_zeros(bsz, pad, self.num_heads, self.head_dim)],
                dim=1,
            )
        # Same flash_attn_func as state 0; causal=True for q_len=1 decode
        # lets q[0] attend to k[0..target_len-1]; padded zero slots contribute 0.
        attn_output = flash_attn_func(
            query_states, key_states, value_states, dropout_p=dropout_rate, causal=True
        )
    else:
        attn_output = flash_attn_func(
            query_states, key_states, value_states, dropout_p=dropout_rate, causal=True
        )
    if tm is not None:
        if is_prefill:
            tm.record_pref_pure_end(self.layer_idx)
        else:
            tm.record_dec_pure_end(self.layer_idx)

    attn_output = attn_output.reshape(bsz, q_len, self.hidden_size).contiguous()
    if tm is not None:
        tm.record_o_proj_start(self.layer_idx)
    attn_output = self.o_proj(attn_output)
    if tm is not None:
        tm.record_o_proj_end(self.layer_idx)

    if not output_attentions:
        attn_weights = None

    return attn_output, attn_weights

from transformers.cache_utils import StaticCache
from transformers.masking_utils import create_causal_mask

def prepare_inputs_for_generation_llama_new(
        self,
        input_ids,
        past_key_values=None,
        attention_mask=None,
        inputs_embeds=None,
        cache_position=None,
        position_ids=None,
        use_cache=True,
        **kwargs,
    ):
        num_logits_to_keep = kwargs.get("num_logits_to_keep", None)
        cache_len = (
            past_key_values.get_seq_length()
            if past_key_values is not None
            else 0
        )
        if cache_len == 0:
            for layer in self.model.layers:
                layer.self_attn.kv_seq_len = 0

        # If we have cache: let's slice `input_ids` through `cache_position`, to keep only the unprocessed tokens
        # Exception 1: when passing input_embeds, input_ids may be missing entries
        # Exception 2: some generation methods do special slicing of input_ids, so we don't need to do it here
        if past_key_values is not None:
            if inputs_embeds is not None:  # Exception 1
                input_ids = input_ids[:, -cache_position.shape[0] :]
            elif input_ids.shape[1] != cache_position.shape[0]:  # Default case (the "else", a no op, is Exception 2)
                input_ids = input_ids[:, cache_position]

        if attention_mask is not None and position_ids is None:
            # create position_ids on the fly for batch generation
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids.masked_fill_(attention_mask == 0, 1)
            if past_key_values:
                position_ids = position_ids[:, -input_ids.shape[1] :]

                # This `clone` call is needed to avoid recapturing cuda graphs with `torch.compile`'s  `mode="reduce-overhead`, as otherwise the input `position_ids` would have various stride during the decoding. Here, simply using `.contiguous()` is not sufficient as in the batch size = 1 case, `position_ids` is already contiguous but with varying stride which retriggers a capture.
                position_ids = position_ids.clone(memory_format=torch.contiguous_format)

        # if `inputs_embeds` are passed, we only want to use them in the 1st generation step
        if inputs_embeds is not None and cache_position[0] == 0:
            model_inputs = {"inputs_embeds": inputs_embeds, "input_ids": None}
        else:
            # The clone here is for the same reason as for `position_ids`.
            model_inputs = {"input_ids": input_ids.clone(memory_format=torch.contiguous_format), "inputs_embeds": None}

        if isinstance(past_key_values, StaticCache) and attention_mask.ndim == 2:
            if model_inputs["inputs_embeds"] is not None:
                batch_size, sequence_length, _ = model_inputs["inputs_embeds"].shape
                device = model_inputs["inputs_embeds"].device
            else:
                batch_size, sequence_length = model_inputs["input_ids"].shape
                device = model_inputs["input_ids"].device

            input_embeds = model_inputs["inputs_embeds"]
            if input_embeds is None:
                input_embeds = self.model.embed_tokens(model_inputs["input_ids"])
            attention_mask = create_causal_mask(
                config=self.config,
                input_embeds=input_embeds,
                attention_mask=attention_mask,
                cache_position=cache_position,
                past_key_values=past_key_values,
                position_ids=position_ids,
            )

        # import pdb;pdb.set_trace()

        model_inputs.update(
            {
                "position_ids": position_ids,
                "cache_position": cache_position,
                "past_key_values": past_key_values,
                "use_cache": use_cache,
                "attention_mask": attention_mask,
            }
        )
        # Translate num_logits_to_keep → logits_to_keep (the actual CausalLM.forward arg in 4.57+),
        # and force logits_to_keep=1 during prefill to avoid the full [bsz,seq,vocab] logits tensor.
        if num_logits_to_keep is not None:
            model_inputs["num_logits_to_keep"] = num_logits_to_keep
            model_inputs["logits_to_keep"] = num_logits_to_keep
        else:
            model_inputs["num_logits_to_keep"] = 1
            model_inputs["logits_to_keep"] = 1
        return model_inputs


def prepare_inputs_for_generation_llama(
    self, input_ids, past_key_values=None, attention_mask=None, inputs_embeds=None, **kwargs
):
    if past_key_values is None:
        for layer in self.model.layers:
            layer.self_attn.kv_seq_len = 0
    if past_key_values is not None:
        if isinstance(past_key_values, Cache):
            cache_length = past_key_values.get_seq_length()
            past_length = past_key_values.seen_tokens
            max_cache_length = past_key_values.get_max_length()
        else:
            # cache_length = past_length = past_key_values[0][0].shape[2]
            # max_cache_length = None
            cache_length = past_length = self.model.layers[0].self_attn.kv_seq_len
            max_cache_length = None
        # Keep only the unprocessed tokens:
        # 1 - If the length of the attention_mask exceeds the length of input_ids, then we are in a setting where
        # some of the inputs are exclusively passed as part of the cache (e.g. when passing input_embeds as
        # input)
        if attention_mask is not None and attention_mask.shape[1] > input_ids.shape[1]:
            input_ids = input_ids[:, -(attention_mask.shape[1] - past_length) :]
        # 2 - If the past_length is smaller than input_ids', then input_ids holds all input tokens. We can discard
        # input_ids based on the past_length.
        elif past_length < input_ids.shape[1]:
            input_ids = input_ids[:, past_length:]



        # 3 - Otherwise (past_length >= input_ids.shape[1]), let's assume input_ids only has unprocessed tokens.

        # If we are about to go beyond the maximum cache length, we need to crop the input attention mask.
        if (
            max_cache_length is not None
            and attention_mask is not None
            and cache_length + input_ids.shape[1] > max_cache_length
        ):
            attention_mask = attention_mask[:, -max_cache_length:]

    position_ids = kwargs.get("position_ids", None)
    if attention_mask is not None and position_ids is None:
        # create position_ids on the fly for batch generation
        position_ids = attention_mask.long().cumsum(-1) - 1
        position_ids.masked_fill_(attention_mask == 0, 1)
        if past_key_values:



            position_ids = position_ids[:, -input_ids.shape[1] :]

    # if `inputs_embeds` are passed, we only want to use them in the 1st generation step
    if inputs_embeds is not None and past_key_values is None:
        model_inputs = {"inputs_embeds": inputs_embeds}
    else:
        model_inputs = {"input_ids": input_ids}

    model_inputs.update(
        {
            "position_ids": position_ids,
            "past_key_values": past_key_values,
            "use_cache": kwargs.get("use_cache"),
            "attention_mask": attention_mask,
        }
    )
    return model_inputs
