"""Modern blocksparse DuoAttention gate training for dense Qwen2 models."""

from transformers.models.qwen2.modeling_qwen2 import (
    Qwen2ForCausalLM,
    Qwen2Model,
    apply_rotary_pos_emb,
)

from . import qwen_training as _training


# Retain the model-specific forward names for external patch users.
qwen2_duo_attention_forward_two_way = _training.qwen_duo_attention_forward_two_way
qwen2_duo_model_forward = _training.qwen_duo_model_forward
qwen2_duo_mlp_forward = _training.qwen_duo_mlp_forward


def _get_backbone(model):
    if isinstance(model, Qwen2ForCausalLM):
        return model.model
    if isinstance(model, Qwen2Model):
        return model
    raise ValueError("Expected a dense Qwen2ForCausalLM or Qwen2Model")


def enable_qwen2_duo_attention_training(
    model,
    sink_size,
    recent_size,
    max_length,
    initial_value=1.00,
    enable_ulysses_attention=False,
    streaming_attn_implementation="blocksparse",
    ffn_chunk_size=0,
):
    return _training.enable_qwen_duo_attention_training(
        _get_backbone(model), sink_size, recent_size, max_length,
        initial_value=initial_value,
        enable_ulysses_attention=enable_ulysses_attention,
        streaming_attn_implementation=streaming_attn_implementation,
        ffn_chunk_size=ffn_chunk_size,
        rotary_fn=apply_rotary_pos_emb,
    )


def get_qwen2_full_attention_heads(model):
    return _training.get_qwen_full_attention_heads(_get_backbone(model))


def set_qwen2_full_attention_heads(model, full_attention_heads):
    _training.set_qwen_full_attention_heads(_get_backbone(model), full_attention_heads)
    return model


def map_qwen2_full_attention_heads(model, func):
    return _training.map_qwen_full_attention_heads(_get_backbone(model), func)
