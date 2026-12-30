


def enable_keyformer(model, args):
    model.config.key_size = args.key_size
    model.config.recent_size = args.recent_size
    model.config.kv_score_chunk_size = getattr(args, "kv_score_chunk_size", 128)
    if "llama" in model.config.model_type:
        k_seq_dim = v_seq_dim = 2
        from .modify_llama import enable_llama_pos_shift_attention
        enable_llama_pos_shift_attention(model)
    elif model.config.model_type == "qwen3":
        k_seq_dim = v_seq_dim = 2
        from .modify_qwen3 import enable_qwen_pos_shift_attention
        enable_qwen_pos_shift_attention(model)
    elif "qwen" in model.config.model_type:
        k_seq_dim = v_seq_dim = 2
        from .modify_qwen import enable_qwen_pos_shift_attention
        enable_qwen_pos_shift_attention(model)
    elif "glm" in model.config.model_type:
        k_seq_dim = v_seq_dim = 2
        from .modify_glm import enable_glm_pos_shift_attention
        enable_glm_pos_shift_attention(model)
    else:
        raise ValueError(f"got {model.config.model_type}")
