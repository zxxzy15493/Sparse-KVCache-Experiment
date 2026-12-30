import types
from transformers.models.llama.modeling_llama import LlamaAttention
from transformers.models.qwen2.modeling_qwen2 import Qwen2Attention
from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention
from transformers.generation import GenerationMixin
from accuracy.quest_attention import forward_quest, forward_quest_glm
from accuracy.cluster_attention import forward_cluster, forward_cluster_glm, apply_cluster_config
from transformers import PreTrainedModel
global layer_id
layer_id = 32


def _supports_default_dynamic_cache(self):
    return False


def _extract_glm_past_from_model_output(self, outputs):
    return "past_key_values", outputs.past_key_values


def parse_common_args(parser):
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=[
            "llama3-8b-chat-4k",
            "llama3-8b-chat-8k",
            "llama3.1-8b-chat-4k",
            "llama3.1-8b-chat-8k",
            "llama3.1-8b-chat-32k",
            "qwen2.5-7b-chat-32k",
            "qwen3-4b-chat-32k",
            "qwen3-8b-chat-32k",
            "glm4-9b-chat-4k",
            "glm4-9b-chat-8k",
            "glm4-9b-chat-32k",
            "glm4-9b-chat-1m"
        ],
    )
    parser.add_argument("--token_budget", type=int, default=1024)

    parser.add_argument("--chunk_size", type=int, default=16)
    parser.add_argument("--quest", action="store_true", help="Enable Quest Attention")

    parser.add_argument("--sink", type=int, default=16)
    parser.add_argument("--cluster", action="store_true", help="Enable ClusterKV Attention")
    parser.add_argument("--head_sel", type=str, choices=["truc", "pad"], default="truc",
                        help="truncate or pad for different heads to make same selection budget")
    parser.add_argument("--balance", action="store_true", help="Use Balanced KMeans")
    parser.add_argument("--nlist", type=int, default=400, help="Number of clusters")
    parser.add_argument("--fit_iter", type=int, default=20, help="Max steps for clustering")
    parser.add_argument("--gqa_policy", type=str, choices=["qavg"], default=None)
    parser.add_argument("--dist_t", type=str, 
                        choices=["cosine", "inner_product", "l2", "l1", "euclidean", 
                                 "chebyshev", "canberra"], 
                        default="cosine", help="Distance for clustering")

    parser.add_argument("--cache_steps", type=int, default=0, 
                        help="Stat cache hit rate of recent steps")
    parser.add_argument("--topk_stat", action="store_true", help="Stat hit rate of TopK tokens")
    return parser


def enable_attention_eval(model_name, model, args):
    is_glm = "glm4" in model_name or "glm-" in model_name
    if is_glm and isinstance(model, PreTrainedModel):
        if not hasattr(model, "generate"):
            model.generate = types.MethodType(GenerationMixin.generate, model)
        if not hasattr(model, "_extract_past_from_model_output"):
            model._extract_past_from_model_output = types.MethodType(
                _extract_glm_past_from_model_output, model
            )
        # The remote ChatGLM forward path expects legacy tuple caches.
        model._supports_default_dynamic_cache = types.MethodType(
            _supports_default_dynamic_cache, model
        )

    for name, module in reversed(model._modules.items()):
        if len(list(module.children())) > 0:
            enable_attention_eval(model_name, module, args)
        # print(module.__class__.__name__)
        global layer_id
        if isinstance(model, PreTrainedModel):
            pass
        if isinstance(module, LlamaAttention):
            layer_id -= 1
            module.layer_id = module.layer_idx
            module.num_heads = module.config.num_attention_heads
            module.num_key_value_heads = module.config.num_key_value_heads
            module.num_key_value_groups = module.num_heads // module.num_key_value_heads
            module.flash_forward = module.forward
            module.cache_steps = args.cache_steps
            module.token_budget = args.token_budget
            module.chunk_size = args.chunk_size
            module.cluster_cache = None
            module.prompt_len = 0
            if args.quest:
                module.forward = types.MethodType(forward_quest, module)
                module.gen = False
            elif args.cluster:
                module.forward = types.MethodType(forward_cluster, module)
                apply_cluster_config(module, args)
            module.topk_stat = True if args.topk_stat else False
        
        elif "qwen" in model_name and isinstance(module, (Qwen2Attention, Qwen3Attention)):
            layer_id -= 1
            module.layer_id = module.layer_idx  # for forward_cluster
            # Transformers 4.57 derives these from the projection shape instead
            # of exposing the legacy attributes used by ClusterKV.
            module.num_heads = module.config.num_attention_heads
            module.num_key_value_heads = module.config.num_key_value_heads
            module.num_key_value_groups = module.num_heads // module.num_key_value_heads
            module.flash_forward = module.forward
            module.cache_steps = args.cache_steps
            module.token_budget = args.token_budget
            module.chunk_size = args.chunk_size
            module.cluster_cache = None
            module.prompt_len = 0
            if args.cluster:
                module.forward = types.MethodType(forward_cluster, module)
                apply_cluster_config(module, args)
            module.topk_stat = True if args.topk_stat else False

        elif ("glm4" in model_name or "glm-" in model_name) and module.__class__.__name__ == "SelfAttention":
            module.flash_forward = module.forward
            module.cache_steps = args.cache_steps
            module.token_budget = args.token_budget
            module.chunk_size = args.chunk_size
            module.cluster_cache = None
            if args.quest:
                module.forward = types.MethodType(forward_quest_glm, module)
                module.gen = False
            elif args.cluster:
                module.forward = types.MethodType(forward_cluster_glm, module)
                apply_cluster_config(module, args)
            module.topk_stat = True if args.topk_stat else False


def get_config_output_affix(args):
    config_affix = ''
    if args.quest:
        if args.chunk_size == 16:
            config_affix = f"-{args.token_budget}"
        else:
            config_affix = f"-{args.token_budget}c{args.chunk_size}"
    elif args.cluster:
        km_id = ("h" + args.head_sel + ("b" if args.balance else "") 
                 + str(args.nlist) + f"fi{args.fit_iter}")
        if args.sink > 0:
            km_id += f"sink{args.sink}"
        config_affix = f"-{km_id}_{args.token_budget}"
    return config_affix
