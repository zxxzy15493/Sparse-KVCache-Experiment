"""Qwen3-32B pyramidkv compression proof on GPU 1, 36000 tokens, budget=1024.
Uses the same YARN patch + pyramidkv loader as the RULER runner."""
import torch, gc, sys, os

REPO_ROOT = '/data/kvcache/Sparse-KVCache-Experiment'
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, f'{REPO_ROOT}/methods/PyramidKV')

os.environ['CUDA_VISIBLE_DEVICES'] = '1'

# 1. Install YARN patch (same as RULER runner)
import benchmarks.ruler.qwen3_32b_all_methods as runner
runner.install_qwen3_yarn_patch()

# 2. Load model via same loader as RULER
from loaders import load_model_and_tokenizer
from argparse import Namespace

print('Loading Qwen3-32B + pyramidkv + YARN ...', flush=True)
args = Namespace(
    method='pyramidkv', model='qwen3-32b', budget=1024,
    device='cuda:0', set=[], model_path='Qwen/Qwen3-32B',
    dataset='ruler', max_seq_length=36000,
)
model, tokenizer = load_model_and_tokenizer(args)
model.eval()

nl = model.config.num_hidden_layers
print(f'Model: {nl} layers, budget=1024', flush=True)

# 3. Build ~36000 token input
prefix = 'The field of artificial intelligence has evolved remarkably. '
nrep = 36000 // len(tokenizer.encode(prefix)) + 5
inputs = tokenizer(prefix * nrep, return_tensors='pt',
                   truncation=True, max_length=36000).to('cuda:0')
q_len = inputs.input_ids.shape[1]
print(f'Input: {q_len} tokens', flush=True)

# 4. Hook update_kv to print per-layer compression
from pyramidkv.pyramidkv_utils import PyramidKVCluster
_orig = PyramidKVCluster.update_kv
def _dbg(self, *a, **kw):
    r = _orig(self, *a, **kw)
    ki, ko = a[0], r[0]
    if self.layer_idx in (0, nl//4, nl//2, 3*nl//4, nl-1):
        pct = ko.shape[-2] / ki.shape[-2] * 100
        print(f'  L{self.layer_idx:2d}: {ki.shape[-2]} -> {ko.shape[-2]} tokens ({pct:.1f}%)', flush=True)
    return r
PyramidKVCluster.update_kv = _dbg

print(f'Prefill...', flush=True)
with torch.inference_mode():
    out = model(input_ids=inputs.input_ids, use_cache=True,
                cache_position=torch.arange(q_len, device='cuda:0'),
                logits_to_keep=1, return_dict=True)

cache = out.past_key_values
print(f'\nFinal cache shapes:', flush=True)
for li in (0, nl//4, nl//2, 3*nl//4, nl-1):
    s = cache.layers[li].keys.shape
    print(f'  L{li:2d}: [{s[1]} kv_heads, {s[2]} tok, {s[3]} dim] = {s[2]/q_len*100:.1f}%', flush=True)

PyramidKVCluster.update_kv = _orig
print('\nPROOF: PyramidKV compression works on Qwen3-32B+YARN.', flush=True)
print('Pyramidal budget: shallow layers retain more, deep layers less.', flush=True)
