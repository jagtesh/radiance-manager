"""Small-memory greedy checkpoint oracle. Loads one actual safetensors layer at a time."""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer
from transformers.models.zaya.configuration_zaya import ZayaConfig
from transformers.models.zaya.modeling_zaya import ZayaDecoderLayer, ZayaRMSNorm, ZayaRotaryEmbedding

p = argparse.ArgumentParser()
p.add_argument("checkpoint", type=Path)
p.add_argument("prompt")
p.add_argument("--greedy-tokens", type=int, default=1)
p.add_argument("--threads", type=int, default=4)
args = p.parse_args()
torch.set_num_threads(args.threads)
torch.set_default_dtype(torch.bfloat16)
d = args.checkpoint
cfg = ZayaConfig.from_pretrained(d)
cfg._attn_implementation = "eager"
vocab = Tokenizer.from_file(str(d / "tokenizer.json"))
index = json.loads((d / "model.safetensors.index.json").read_text())["weight_map"]
ids = vocab.encode(args.prompt, add_special_tokens=False).ids
print("prompt ids", ids, flush=True)
embed_key = "model.embed_tokens.weight"

def weights(shard):
    return safe_open(d / shard, framework="pt", device="cpu")

@torch.inference_mode()
def forward(ids):
    with weights(index[embed_key]) as f:
        emb = f.get_slice(embed_key)
        x = torch.stack([emb[i:i+1][0] for i in ids]).unsqueeze(0)
        x = ((x + f.get_tensor("model.input_hidden_states_bias")) *
             f.get_tensor("model.input_hidden_states_scale")).float()
    prev = None
    n = len(ids)
    positions = torch.arange(n).unsqueeze(0)
    rope = ZayaRotaryEmbedding(cfg)(x.to(torch.bfloat16), positions, "hybrid")
    mask = torch.full((1,1,n,n), torch.finfo(torch.bfloat16).min).triu_(1)
    for i in range(cfg.num_hidden_layers):
        prefix = f"model.layers.{i}."
        with torch.device("meta"):
            layer = ZayaDecoderLayer(cfg, i).eval()
        with weights(index[prefix+"input_layernorm.weight"]) as f:
            layer.load_state_dict({k.removeprefix(prefix):f.get_tensor(k)
                                   for k in f.keys() if k.startswith(prefix)}, assign=True)
            x, prev = layer(x, prev, attention_mask={"causal":mask}, position_embeddings=rope)
        del layer
    with weights(index[embed_key]) as f:
        norm = ZayaRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        norm.weight.data.copy_(f.get_tensor("model.norm.weight"))
        h = norm(x[:, -1, :].to(torch.bfloat16))
        logits = F.linear(h, f.get_tensor(embed_key)).float().flatten()
    return logits

for _ in range(args.greedy_tokens):
    logits = forward(ids)
    v, i = logits.topk(8)
    print("top8", [(int(a), float(b), vocab.decode([int(a)], skip_special_tokens=False))
                   for a,b in zip(i,v)], flush=True)
    ids.append(int(i[0]))
