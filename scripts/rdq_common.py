"""Shared helpers: model loading, operator tagging, perplexity."""
import re
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MODELS = {
    "qwen3": dict(id="Qwen/Qwen3-1.7B-Base", revision="ea980cb0a6c2ae4b936e82123acc929f1cec04c1", trust_remote_code=False),
    "lfm3": dict(id="LiquidAI/LFM3-1.7B-Base", revision="9078183e52eccec520d59cbd482ab1562709634e", trust_remote_code=True),
}
LFM_TAG = {"conv": "conv", "sliding_attention": "swa", "full_attention": "global_attn"}


def load(key, dtype=torch.float16, device="cuda"):
    m = MODELS[key]
    tok = AutoTokenizer.from_pretrained(m["id"], revision=m["revision"], trust_remote_code=m["trust_remote_code"])
    model = AutoModelForCausalLM.from_pretrained(
        m["id"], dtype=dtype, revision=m["revision"], trust_remote_code=m["trust_remote_code"]).to(device).eval()
    return model, tok


def layer_index(name):
    m = re.search(r"\.layers\.(\d+)\.", name)
    return int(m.group(1)) if m else None


def is_mlp(name):
    return re.search(r"\.(mlp|feed_forward)\.", name) is not None


def tag_linear(name, config):
    """Tag comes from config.layer_types (ground truth), never guessed from weight shapes."""
    i = layer_index(name)
    if i is None:
        raise ValueError(f"nn.Linear outside the layer stack: {name}")
    if is_mlp(name):
        return "mlp"
    if config.model_type == "qwen3":
        return "gqa_attn"
    return LFM_TAG[config.layer_types[i]]


def backbone_linears(model):
    """All nn.Linear except lm_head, as (name, module, tag)."""
    head = model.get_output_embeddings()
    return [(n, m, tag_linear(n, model.config)) for n, m in model.named_modules()
            if isinstance(m, nn.Linear) and m is not head]


def wt2_ids(tok, split="test"):
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)
    return tok("\n\n".join(ds["text"]), return_tensors="pt").input_ids[0]


@torch.no_grad()
def ppl(model, ids, n_chunks, seq_len=2048, bos=None):
    """Non-overlapping chunks, 2047 predictions each, loss in float32.
    bos: if set, it replaces the first token of each chunk (diagnostic only)."""
    dev = next(model.parameters()).device
    nll, cnt, bad = 0.0, 0, 0
    for c in range(n_chunks):
        x = ids[c * seq_len:(c + 1) * seq_len].clone()
        assert x.numel() == seq_len
        if bos is not None:
            x[0] = bos
        x = x[None].to(dev)
        lg = model(input_ids=x, use_cache=False).logits[0, :-1].float()
        bad += int((~torch.isfinite(lg)).any())
        nll += F.cross_entropy(lg, x[0, 1:], reduction="sum").double().item()
        cnt += seq_len - 1
    return float(torch.tensor(nll / cnt).exp()), bad
