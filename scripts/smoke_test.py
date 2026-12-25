"""Gate 1 smoke test: environment, FP16 PPL, backbone nn.Linear census."""
import gc, importlib.metadata as im, json, os, time
from collections import Counter, OrderedDict, defaultdict
import torch, torch.nn as nn
from rdq_common import MODELS, load, backbone_linears, layer_index, is_mlp, wt2_ids, ppl

N = 16
OUT = "/workspace/ee127_rd_quant/results/gate1.json"
rep = {"gpu": torch.cuda.get_device_name(0),
       "vram_gib": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2),
       "torch": torch.__version__}
for k in ["transformers", "constriction", "datasets", "accelerate", "lm_eval"]:
    rep[k] = im.version(k)
import constriction, numpy as np  # verify it really works
AnsCoder = constriction.stream.stack.AnsCoder
Categorical = constriction.stream.model.Categorical
sym = np.random.default_rng(0).integers(0, 4, 4096).astype(np.int32)
cat = Categorical(np.array([.25] * 4, dtype=np.float32), perfect=False)
c = AnsCoder(); c.encode_reverse(sym, cat)
rep["rans_smoke_roundtrip"] = bool((AnsCoder(c.get_compressed()).decode(cat, 4096) == sym).all())
print("ENV", json.dumps(rep), flush=True)

rep["models"] = {}
for key in MODELS:
    t0 = time.time(); torch.cuda.reset_peak_memory_stats()
    model, tok = load(key); cfg = model.config
    r = OrderedDict(id=MODELS[key]["id"], commit=getattr(cfg, "_commit_hash", None),
                    cls=type(model).__name__, code_from=type(model).__module__,
                    attn_impl=cfg._attn_implementation, n_layers=cfg.num_hidden_layers,
                    layer_types=dict(Counter(getattr(cfg, "layer_types", None) or [])),
                    sliding_window=getattr(cfg, "sliding_window", None),
                    tied=bool(model.get_output_embeddings().weight is model.get_input_embeddings().weight),
                    param_dtypes=dict(Counter(str(p.dtype) for p in model.parameters())))
    lin = backbone_linears(model)
    r["n_linear"] = len(lin)
    r["by_tag"] = dict(Counter(t for _, _, t in lin))
    r["params_by_tag"] = {t: sum(m.weight.numel() for _, m, g in lin if g == t) for t in r["by_tag"]}
    r["backbone_params"] = sum(r["params_by_tag"].values())
    r["total_params"] = sum(p.numel() for p in model.parameters())
    r["linear_with_bias"] = sum(m.bias is not None for _, m, _ in lin)
    r["not_divisible_by_128"] = [n for n, m, _ in lin if m.in_features % 128]
    s = defaultdict(OrderedDict)
    for n, m, t in lin:
        suffix = n.split(f".layers.{layer_index(n)}.")[1]
        s[t].setdefault(suffix, dict(first=n, shape=list(m.weight.shape), count=0, layers=[]))
        s[t][suffix]["count"] += 1; s[t][suffix]["layers"].append(layer_index(n))
    r["samples"] = s
    # Independent check: tag vs. the class of the module that owns each Linear
    mods = dict(model.named_modules()); own = defaultdict(Counter)
    for n, _, t in lin:
        own[t][type(mods[n.rsplit(".", 1)[0]]).__name__] += 1
    r["owner_class_by_tag"] = {t: dict(v) for t, v in own.items()}
    # Everything left in FP16
    inl = {id(m.weight) for _, m, _ in lin}; left = defaultdict(lambda: [0, 0])
    for mn, m in model.named_modules():
        for pn, q in m.named_parameters(recurse=False):
            if id(q) not in inl:
                e = left[f"{type(m).__name__}.{pn}({q.dim()}D)"]; e[0] += 1; e[1] += q.numel()
    r["kept_fp16"] = dict(left)
    ids = wt2_ids(tok)
    r["wt2_tokens"] = int(ids.numel()); r["first_token"] = tok.convert_ids_to_tokens(int(ids[0]))
    r["bos"] = tok.bos_token
    r["ppl_fp16"], r["nonfinite_chunks"] = ppl(model, ids, N)
    if tok.bos_token_id is not None:
        r["diag_ppl_fp16_bos_each_chunk"] = ppl(model, ids, N, bos=tok.bos_token_id)[0]
    r["peak_vram_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    model.to(torch.bfloat16); del model; gc.collect(); torch.cuda.empty_cache()
    model, _ = load(key, dtype=torch.bfloat16)
    r["diag_ppl_bf16"] = ppl(model, ids, N)[0]
    del model; gc.collect(); torch.cuda.empty_cache()
    r["seconds"] = round(time.time() - t0, 1)
    rep["models"][key] = r
    print("MODEL", key, json.dumps(r, indent=1), flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(rep, open(OUT, "w"), indent=1)
print("GATE1_DONE", flush=True)
