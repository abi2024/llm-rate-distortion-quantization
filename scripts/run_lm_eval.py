"""B3: zero-shot lm-eval on Gate 3B allocations. Saves after every configuration and resumes from the saved file."""
import argparse, gc, json, os, time, torch, lm_eval
from lm_eval.models.huggingface import HFLM
from rdq_common import backbone_linears, load, ppl, wt2_ids
from rdq_quant import quantize
ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); a = ap.parse_args()
ROOT = "/workspace/ee127_rd_quant"; out = f"{ROOT}/artifacts/results_lm_eval{'_smoke' if a.smoke else ''}.json"
TASKS = ["piqa", "arc_easy", "hellaswag", "winogrande"]; torch.set_grad_enabled(False)
res = json.load(open(out)) if os.path.exists(out) and not a.smoke else dict(meta=dict(tasks=TASKS, num_fewshot=0, lm_eval=lm_eval.__version__, bos="tokenizer default (none)", primary=dict(piqa="acc_norm", arc_easy="acc_norm", hellaswag="acc_norm", winogrande="acc")), results={})
main = ["fp16", "uniform_3", "empirical_rd_3.0", "uniform_4", "empirical_rd_4.0"]
plan = [("qwen3", main), ("lfm3", main), ("qwen3", ["gaussian_rwf_3.0"]), ("lfm3", ["gaussian_rwf_3.0"])]
if a.smoke: plan = [("qwen3", ["fp16"]), ("lfm3", ["empirical_rd_3.0"])]
for m, cfgs in plan:
    cfgs = [c for c in cfgs if f"{m}/{c}" not in res["results"]]
    if not cfgs: continue
    model, tok = load(m); lin = backbone_linears(model); orig = {n: x.weight.data.clone() for n, x, _ in lin}; ids = wt2_ids(tok)
    R = json.load(open(f"{ROOT}/results/results_{m}_fisher.json"))["runs"]
    for c in cfgs:
        t = time.time()
        for n, x, _ in lin: x.weight.data.copy_(orig[n] if c == "fp16" else quantize(orig[n], R[c]["bits"][n])[2])
        chk = ppl(model, ids, 64)[0]; assert abs(chk / R[c]["wt2_ppl"] - 1) < 2e-3, (chk, R[c]["wt2_ppl"])   # same model as Gate 3B
        for bs in (32, 16, 8, 4):
            try:
                lm = HFLM(pretrained=model, tokenizer=tok, batch_size=bs, softmax_dtype=torch.float32, max_length=4096)
                r = lm_eval.simple_evaluate(model=lm, tasks=TASKS, num_fewshot=0, limit=8 if a.smoke else None, log_samples=True, bootstrap_iters=0); break
            except torch.OutOfMemoryError:
                print("OOM at batch", bs, flush=True); gc.collect(); torch.cuda.empty_cache()
        else: raise RuntimeError("out of memory at every batch size")
        e = dict(wt2_ppl=chk, batch_size=bs, seconds=time.time() - t, tasks={})
        for k in TASKS:
            s = r["samples"][k]; d = dict(n=len(s))
            for q in ("acc", "acc_norm"):
                if q in s[0]:
                    v = [int(z[q]) for z in sorted(s, key=lambda z: z["doc_id"])]; p = sum(v) / len(v); d[q] = p; d[q + "_stderr"] = (p * (1 - p) / len(v)) ** 0.5; d[q + "_per_doc"] = "".join(map(str, v))
                    assert abs(p - r["results"][k][f"{q},none"]) < 1e-6
            e["tasks"][k] = d
        res["results"][f"{m}/{c}"] = e; json.dump(res, open(out + ".tmp", "w")); os.replace(out + ".tmp", out)
        print("LMEVAL", m, c, {k: {q: round(z, 4) for q, z in d.items() if q in ("acc", "acc_norm", "n")} for k, d in e["tasks"].items()}, f"bs {bs} {e['seconds']:.0f}s", flush=True)
    del model, lm, orig; gc.collect(); torch.cuda.empty_cache()
print("LMEVAL_DONE", flush=True)
