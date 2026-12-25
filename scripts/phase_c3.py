"""C3: GPTQ with the calibrated H, uniform and with Fisher allocation re-solved on GPTQ's own distortion."""
from phasec_lib import *


def main():
    for m in (["lfm3"] if SMOKE else ["qwen3", "lfm3"]):
        L0 = fisher_stats(m); B_ = Bench(m); t = time.time(); ids = wt2_ids(B_.tok, "train")[: 128 * T].view(128, T)[: 8 if SMOKE else 128]
        H, own = grams(B_.model, B_.lin, ids); groups = {}; B_.gq = {}; L = {}; print("H", round(time.time() - t), "s", flush=True)
        for n in L0: groups.setdefault(own[n], []).append(n)
        for gi, (o, ns) in enumerate(groups.items()):
            W = torch.cat([B_.orig[n].float() for n in ns]); Hg = H[o].cuda()
            if SMOKE and gi >= 4: zz = [quantize(W, b) for b in BITS]; Q = torch.stack([z[0].to(torch.int8) for z in zz]); S = torch.stack([z[1] for z in zz])
            else: Q, S = gptq(W, Hg)
            a = 0
            for n in ns:
                k = B_.orig[n].shape[0]; q, s = Q[:, a:a + k], S[:, a:a + k]; a += k; r = L0[n]; e = dict(n_params=r["n_params"], sub_tag=r["sub_tag"], D={}, D_local={}, hist={}, entropies={}); F = r["fisher"].double().cuda()
                for i, b in enumerate(BITS):
                    v = chan_err(dequant(q[i], s[i]) - B_.orig[n].float(), Hg); e["D_local"][b] = v.sum().item(); e["D"][b] = 0.5 * (F * v).sum().item()
                    c = torch.bincount((q[i].flatten().int() + 2 ** (b - 1)).long(), minlength=2 ** b); p = c[c > 0].double() / c.sum(); e["hist"][b] = c.cpu(); e["entropies"][b] = -(p * p.log2()).sum().item(); assert math.isfinite(e["D"][b]) and e["D"][b] > 0
                L[n] = e; B_.gq[n] = (q.cpu(), s.cpu())
            if gi % 20 == 0: print("GPTQ", m, gi, "/", len(groups), round(time.time() - t), "s", {b: round(sum(L[n]["D_local"][b] for n in ns) / sum(L0[n]["D_local"][b] for n in ns), 3) for b in BITS}, flush=True)
            del Q, S, Hg
        del H; torch.save(L, f"{OUT}/rd_stats_{m}_gptq.pt")
        gain = {b: dict(local=sum(L[n]["D_local"][b] for n in L) / sum(L0[n]["D_local"][b] for n in L), fisher=sum(L[n]["D"][b] for n in L) / sum(L0[n]["D"][b] for n in L), entropy=sum(L[n]["entropies"][b] * L[n]["n_params"] for n in L) / B_.P, layers_worse_than_rtn=sum(L[n]["D_local"][b] > L0[n]["D_local"][b] for n in L)) for b in BITS}
        write_json(gain, f"{OUT}/c3_gptq_gain_{m}.json"); print("GPTQ_GAIN", m, {b: {k: round(v, 4) for k, v in g.items()} for b, g in gain.items()}, flush=True)
        for b in ((3,) if SMOKE else (2, 3, 4)): B_.run(f"gptq_uniform_{b}", "gptq", {n: b for n in L}, lm=b > 2, total_D=sum(L[n]["D"][b] for n in L))
        for R in ((3.0,) if SMOKE else (2.5, 3.0, 3.5, 4.0)): b = solve(L, R); B_.run(f"gptq_rd_{R}", "gptq", b, lm=R in (3.0, 4.0), target=R, total_D=sum(L[n]["D"][b[n]] for n in L))
        B_.close()
    print("C3_DONE", flush=True)


if __name__ == "__main__": main()
