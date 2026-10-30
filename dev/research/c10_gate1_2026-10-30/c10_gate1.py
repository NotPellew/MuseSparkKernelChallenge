"""C10 gate 1 (desk, local GPU): how well does the router on the PRE-attention stream predict the
true top-8 on h (post-attention, post-residual, post-norm)? KernelLab 2026-10-30.
Runs the unmodified reference ref_front for the truth. Early guess = route(rms(stream)*(1+pre_ffn)).
Controls: a token-independent guess (router on the stream's mean direction only), and the
low-rank/mean structure removed (iii). Router drawn from _router with many seeds (the judge picks
one such seed by load; a sample of seeds stands in for it)."""
import sys, math, json, itertools
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "problems/decode_layer"))
import reference as R

dev = "cuda"
torch.manual_seed(0)
W = R.generate_weights(R.WEIGHTS_SEED, device=dev) if hasattr(R, "WEIGHTS_SEED") else R.generate_weights(1, device=dev)
pre = W["pre_ffn_norm"].float()
L = R.LOCAL_EXPERTS

def stats(true_b, early_b, k=R.TOP_K):
    t = true_b.topk(k, -1).indices; e = early_b.topk(k, -1).indices
    hit = (t[:, :, None] == e[:, None, :]).any(-1).float().sum(-1).mean().item()  # of 8
    pairs = torch.bincount((t // L).flatten(), minlength=R.N_EXPERTS // L)
    ls = L * int(pairs.argmax())
    tl = set(x for x in t.flatten().tolist() if ls <= x < ls + L)
    el = set(x for x in e.flatten().tolist() if ls <= x < ls + L)
    rec = len(tl & el) / max(1, len(tl)); prec = len(tl & el) / max(1, len(el))
    return hit, rec, prec, len(tl), len(el)

def run(T, mode, seeds, rseeds):
    saved = (R.STREAM_MEAN, R.STREAM_SHARED)
    if mode == "no_lowrank": R.STREAM_MEAN, R.STREAM_SHARED = 0.0, 0.0
    if mode == "half_lowrank": R.STREAM_MEAN, R.STREAM_SHARED = 0.35, 0.45
    out = {"early": [], "static": []}
    try:
        mean, _ = R._stream_basis(dev)
        for s in seeds:
            data = R.generate_input(batch=T, ctx=6000, layer="sliding", seed=s, page=1, dist="soft", device=dev)
            with torch.no_grad():
                o, _, _ = R._attention(data, data["attn_input"].float(), W, torch.bfloat16)
                a = o @ W["o"].float().T
                al, be = R.residual_coefficients(W["attn_residual_gate"])
                s1 = al * data["stream"].float() + be * R._rms(a, R.POST_NORM_EPS)
                h = R._rms(s1) * (1 + pre)
                xe = R._rms(data["stream"].float()) * (1 + pre)
                xs = (R._rms(mean[None].float()) * (1 + pre)).expand_as(xe)
                for rs in rseeds:
                    rw = R._router(torch.Generator(device=dev).manual_seed(rs), dev, pre)
                    tb = R.route(h, rw)[1]
                    out["early"].append(stats(tb, R.route(xe, rw)[1]))
                    out["static"].append(stats(tb, R.route(xs, rw)[1]))
    finally:
        R.STREAM_MEAN, R.STREAM_SHARED = saved
    res = {}
    for k, v in out.items():
        t = torch.tensor(v, dtype=torch.float64)
        res[k] = dict(zip(["hit_of_8", "local_recall", "local_precision", "true_local_touched", "pred_local_touched"],
                          [round(x, 3) for x in t.mean(0).tolist()]))
        res[k]["hit_of_8_p10"] = round(float(t[:, 0].quantile(0.1)), 3)
    return res

if __name__ == "__main__":
    al, be = R.residual_coefficients(W["attn_residual_gate"])
    print("alpha1 mean %.3f  beta1 mean %.3f" % (al.float().mean(), be.float().mean()))
    judge_seed = [R.WEIGHTS_SEED] if hasattr(R, "WEIGHTS_SEED") else [1]
    rseeds = [1000003 * i + 7 for i in range(12)]
    results = {}
    for T in (1, 8, 16):
        for mode, seeds in (("judge_style", list(range(1, 9))), ("other_seeds", list(range(900, 916))),
                            ("half_lowrank", list(range(1, 9))), ("no_lowrank", list(range(1, 9)))):
            r = run(T, mode, seeds, rseeds)
            results[f"T{T}/{mode}"] = r
            print(f"T{T:>2} {mode:<13} early {r['early']}  static {r['static']}", flush=True)
    (Path(__file__).parent / "c10_gate1_results.json").write_text(json.dumps(results, indent=1))
