"""CPU-only routing check: pf vs pf2 take the same route (native kernel + plan, or fallback) on every shape with
batch <= 64, and pf2 sends exactly the full-layer batches above 64 to the fallback. Shapes: the judge's 16 tests,
the 12 scored shapes, harness_ad's nearby list, and a sweep of batch 1..512 x q_len {1, 8} x {sliding, full} x
heads {tp8, dp} x page {1, 64}. Tensors are on the meta device (shapes only); the H200 is modeled as 132 SMs, cc 9.0.
Usage: python3 route_check.py <cand_hard3_pf.py> <cand_hard3_pf2.py>
"""
import importlib.util
import os
import sys

import torch

PROB = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, PROB)
import harness_ad as H  # noqa: E402
import reference  # noqa: E402

torch.cuda.get_device_capability = lambda device=None: (9, 0)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod._num_sms = lambda device: 132
    return mod


def data_for(batch, ctx, heads, layer, q_len=1, spread="fixed", page=reference.PAGE, **_):
    hq, hkv = reference.HEADS[heads]
    longest = reference._longest(ctx, spread)
    max_pages = (longest + q_len + page - 1) // page
    meta = torch.device("meta")
    return {
        "qkv": torch.empty((batch * q_len, (2 * hq + 2 * hkv) * 64), dtype=torch.bfloat16, device=meta),
        "page_table": torch.empty((batch, max_pages), dtype=torch.int32, device=meta),
        "config": {"batch": batch, "q_len": q_len, "num_q_heads": hq, "num_kv_heads": hkv, "head_dim": 64,
                   "page_size": page, "window": reference.SLIDING_WINDOW if layer == "sliding" else 0,
                   "rope_theta": reference.ROPE_THETA if layer == "sliding" else 0.0},
    }


def route(mod, d):
    cfg = d["config"]
    native = mod._supported(cfg) and mod._fits(d) and (not hasattr(mod, "_flat_complete") or mod._flat_complete(cfg))
    if not native:
        return ("fallback",)
    B, L = cfg["batch"], cfg["q_len"]
    pairs = cfg["num_kv_heads"] // 2
    plan = mod._plan(B, pairs, L, cfg["window"], d["page_table"].shape[1], cfg["page_size"], "cuda:0")
    tuned = mod._TUNED.get((B, L, bool(cfg["window"]), pairs))
    return ("native", tuple(sorted(plan.items())), tuple(sorted(tuned.items())) if tuned else None)


def main():
    pf, pf2 = load(sys.argv[1], "c_pf"), load(sys.argv[2], "c_pf2")
    shapes = [H.parse(s) for s in H.TESTS + H.SCORED + H.NEARBY]
    for b in list(range(1, 129)) + [192, 256, 384, 511, 512]:
        for L in (1, 8):
            for layer in ("sliding", "full"):
                for heads in ("tp8", "dp"):
                    for page in (1, 64):
                        shapes.append(dict(batch=b, ctx=80000, heads=heads, layer=layer, q_len=L, page=page))
    n_same = n_new_fb = 0
    bad = []
    for kw in shapes:
        d = data_for(**kw)
        r1, r2 = route(pf, d), route(pf2, d)
        cfg = d["config"]
        flat_big = (not cfg["window"]) and cfg["batch"] > 64 and r1[0] == "native"
        if r1 == r2:
            n_same += 1
            if flat_big:
                bad.append(("flat B>64 still native", kw))
        elif flat_big and r2 == ("fallback",):
            n_new_fb += 1
            if r1[1] and dict(r1[1]).get("flat") != 1:
                bad.append(("moved shape was not flat", kw))
        else:
            bad.append((f"route differs: {r1[0]} -> {r2[0]}", kw))
    scored = [route(pf2, data_for(**H.parse(s))) == route(pf, data_for(**H.parse(s))) for s in H.TESTS + H.SCORED]
    print(f"shapes checked {len(shapes)}; same route {n_same}; moved to fallback (flat, batch > 64) {n_new_fb}; "
          f"judge tests + scored shapes same route {sum(scored)}/{len(scored)}; problems {len(bad)}")
    for why, kw in bad[:20]:
        print("  BAD", why, kw)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
