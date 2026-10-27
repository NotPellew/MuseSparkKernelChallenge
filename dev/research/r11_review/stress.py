import os
import sys

import torch

root = "/home/yannic/Documents/Repos/MuseSparkKernelChallenge"
problem = os.path.join(root, "problems/moe_w4a16")
sys.path.insert(0, problem)
import harness_local as H
import reference

mod = H.load_module(os.path.join(problem, "cand_r11_f3.py"))
mod.VERBOSE = False
w = H.local_weights()
st = mod.prepare({k: v.clone() for k, v in w.items()})
print("prepare mode", st["mode"], "sf_fast", st.get("sf_fast"), "smem_max", mod._SMEM_MAX, flush=True)
assert st["mode"] == "fused"
assert st["norm_w"].dtype == torch.bfloat16
assert w["post_norm_w"].dtype == torch.bfloat16
failures = 0
checks = 0
flush = torch.empty(64 * 2**20, dtype=torch.float32, device="cuda")


def actual(bs, state):
    ch = mod._pick(state, bs)
    b = min(mod.BUCKETS, key=lambda c: (abs(mod.math.log(c) - mod.math.log(max(bs, 1))), c))
    v1, v2 = ch[0], ch[2]
    if not state["sf_fast"]:
        v1, v2 = state["sfgen_ids"]
    if not (mod._smem_ok(v1, bs) and mod._smem_ok(v2, bs)):
        v1, _, v2, _ = state["fallback3"][:4]
    return b, v1, v2


def check(d, out, weights, label, zero=False):
    global failures, checks
    checks += 1
    try:
        if zero:
            ok = bool((out == 0).all())
            msg = "exact zero" if ok else "nonzero output"
        else:
            ok, msg = reference.check_implementation(d, out, weights)
        if not ok:
            failures += 1
            print("FAIL", label, msg, flush=True)
        return ok
    except Exception as exc:
        failures += 1
        print("FAIL", label, type(exc).__name__, str(exc)[:300], flush=True)
        return False


def mutate_duplicate(d):
    ids = d["topk_ids"]
    ids.fill_(100)
    ids[:, :].copy_(torch.full_like(ids, 3))
    d["topk_weights"].fill_(0.125)
    return d


def mutate_mixed(d):
    ids = d["topk_ids"]
    ids[0, 1] = ids[0, 0]
    ids[0, 4] = ids[0, 0]
    if ids.shape[0] > 1:
        ids[1, :] = 5
    if ids.shape[0] > 2:
        ids[2, :] = torch.arange(100, 108, device=ids.device, dtype=ids.dtype)
    return d


def mutate_nonlocal(d):
    d["topk_ids"].copy_(torch.arange(100, 108, device=d["topk_ids"].device, dtype=d["topk_ids"].dtype).expand_as(d["topk_ids"]))
    return d


def graph_case(bs, dist="normal", reps=3, mutator=None, zero=False, state=None, weights=None, label=None):
    state = st if state is None else state
    weights = w if weights is None else weights
    label = label or f"graph bs{bs} {dist} x{reps}"
    try:
        d0 = reference.generate_input(bs, "ep8", 17000 + bs, dist=dist)
        if mutator:
            d0 = mutator(d0)
        static = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in d0.items()}
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                mod.kernel_fn(static, state)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = mod.kernel_fn(static, state)
        bad = 0
        for r in range(reps):
            d = reference.generate_input(bs, "ep8", 21000 + 37 * r + bs, dist=dist)
            if mutator:
                d = mutator(d)
            for key in ("hidden_states", "topk_ids", "topk_weights"):
                static[key].copy_(d[key])
            flush.add_(1.0)
            graph.replay()
            torch.cuda.synchronize()
            if not check(d, out, weights, f"{label} rep{r}", zero):
                bad += 1
        print(label, f"{reps - bad}/{reps} PASS", "bucket/v1/v2", actual(bs, state), flush=True)
        del graph, out, static, d0, d
    except Exception as exc:
        global failures
        failures += 1
        print("FAIL", label, type(exc).__name__, str(exc)[:400], flush=True)
    finally:
        torch.cuda.empty_cache()


required = [1, 2, 4, 8, 12, 16, 32, 33, 40, 100, 128, 257, 300, 512, 600, 841, 1024, 1025, 1500, 2048]
for bs in required:
    d = reference.generate_input(bs, "ep8", 4242 + bs)
    try:
        out = mod.kernel_fn(d, st)
        torch.cuda.synchronize()
        ok = check(d, out, w, f"eager bs{bs}")
        print("eager", bs, "PASS" if ok else "FAIL", "bucket/v1/v2", actual(bs, st), flush=True)
        del out
    except Exception as exc:
        failures += 1
        print("FAIL eager", bs, type(exc).__name__, str(exc)[:400], flush=True)
    del d
    torch.cuda.empty_cache()

for bs, dist in [(1, "skewed"), (16, "skewed"), (128, "skewed"), (256, "skewed"), (600, "skewed")]:
    d = reference.generate_input(bs, "ep8", 5242 + bs, dist=dist)
    out = mod.kernel_fn(d, st)
    torch.cuda.synchronize()
    ok = check(d, out, w, f"eager bs{bs} {dist}")
    print("eager", bs, dist, "PASS" if ok else "FAIL", flush=True)
    del d, out
    torch.cuda.empty_cache()

risky100 = {1, 16, 300, 600, 1025}
for bs in required:
    graph_case(bs, reps=100 if bs in risky100 else 3)
graph_case(128, "skewed", reps=20)
for bs in (4, 33, 257, 1025):
    graph_case(bs, reps=5, mutator=mutate_duplicate, label=f"graph all-duplicate hot-expert bs{bs}")
    graph_case(bs, reps=5, mutator=mutate_mixed, label=f"graph mixed-duplicate bs{bs}")
    graph_case(bs, reps=5, mutator=mutate_nonlocal, zero=True, label=f"graph wholly-nonlocal bs{bs}")

st_fallback = dict(st)
st_fallback["table"] = {b: st["fallback3"] for b in mod.BUCKETS}
for bs in (16, 128, 512, 1025):
    graph_case(bs, reps=5, state=st_fallback, label=f"graph forced-fallback3 bs{bs}")
st_generic = dict(st)
st_generic["sf_fast"] = False
for bs in (16, 128, 257):
    graph_case(bs, reps=10, state=st_generic, label=f"graph forced-generic-scale bs{bs}")

print("main checks complete; preparing actual non-fast scale bytes", flush=True)
w_generic = {k: v.clone() for k, v in w.items()}
del st, st_fallback, st_generic, w
w_generic["w13_sf"].view(torch.uint8)[0, 0, 0] = 0xB8
w_generic["w2_sf"].view(torch.uint8)[0, 0, 0] = 0x01
torch.cuda.empty_cache()
stg = mod.prepare(w_generic)
print("generic prepare mode", stg["mode"], "sf_fast", stg.get("sf_fast"), flush=True)
if stg["mode"] != "fused" or stg.get("sf_fast") is not False:
    failures += 1
    print("FAIL generic prepare did not select fused generic path", flush=True)
else:
    graph_case(128, reps=20, state=stg, weights=w_generic, label="graph actual-generic-scale bs128")

print(f"SUMMARY checks={checks} failures={failures}", flush=True)
print("ALL OK" if failures == 0 else f"FAIL {failures}", flush=True)
sys.exit(0 if failures == 0 else 1)
