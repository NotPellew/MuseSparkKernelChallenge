"""Local check of the fused-combine (fz) path and knobs (correctness only, sm_120): every bucket's choice with fz=0/1,
eager and under CUDA-graph replay (graph replayed on fresh inputs copied into the captured buffers), checked with
reference.check_implementation. Also duplicate-expert tokens and tokens without local experts.
usage: dev/gpurun python dev_r3fuse.py <cand.py> [--quick]"""
import sys, time, math
import torch
import harness_local as H
import reference

cand = sys.argv[1]
quick = "--quick" in sys.argv
weights = H.local_weights()
mod = H.load_module(cand)
mod.TUNE = False
t0 = time.time()
state = mod.prepare({k: v.clone() for k, v in weights.items()})
torch.cuda.synchronize()
print(f"prepare {time.time()-t0:.1f}s mode={state['mode']} fz_ok={state.get('fz_ok')}", flush=True)
assert state["mode"] == "fused" and state.get("fz_ok")
KN = [(0,) * 9 + (1,), (0, 0, 2, 4, 1, 1, 1, 16384, 0, 1), (0, 0, 4, 1, 0, 2, 1, 32768, 2, 1)]
shapes = [(1, "normal"), (2, "normal"), (4, "normal"), (8, "normal"), (16, "normal"), (33, "normal"), (64, "normal"),
          (128, "skewed"), (128, "normal"), (256, "normal"), (257, "normal"), (512, "normal"), (1100, "normal")]
if quick:
    shapes = [(1, "normal"), (4, "normal"), (33, "normal"), (128, "skewed"), (257, "normal")]
ok_all = True
table0 = dict(state["table"])


def bucket(bs):
    return min(mod.BUCKETS, key=lambda c: (abs(math.log(c) - math.log(max(bs, 1))), c))


def run_case(data, ref_w, label, choices):
    global ok_all
    for bch in choices:
        for kn in KN:
            ch = tuple(table0[bch][:5]) + kn
            state["table"] = {k: ch for k in table0}
            out = mod.kernel_fn(data, state)
            torch.cuda.synchronize()
            ok, msg = reference.check_implementation(data, out, ref_w)
            static = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in data.items()}
            s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                mod.kernel_fn(static, state)
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                og = mod.kernel_fn(static, state)
            for _ in range(3):
                g.replay()
            torch.cuda.synchronize()
            okg = bool((og == out).all())
            ok_all &= ok and okg
            if not (ok and okg) or kn == KN[0]:
                print(f"{label:<22} cfg-of-bucket {bch:<4} kn={kn} {'PASS' if ok else 'FAIL'} graph={'same' if okg else 'DIFF'} {msg}", flush=True)
            del g
    state["table"] = table0


for bs, dist in shapes:
    data = reference.generate_input(bs, "ep8", seed=4242 + bs, dist=dist)
    b = bucket(bs)
    run_case(data, weights, f"bs={bs} {dist}", sorted({b, 1, 256}) if not quick else [b])
# duplicate local expert in a token + tokens with no local expert
for bs in (4, 32):
    data = reference.generate_input(bs, "ep8", seed=99 + bs)
    ids = data["topk_ids"].clone()
    ids[0, 1] = ids[0, 0] = 3          # duplicate local expert
    ids[1, :] = torch.arange(100, 108, device=ids.device, dtype=ids.dtype)  # no local expert
    data["topk_ids"] = ids.contiguous()
    run_case(data, weights, f"bs={bs} dup+nolocal", [bucket(bs)])
print("ALL OK" if ok_all else "SOME FAILED", f"{time.time()-t0:.0f}s")
sys.exit(0 if ok_all else 1)
