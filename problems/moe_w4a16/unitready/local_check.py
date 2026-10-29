#!/usr/bin/env python3
"""unitready local check on this PC's RTX 5070 Ti (sm_120): correctness of the WS builds (TINY / TINY2 / MID, bs <= 16)
for hard5 and a candidate, plus an indicative (NOT H200) graph-replay timing.

The sm_120 part has 101 KB of shared memory per block, so the builds run with a 1-slot ring (-DOKC_NS=1 -DOKC_NSF=1
-DOKC_FT_T=16 -DOKC_FAST1=1). That exercises the unit order, credits, phase-B waits and the WSBL tail, not the H200 timing.
No WGS / fallback build (wgmma is sm_90a only): MAIN_DEFINES is pointed at the MID build.

  OKC_MEM=12G dev/gpurun timeout 3000 .venv-judge/bin/python problems/moe_w4a16/unitready/local_check.py [cand.py]
nvcc goes through /tmp/okc_cuda_slot/bin/nvcc (system 13.4 behind the 3 global compile slots).
"""
import importlib.util
import os
import statistics
import sys

if "--h200" not in sys.argv:  # this PC: slot-held nvcc, private build dir
    os.environ.setdefault("CUDA_HOME", "/tmp/okc_cuda_slot")
    os.environ["PATH"] = "/tmp/okc_cuda_slot/bin:" + os.environ.get("PATH", "")
    os.environ.setdefault("MAX_JOBS", "1")
    os.environ.setdefault("TORCH_EXTENSIONS_DIR", "/tmp/okc_ur_ext")

import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PROB = os.path.dirname(HERE)
sys.path.insert(0, PROB)
import reference  # noqa: E402

LOCAL = ("-DOKC_NS=1", "-DOKC_NSF=1", "-DOKC_FT_T=16")


def localize(defs):
    out = tuple("-DOKC_FAST1=1" if d.startswith("-DOKC_FAST1=") else d for d in defs)
    return out + LOCAL


H200 = "--h200" in sys.argv  # box smoke: the real defines and the WGS shapes too


def load(path, name):
    if H200:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    # this PC: a short extension prefix (CPython looks up PyInit_ with the module name cut to 200 chars, and the local
    # defines make the MID name 204 long)
    import re
    import types
    text = open(path, encoding="utf-8").read()
    text, n = re.subn(r'name=f"okc_moe_w4a16_[a-z0-9]+_\{tag\}', 'name=f"lc' + name[-4:] + '_{tag}', text)
    assert n == 1, n
    mod = types.ModuleType(name)
    mod.__file__ = path
    exec(compile(text, path, "exec"), mod.__dict__)
    mod.TINY_DEFINES = localize(mod.TINY_DEFINES)
    mod.TINY2_DEFINES = localize(mod.TINY2_DEFINES)
    mod.MID_DEFINES = localize(mod.MID_DEFINES)
    mod.MAIN_DEFINES = ("-DOKC_URLOCAL=1",)  # no WGS build on sm_120: prepare's main build is skipped
    real = mod._ext

    def ext(defines=None):
        if defines is not None and "-DOKC_URLOCAL=1" in tuple(defines):
            return None
        return real(defines)
    mod._ext = ext
    return mod


def custom(bs, local_sets, seed=7):
    """bs tokens; token t routes to the local experts in local_sets[t % len] and fills the rest with remote experts."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn((bs, 4096), generator=g, device="cuda").to(torch.bfloat16)
    ids = torch.empty((bs, 8), dtype=torch.int32)
    for t in range(bs):
        loc = list(local_sets[t % len(local_sets)])
        ids[t] = torch.tensor(loc + [64 + 8 * t % 150 + k for k in range(8 - len(loc))], dtype=torch.int32)
    w = torch.rand((bs, 8), generator=g, device="cuda") + 0.1
    return {"hidden_states": x, "topk_ids": ids.cuda(), "topk_weights": (w / w.sum(-1, keepdim=True)).float(),
            "config": {"bs": bs, "d_hidden": 4096, "d_expert": 4096, "n_experts": 256, "local_start": 0,
                       "local_count": 32, "top_k": 8, "sharding": "ep8"}}


def graph_us(fn, flush, reps=30):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    ts = []
    for _ in range(reps):
        flush.add_(1)
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        g.replay()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1000.0)
    del g
    return statistics.median(ts)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    cand = args[0] if args else os.path.join(HERE, "cand_ur_tg.py")
    base = load(os.path.join(PROB, "rebase", "cand_vj_hard5.py"), "ur_base")
    cmod = load(cand, "ur_cand")
    full = reference.generate_weights(reference.WEIGHTS_SEED, device="cuda")
    weights = {k: (v[:32].clone() if v.dim() and v.shape[0] == 256 else v) for k, v in full.items()}
    del full
    torch.cuda.empty_cache()
    state = base.prepare(weights)
    cstate = dict(state)
    cstate["scratch"] = cmod._make_scratch(torch.device("cuda"))
    cases = []
    for bs in (1, 2, 3, 4, 5, 6, 8, 9, 12, 16):
        for seed in (11, 12):
            cases.append((f"bs{bs} normal s{seed}", reference.generate_input(bs, "ep8", seed=seed, dist="normal", device="cuda")))
    for bs in (4, 8, 16):
        cases.append((f"bs{bs} skewed", reference.generate_input(bs, "ep8", seed=99, dist="skewed", device="cuda")))
    cases.append(("bs1 one expert (J=1)", custom(1, [[5]])))
    cases.append(("bs3 one expert (J=1)", custom(3, [[5]])))
    cases.append(("bs2 two experts", custom(2, [[5], [9]])))
    cases.append(("bs3 three experts (J=3)", custom(3, [[1], [2], [3]])))
    cases.append(("bs16 one expert 16 tok (MID split J=2)", custom(16, [[0]])))
    cases.append(("bs16 one expert 9 tok + rest", custom(16, [[0, 1], [0], [2, 3, 4]])))
    cases.append(("bs8 all 8 local", custom(8, [list(range(8)), list(range(8, 16))])))
    if H200:  # WGS shapes (unchanged code; their source string differs, so check them too)
        for bs in (32, 33, 128, 256):
            cases.append((f"bs{bs} normal", reference.generate_input(bs, "ep8", seed=5 + bs, dist="normal", device="cuda")))
    bad = 0
    for name, data in cases:
        outs = []
        for mod, st in ((base, state), (cmod, cstate)):
            for _ in range(3):  # repeated launches: per-launch counters must reset
                out = mod.kernel_fn(data, st)
            torch.cuda.synchronize()
            ok, msg = reference.check_implementation(data, out, weights)
            outs.append((ok, msg, out.float()))
        d = (outs[0][2] - outs[1][2]).abs().max().item()
        ref_ok = outs[0][0] and outs[1][0]
        bad += 0 if ref_ok else 1
        print(f"{name:40s} base {'OK ' if outs[0][0] else 'BAD'} cand {'OK ' if outs[1][0] else 'BAD'} max|cand-base| {d:.3e}"
              + ("" if ref_ok else f"  [{outs[0][1]} | {outs[1][1]}]"), flush=True)
    flush = torch.empty(128 * 1024 * 1024 // 4, dtype=torch.int32, device="cuda")
    print("indicative graph replay (" + ("H200, eager-built, not an A/B" if H200 else "sm_120 1-slot ring; NOT H200 timing") + "):", flush=True)
    for bs in (1, 8, 16):
        data = reference.generate_input(bs, "ep8", seed=4242 + bs, dist="normal", device="cuda")
        tb, tc = [], []
        for _ in range(3):
            tb.append(graph_us(lambda: base.kernel_fn(data, state), flush))
            tc.append(graph_us(lambda: cmod.kernel_fn(data, cstate), flush))
        b, c = statistics.median(tb), statistics.median(tc)
        print(f"  bs{bs}: base {b:7.1f} us  cand {c:7.1f} us  cand/base {c / b:.4f}", flush=True)
    print("LOCAL_CHECK", "OK" if bad == 0 else f"BAD {bad}", flush=True)
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
