#!/usr/bin/env python3
"""Kernel-path check of the SGLang MoE port (sglang/srt/layers/moe/muse_spark_fast_moe.py), serving shapes.

Local, this PC's RTX 5070 Ti (sm_120), system nvcc 13.4 behind the compile slots (judge 13.0: build_check.sh):
  OKC_MEM=12G dev/gpurun timeout 3600 .venv-judge/bin/python serving/rehearsal_2026-10-30/port_check.py
  Only the skinny WS builds run here (TINY / TINY2 / MID, T <= 16 = c=1 verify T=8, decode T=1/4/16), with a 1-slot
  ring as in problems/moe_w4a16/unitready/local_check.py. The WGS build (T >= 17) is sm_90a wgmma: box only.

Box, H200, judge image, patched tree on PYTHONPATH:
  python3 serving/rehearsal_2026-10-30/port_check.py --h200 --out h200/results/serving_rehearsal/port_check.json
  Every build, T up to 1024, all layouts, prepare_layer end to end on a stand-in layer (real norm class), the
  _check_layer refusals, and stock Marlin (prepare_moe_nvfp4_layer_for_marlin + _marlin_expert_outputs +
  fused_post_expert_norm_weighted_sum) side by side: rel errors, ours-vs-Marlin agreement and graph-replay times.

Pass criteria: every case rel L2 < 1e-2 vs the FP32 reference of the stock math (and the board's own check at lo=0);
split vs full (placeholder slots never read), lo=32 vs lo=0 with the same experts, graph replay vs eager, wgs vs split
(T > 16) all within rel 1e-3. AMENDED 2026-10-29 before any box run: these were "bitwise"; the first local run showed
c1b differs between identical launches, so bitwise is now reported (and REPEATS-launch spread measured), not required.
Prints PORT_CHECK OK|BAD n.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import types

H200 = "--h200" in sys.argv
WITH_SG = H200 or "--with-sglang" in sys.argv  # real SGLang classes + the stock Marlin comparison (judge image)
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
PORT = os.path.join(ROOT, "serving/sglang/python/sglang/srt/layers/moe/muse_spark_fast_moe.py")
if not H200 and os.path.isdir("/tmp/okc_cuda_slot"):  # system nvcc 13.4 behind the 3 compile slots (13.0 host headers clash with this glibc); private build dir
    os.environ.setdefault("CUDA_HOME", "/tmp/okc_cuda_slot")
    os.environ["PATH"] = os.environ["CUDA_HOME"] + "/bin:" + os.environ.get("PATH", "")
    os.environ.setdefault("MAX_JOBS", "1")
    os.environ.setdefault("TORCH_EXTENSIONS_DIR", "/tmp/okc_rh_ext")

import torch  # noqa: E402

sys.path.insert(0, os.path.join(ROOT, "problems/moe_w4a16"))
import reference  # noqa: E402

REPEATS = 5
# c1b is not bitwise run-to-run deterministic (float-atomic per-token sum of squares; MEASURED 2026-10-29 on sm_120),
# so "same computation" comparisons use a tolerance an order below the 1e-2 correctness bar, and bitwise is reported.
SAME_TOL = 1e-3
LOCAL_DEFS = ("-DOKC_NS=1", "-DOKC_NSF=1", "-DOKC_FT_T=16")
DEV = torch.device("cuda")


def load_port():
    if H200:  # the real import path of the patched tree (PYTHONPATH = the overlay or serving/sglang/python)
        import hashlib
        import sglang.srt.layers.moe.muse_spark_fast_moe as mod
        same = hashlib.md5(open(mod.__file__, "rb").read()).digest() == hashlib.md5(open(PORT, "rb").read()).digest()
        assert same, f"imported port {mod.__file__} differs from {PORT}"
        return mod
    text = open(PORT, encoding="utf-8").read()
    text = text.replace('name=f"sgl_msfm_c1b_{tag}_sm{arch}"', 'name=f"pc_{tag}_sm{arch}"', 1)
    mod = types.ModuleType("fast_moe_local")
    mod.__file__ = PORT
    exec(compile(text, PORT, "exec"), mod.__dict__)

    def localize(defs):
        return tuple("-DOKC_FAST1=1" if d.startswith("-DOKC_FAST1=") else d for d in defs) + LOCAL_DEFS
    for k in ("TINY_DEFINES", "TINY2_DEFINES", "MID_DEFINES"):
        setattr(mod, k, localize(getattr(mod, k)))
    return mod


class StandInNorm(torch.nn.Module):
    """Local stand-in for MuseSpark1xRMSNormWithInputScale (the box run uses the real class)."""

    def __init__(self, eff):
        super().__init__()
        self.eps = 1e-8
        self._eff = eff

    def _get_effective_weight(self):
        return self._eff


def make_norm(w_raw: torch.Tensor):
    if not WITH_SG:
        return StandInNorm((w_raw.float() + 1.0).to(torch.bfloat16))
    from sglang.srt.layers.muse_spark_layers import MuseSpark1xRMSNormWithInputScale
    n = MuseSpark1xRMSNormWithInputScale(4096, eps=1e-8, has_weight=True, is_post_norm=True, zero_centered_gamma=True,
                                         post_norm_gain_center_type="one", residual_id=2 * 59 + 2).to(DEV)
    with torch.no_grad():
        n.weight.copy_(w_raw.to(n.weight.dtype))
    n.precompute_effective_weight()
    return n


class StandInLayer(torch.nn.Module):
    """The attributes MuseSpark1xFp4Experts exposes to the hook, in the checkpoint layout."""

    def __init__(self, w, offset: int, n_global: int, norm):
        super().__init__()
        P = lambda t: torch.nn.Parameter(t.contiguous(), requires_grad=False)  # noqa: E731
        self.gate_up_proj = P(w["w13"])
        self.gate_up_proj_weight_scale = P(w["w13_sf"])
        self.gate_up_proj_weight_scale_2 = P(w["w13_gs2"])
        self.down_proj = P(w["w2"])
        self.down_proj_weight_scale = P(w["w2_sf"])
        self.down_proj_weight_scale_2 = P(w["w2_gs"])
        self.moe_runner_config = types.SimpleNamespace(is_gated=True)
        self.quant_config = types.SimpleNamespace(group_size=16)
        self.expert_tp = False
        self.num_local_experts, self.hidden_size, self.intermediate_size_per_partition, self.top_k = 32, 4096, 4096, 8
        self.num_experts = 32
        self.params_dtype = torch.bfloat16
        self.local_expert_offset = offset
        self.global_num_experts = n_global
        emap = None
        if n_global != 32:
            emap = torch.full((n_global,), -1, dtype=torch.int32)
            emap[offset:offset + 32] = torch.arange(32, dtype=torch.int32)
            emap = emap.to(DEV)
        self.register_buffer("_expert_map", emap, persistent=False)
        self.post_expert_norm = norm


def layer_weights(seed=reference.WEIGHTS_SEED):
    """Board weights for 32 experts, plus a real-format [E, 2] gate/up global scale whose up column differs
    (ratio 0.45..7.1 as in real late layers) and a per-expert spread of the gate column."""
    full = reference.generate_weights(seed, device="cuda")
    w = {k: (v[:32].clone() if v.dim() and v.shape[0] == 256 else v.clone()) for k, v in full.items()}
    del full
    torch.cuda.empty_cache()
    g = torch.Generator(device="cpu").manual_seed(7)
    spread = torch.exp(torch.empty(32).uniform_(math.log(0.5), math.log(2.0), generator=g)).to(DEV)
    ratio = torch.exp(torch.empty(32).uniform_(math.log(0.45), math.log(7.08), generator=g)).to(DEV)
    gate = w["w13_gs"].float() * spread
    w["w13_gs2"] = torch.stack((gate, gate * ratio), 1).contiguous()
    w["w2_gs"] = w["w2_gs"].float().contiguous()
    return w


def board_weights(w, port):
    """The board's reference.ref_kernel on the stock-equivalent weights: gate column, bf16-rounded global
    scales, and the norm weight w' = bf16(eff - 1) (exactly the gain stock multiplies by)."""
    eff = (w["post_norm_w"].float() + 1.0).to(torch.bfloat16).float()
    bw = {"w13": w["w13"], "w13_sf": w["w13_sf"], "w13_gs": port._stock_gate_global_scale(w["w13_gs2"]),
          "w2": w["w2"], "w2_sf": w["w2_sf"], "w2_gs": w["w2_gs"].to(torch.bfloat16).float(),
          "post_norm_w": (eff - 1.0).to(torch.bfloat16)}
    return bw  # ref_kernel only indexes the local experts [0, 32)


def cases(max_t: int):
    out = []
    for t in (1, 2, 3, 4, 5, 6, 8, 9, 12, 16, 17, 24, 32, 33, 64, 128, 129, 256, 384, 385, 1024):
        if t > max_t:
            continue
        for seed in (11, 12):
            out.append((f"T{t} normal s{seed}", reference.generate_input(t, "ep8", seed=seed, dist="normal", device="cuda")))
    for t in (4, 8, 16, 128):
        if t <= max_t:
            out.append((f"T{t} skewed", reference.generate_input(t, "ep8", seed=99, dist="skewed", device="cuda")))

    def custom(t, local_sets, seed=7):
        g = torch.Generator(device="cuda").manual_seed(seed)
        x = torch.randn((t, 4096), generator=g, device="cuda").to(torch.bfloat16)
        ids = torch.empty((t, 8), dtype=torch.int32)
        for i in range(t):
            loc = list(local_sets[i % len(local_sets)])
            ids[i] = torch.tensor(loc + [64 + 8 * i % 150 + k for k in range(8 - len(loc))], dtype=torch.int32)
        wt = torch.rand((t, 8), generator=g, device="cuda") + 0.1
        return {"hidden_states": x, "topk_ids": ids.cuda(), "topk_weights": (wt / wt.sum(-1, keepdim=True)).float(),
                "config": {"bs": t, "local_start": 0, "local_count": 32, "n_experts": 256, "top_k": 8}}
    out += [("T1 one expert", custom(1, [[5]])), ("T3 one expert", custom(3, [[5]])),
            ("T16 one expert x16 (MID split)", custom(16, [[0]])), ("T16 9-token expert", custom(16, [[0, 1], [0], [2, 3, 4]])),
            ("T8 all-8-local", custom(8, [list(range(8)), list(range(8, 16))])),
            ("T8 no local route", custom(8, [[]]))]
    return out


def graph_out(port, fast, x, ids, tw):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        port._run(fast, x, ids, tw)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y = port._run(fast, x, ids, tw)
    g.replay()
    torch.cuda.synchronize()
    out = y.clone()
    del g
    return out


def rel(a, b):
    d = float(b.float().norm())
    return float((a.float() - b.float()).norm()) / d if d > 0 else float((a.float() - b.float()).norm())


def check_refusals(port, w, norm, results):
    """_check_layer must refuse each broken precondition (box: real norm class; local: stub import)."""
    bad = 0
    if not WITH_SG:
        stub = types.ModuleType("sglang.srt.layers.muse_spark_layers")
        stub.MuseSpark1xRMSNormWithInputScale = StandInNorm
        for name in ("sglang", "sglang.srt", "sglang.srt.layers"):
            sys.modules.setdefault(name, types.ModuleType(name))
        sys.modules["sglang.srt.layers.muse_spark_layers"] = stub
    if not H200:
        real_cap = torch.cuda.get_device_capability
        torch.cuda.get_device_capability = lambda *a, **k: (9, 0)
    try:
        good = StandInLayer(w, 0, 256, norm)
        r = port._check_layer(good, 16)
        print(f"  refusal: good layer -> {r!r}", flush=True)
        bad += r is not None
        mutations = {
            "group 32": lambda L: (L, 32),
            "expert tp": lambda L: (setattr(L, "expert_tp", True), (L, 16))[1],
            "fp16 params": lambda L: (setattr(L, "params_dtype", torch.float16), (L, 16))[1],
            "sf byte 0x00": lambda L: (L.gate_up_proj_weight_scale.data.view(torch.uint8).view(-1).__setitem__(5, 0), (L, 16))[1],
            "negative gs": lambda L: (L.down_proj_weight_scale_2.data.__setitem__(3, -1.0), (L, 16))[1],
            "offset 240": lambda L: (setattr(L, "local_expert_offset", 240), (L, 16))[1],
            "norm eps 1e-6": lambda L: (setattr(L.post_expert_norm, "eps", 1e-6), (L, 16))[1],
            "missing param": lambda L: (L._parameters.pop("down_proj"), (L, 16))[1],
        }
        for name, mut in mutations.items():
            wl = {k: v.clone() for k, v in w.items()}
            L = StandInLayer(wl, 0, 256, make_norm(w["post_norm_w"]))
            L2, gsz = mut(L)
            r = port._check_layer(L2, gsz)
            print(f"  refusal: {name:14s} -> {r!r}", flush=True)
            bad += r is None
            results.append({"refusal": name, "reason": r})
    finally:
        if not H200:
            torch.cuda.get_device_capability = real_cap
    return bad


def marlin_stock(w, eff_bf16, offset, n_global):
    """Stock SGLang's Marlin path on the same experts (box only)."""
    from sglang.srt.layers.muse_spark_fp4_moe import MuseSpark1xFp4Experts
    from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin
    from sglang.kernels.ops.muse_spark_v12.fused_post_expert_norm_weighted_sum_triton import (
        fused_post_expert_norm_weighted_sum)
    m = StandInLayer(w, offset, n_global, StandInNorm(eff_bf16))
    for alias, native in (("w13_weight", "gate_up_proj"), ("w2_weight", "down_proj"), ("w13_weight_scale", "gate_up_proj_weight_scale"),
                          ("w2_weight_scale", "down_proj_weight_scale"), ("w2_weight_scale_2", "down_proj_weight_scale_2")):
        setattr(m, alias, getattr(m, native))
    m.w13_weight_scale_2 = torch.nn.Parameter(w["w13_gs2"][:, 0].contiguous(), requires_grad=False)  # modelopt's collapse
    prepare_moe_nvfp4_layer_for_marlin(m)

    def run(x, ids, tw):
        outs, local_ids = MuseSpark1xFp4Experts._marlin_expert_outputs(m, x, tw, ids)
        return fused_post_expert_norm_weighted_sum(outs, tw, norm_weight=eff_bf16, eps=1e-8, weight_first=True,
                                                   slot_expert_ids=local_ids)
    return run


NATIVES = ("gate_up_proj", "gate_up_proj_weight_scale", "gate_up_proj_weight_scale_2", "down_proj",
           "down_proj_weight_scale", "down_proj_weight_scale_2")


def fault_injection(port, w, results):
    """Each injected fault must make prepare_layer return None, leave the six checkpoint-layout tensors present and
    unchanged, and the layer must then compute exactly what unpatched stock Marlin computes (bitwise)."""
    from sglang.srt.layers.muse_spark_layers import MuseSpark1xRMSNormWithInputScale
    bad = 0
    d = reference.generate_input(8, "ep8", seed=808, dist="normal", device="cuda")
    x, ids, tw = d["hidden_states"], d["topk_ids"].to(torch.int32), d["topk_weights"]
    good_norm = make_norm(w["post_norm_w"])
    eff = good_norm._get_effective_weight().to(torch.bfloat16)
    ref_out = marlin_stock({k: v.clone() for k, v in w.items()}, eff, 0, 256)(x, ids, tw)
    torch.cuda.empty_cache()

    def inexact():
        n = make_norm(w["post_norm_w"])
        with torch.no_grad():
            n.weight[0] = -0.99  # eff = 1 - 0.99 in bf16: 1 + bf16(eff - 1) != eff
        n.precompute_effective_weight()
        return n

    def eps6():
        n = make_norm(w["post_norm_w"])
        n.eps = 1e-6
        return n
    faults = {"wrong norm class": (lambda: StandInNorm(eff), None),
              "norm eps 1e-6": (eps6, None),
              "inexact gain": (inexact, None),
              "build error": (lambda: make_norm(w["post_norm_w"]), "build")}
    if H200:
        faults["self-test miss"] = (lambda: make_norm(w["post_norm_w"]), "selftest")
    real_cap, real_build, real_tol = torch.cuda.get_device_capability, port._build_modules, port._SELFTEST_TOL
    for name, (mk_norm, patch) in faults.items():
        L = StandInLayer({k: v.clone() for k, v in w.items()}, 0, 256, mk_norm())
        snap = {k: getattr(L, k).detach().clone() for k in NATIVES}
        if not H200:
            torch.cuda.get_device_capability = lambda *a, **k: (9, 0)
        if patch == "build":
            def boom(*a, **k):
                raise RuntimeError("injected build failure")
            port._build_modules = boom
        if patch == "selftest":
            port._SELFTEST_TOL = 0.0
        try:
            r = port.prepare_layer(L, group_size=16)
        finally:
            torch.cuda.get_device_capability, port._build_modules, port._SELFTEST_TOL = real_cap, real_build, real_tol
            port._BUILD_ERROR.clear()  # the injected build failure must not poison the later cases
        untouched = all(k in L._parameters and torch.equal(getattr(L, k), snap[k]) for k in NATIVES)
        n_eff = L.post_expert_norm._get_effective_weight().to(torch.bfloat16)
        lw = {"w13": L.gate_up_proj.data, "w13_sf": L.gate_up_proj_weight_scale.data, "w13_gs2": L.gate_up_proj_weight_scale_2.data,
              "w2": L.down_proj.data, "w2_sf": L.down_proj_weight_scale.data, "w2_gs": L.down_proj_weight_scale_2.data}
        same = None
        if torch.equal(n_eff, eff):  # same norm gain: the fallback must reproduce stock bit for bit
            same = torch.equal(marlin_stock(lw, n_eff, 0, 256)(x, ids, tw), ref_out)
        del L, lw, snap
        torch.cuda.empty_cache()
        ok = r is None and untouched and same in (True, None)
        bad += not ok
        results.append({"fault": name, "returned_none": r is None, "natives_untouched": untouched, "stock_bitwise": same})
        print(f"  fault {name:16s} -> {'OK ' if ok else 'BAD'} none={r is None} untouched={untouched} stock_bitwise={same}", flush=True)
    return bad


def timed(fn, reps=25):
    flush = torch.empty(64 * 1024 * 1024, dtype=torch.float32, device=DEV)  # 256 MB, read-only flush
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    ts = []
    for _ in range(reps):
        flush.sum()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        g.replay()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1000.0)
    del g
    return statistics.median(ts)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--h200", action="store_true")
    ap.add_argument("--with-sglang", action="store_true", help="local judge-image run: real classes + Marlin at T <= 16")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    port = load_port()
    t_max = 1024 if H200 else 16
    layouts = ("split", "wgs", "full") if H200 else ("split", "full")
    w = layer_weights()
    norm = make_norm(w["post_norm_w"])
    norm_w = port._kernel_norm_weight(norm)
    assert norm_w is not None, "norm gain not exact"
    results, bad = [], 0
    print(f"device {torch.cuda.get_device_name()} cap {torch.cuda.get_device_capability()} torch {torch.__version__} "
          f"mode {'h200' if H200 else 'local sm_120 (WS builds only)'}", flush=True)

    layers = {lo: StandInLayer(w, lo, 256, norm) for lo in (0, 32)}
    fasts = {}
    for lo, L in layers.items():
        for lay in (layouts if lo == 0 else ("split",)):
            if H200:
                for d in port._modules_for(lay, ("-DOKC_PRMTSC=1",)):
                    port._ext(d)
            fasts[(lo, lay)] = port.FastMoe(weights=port._build_weights(L, lay, norm_w), local_start=lo,
                                            sfx=("-DOKC_PRMTSC=1",), layout=lay, post_expert_norm=norm, device=DEV)
    torch.cuda.synchronize()
    print(f"built {len(fasts)} states; GPU mem {torch.cuda.memory_allocated() / 2**30:.2f} GiB", flush=True)

    gs13 = port._stock_gate_global_scale(w["w13_gs2"])
    gs2 = w["w2_gs"].to(torch.bfloat16).float()
    eff = 1.0 + norm_w.float()
    bw = board_weights(w, port)
    graphed = set()
    for name, data in cases(t_max):
        x, ids0, tw = data["hidden_states"], data["topk_ids"].to(torch.int32), data["topk_weights"]
        t = x.shape[0]
        row = {"case": name, "T": t}
        outs, noise = {}, {}
        for lay in layouts:
            f = fasts[(0, lay)]
            runs = [port._run(f, x, ids0, tw) for _ in range(REPEATS)]
            torch.cuda.synchronize()
            row[f"repeat_bitwise_{lay}"] = all(torch.equal(runs[0], r) for r in runs[1:])
            noise[lay] = max(rel(r, runs[0]) for r in runs[1:])
            outs[lay] = runs[0]
        row["repeat_rel_max"] = noise
        ref = port._reference(layers[0], x, ids0, tw, gs13, gs2, eff, 0)
        row["rel_ref"] = {lay: rel(o, ref) for lay, o in outs.items()}
        if bool((ref != 0).any()):
            ok_board, msg = reference.check_implementation(data, outs["split"], bw)
        else:  # no local route: the output must be exactly zero
            ok_board, msg = not bool((outs["split"] != 0).any()), "no local route: all-zero output"
        row["board_check"] = msg
        cmp = {"split_vs_full": (outs["split"], outs["full"])}
        if "wgs" in outs and t > 16:  # both on the WGS build
            cmp["wgs_vs_split"] = (outs["wgs"], outs["split"])
        ids32 = torch.where(ids0 < 32, ids0 + 32, torch.where(ids0 < 64, ids0 - 32, ids0))  # swap blocks 0-31 / 32-63
        cmp["ep32_vs_ep0"] = (port._run(fasts[(32, "split")], x, ids32, tw), outs["split"])
        bucket = ("T" if t <= 4 else "T2" if t <= 8 else "M" if t <= 16 else "W") + ("c" if t > 384 else "")
        if bucket not in graphed:
            graphed.add(bucket)
            cmp["graph_vs_eager"] = (graph_out(port, fasts[(0, "split")], x, ids0, tw), outs["split"])
        row["cmp_rel"] = {k: rel(a, b) for k, (a, b) in cmp.items()}
        row["cmp_bitwise"] = {k: torch.equal(a, b) for k, (a, b) in cmp.items()}
        okr = all(v < 1e-2 for v in row["rel_ref"].values())
        good = okr and ok_board and all(v <= SAME_TOL for v in row["cmp_rel"].values())
        bad += not good
        results.append(row)
        print(f"{name:30s} {'OK ' if good else 'BAD'} ref " + " ".join(f"{k}={v:.2e}" for k, v in row["rel_ref"].items())
              + f" | board {msg.split(' (')[0]} | noise " + " ".join(f"{k}={v:.1e}" for k, v in noise.items())
              + " | " + " ".join(f"{k}={v:.1e}{'(=)' if row['cmp_bitwise'][k] else ''}" for k, v in row["cmp_rel"].items()),
              flush=True)

    out0 = port._run(fasts[(0, "split")], torch.empty((0, 4096), dtype=torch.bfloat16, device=DEV),
                     torch.empty((0, 8), dtype=torch.int32, device=DEV), torch.empty((0, 8), device=DEV))
    print(f"T0 -> {tuple(out0.shape)}", flush=True)
    bad += tuple(out0.shape) != (0, 4096)

    bad += check_refusals(port, w, norm, results)

    if H200:  # end to end prepare_layer
        for lay in (None, "split"):  # None = the default (wgs)
            L = StandInLayer({k: v.clone() for k, v in w.items()}, 0, 256, make_norm(w["post_norm_w"]))
            fast = port.prepare_layer(L, group_size=16) if lay is None else port.prepare_layer(L, group_size=16, layout=lay)
            print(f"prepare_layer(layout={lay or 'default'}) -> {fast.layout if fast is not None else None}", flush=True)
            bad += fast is None or fast.layout != (lay or "wgs")
    if WITH_SG:  # stock Marlin side by side
        n_rows = 0
        want_rows = 2 * len([t for t in (1, 4, 8, 16, 32, 128, 256) if t <= t_max])
        try:  # a gate: every row must run, and ours must pass the reference at every row
            eff_bf16 = norm._get_effective_weight().to(torch.bfloat16)
            for lo in (0, 32):
                stock = marlin_stock({k: v.clone() for k, v in w.items()}, eff_bf16, lo, 256)
                for t in [t for t in (1, 4, 8, 16, 32, 128, 256) if t <= t_max]:
                    d = reference.generate_input(t, "ep8", seed=500 + t, dist="normal", device="cuda")
                    x, ids, tw = d["hidden_states"], d["topk_ids"].to(torch.int32), d["topk_weights"]
                    if lo:
                        ids = torch.where(ids < 32, ids + 32, torch.where(ids < 64, ids - 32, ids))
                    ours = port._run(fasts[(lo, "split")], x, ids, tw)
                    theirs = stock(x, ids, tw)
                    ref = port._reference(layers[lo], x, ids, tw, gs13, gs2, eff, lo)
                    us_o = timed(lambda: port._run(fasts[(lo, "split")], x, ids, tw))
                    us_s = timed(lambda: stock(x, ids, tw))
                    row = {"marlin_T": t, "lo": lo, "rel_ours_ref": rel(ours, ref), "rel_marlin_ref": rel(theirs, ref),
                           "rel_ours_marlin": rel(ours, theirs), "max_abs_ours_marlin": float((ours.float() - theirs.float()).abs().max()),
                           "bitwise_frac": float((ours == theirs).float().mean()), "us_ours": us_o, "us_marlin": us_s}
                    results.append(row)
                    n_rows += 1
                    bad += not (row["rel_ours_ref"] < 1e-2 and row["rel_marlin_ref"] < 1e-2)
                    print("  marlin " + " ".join(f"{k}={v:.3e}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"  marlin comparison failed: {type(exc).__name__}: {exc}", flush=True)
            results.append({"marlin_error": f"{type(exc).__name__}: {exc}"})
        if n_rows != want_rows:
            print(f"  marlin comparison: {n_rows} of {want_rows} rows", flush=True)
            bad += 1
        stock = None
        fasts.clear()
        layers.clear()
        torch.cuda.empty_cache()  # the 16 GB local card cannot hold the states above and the fault cases' repacks
        bad += fault_injection(port, w, results)
    print("PORT_CHECK", "OK" if bad == 0 else f"BAD {bad}", flush=True)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump({"bad": bad, "h200": H200, "results": results}, fh, indent=1, default=str)
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
