#!/usr/bin/env python3
"""Local correctness test of the SOW kernel on this PC's RTX 5070 Ti (sm_120). NOT an H200 test, never a timing.

What runs: the exact SOW_SRC (sow_src.py) compiled for sm_120 with a 2-slot ring (99 KB smem per block), fed by the
WGS/KPERM3 bank that cand_keell_p.py's own packers build from 32 local experts drawn with the reference's NVFP4
generator. Every output is checked three ways:
  1. reference.check_implementation (the judge's FP32 reference and checks.compare, 1.5 % / 7.5 % per row);
  2. an exact-semantics torch emulation (BF16 boundaries of cand_keell_p.py), relative L2 reported and bounded;
  3. CUDA-graph replays with changing inputs, queued without syncs, must be bit-identical to the eager outputs
     of the same inputs (the kernel has fixed reduction orders and no float atomics).
Scale regimes: sc6 (SC6 + PRMT, the judge weights), prmt (wide scales, plain bytes), lut (some bytes outside the PRMT
range). Cases: M = 1..16, normal and skewed (outlier channels, hot experts), empty-local, hot-expert, repeated slots.

  OKC_SKIP_STALE_LOCK_CLEANUP=1 MAX_JOBS=1 OKC_MEM=8G dev/gpurun .venv-judge/bin/python \
      problems/moe_w4a16/smallt_onelayout_20261102/local_sow_test.py [--regimes sc6,prmt,lut] [--out FILE]
"""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time

os.environ.setdefault("CUDA_HOME", "/tmp/okc_cuda_slot")
os.environ["PATH"] = "/tmp/okc_cuda_slot/bin:" + os.environ.get("PATH", "")
os.environ.setdefault("MAX_JOBS", "1")
os.environ.setdefault("TORCH_EXTENSIONS_DIR", "/tmp/sow_ext_local")

import torch  # noqa: E402
from torch.utils.cpp_extension import load_inline  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PROB = os.path.dirname(HERE)
sys.path.insert(0, PROB)
sys.path.insert(0, HERE)
import checks  # noqa: E402
import nvfp4  # noqa: E402
import reference  # noqa: E402
from sow_src import SOW_SRC  # noqa: E402

BASE = os.path.join(PROB, "pubbase_20261102", "keell", "cand_keell_p.py")
NLOC = 32
EMAX = 128
HD = 4096


def load_base():
    spec = importlib.util.spec_from_file_location("keell_p_for_sow_test", BASE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_ext(defs, ns):
    major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}" + ("a" if major == 9 else "")
    tag = hashlib.sha1((SOW_SRC + "|".join(defs) + str(ns)).encode()).hexdigest()[:10]
    cpp = ("#include <torch/extension.h>\n"
           "void okc_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,\n"
           "             torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid);\n"
           "void okc_set_pdl(int64_t on);\nstd::vector<int64_t> okc_attrs();\n")
    return load_inline(name=f"sowlocal_{tag}_sm{arch}", cpp_sources=cpp, cuda_sources=SOW_SRC,
                       functions=["okc_run", "okc_set_pdl", "okc_attrs"],
                       extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}", "-lineinfo",
                                          f"-DOKS_NS={ns}", *defs], verbose=False)


def make_weights(regime, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    wide = regime == "prmt"
    w13, w13_sf, gs13 = nvfp4.random_weights(8192, 4096, generator=gen, device="cuda", leading=(NLOC,), wide_scales=wide)
    w2, w2_sf, gs2 = nvfp4.random_weights(4096, 4096, generator=gen, device="cuda", leading=(NLOC,), wide_scales=wide)
    if regime == "lut":  # some scale bytes outside 0x08..0x7E (subnormal e4m3, zero): exact LUT decode required
        for sf in (w13_sf, w2_sf):
            b = sf.view(torch.uint8)
            idx = torch.randint(0, b.numel(), (4096,), generator=gen, device="cuda")
            vals = torch.randint(1, 8, (4096,), generator=gen, device="cuda", dtype=torch.uint8)  # 0x01..0x07 subnormals
            b.view(-1)[idx] = vals
            b.view(-1)[idx[:256]] = 0
    return {"w13": w13, "w13_sf": w13_sf, "w13_gs": gs13.expand(NLOC).contiguous(),
            "w2": w2, "w2_sf": w2_sf, "w2_gs": gs2.expand(NLOC).contiguous(),
            "post_norm_w": (0.1 * torch.randn((HD,), generator=gen, device="cuda")).to(torch.bfloat16)}


def prepare_bank(base, weights):
    """The base's own prepare() packing, without its WGS build (wgmma does not exist on sm_120)."""
    dev = weights["w13"].device
    I, H = HD, HD
    rb, g = torch.arange(I // 8, device=dev), torch.arange(8, device=dev)
    rowsA = torch.stack((8 * rb[:, None] + g[None, :], I + 8 * rb[:, None] + g[None, :]), 1).reshape(-1)
    rowsB = torch.arange(H, device=dev)
    prmt = base.PRMT_SCALES and base._scales_prmt_exact(weights["w13_sf"], weights["w2_sf"])
    sc6w = bool(prmt) and base.SC6_WGS and base._sc6_ok(weights["w13_sf"], weights["w2_sf"])
    wa = torch.cat([base._wgs_copy(weights["w13"][e], weights["w13_sf"][e], base._kperm_rows(rowsA), sc6w) for e in range(NLOC)])
    wb = torch.cat([base._wgs_copy(weights["w2"][e], weights["w2_sf"][e], rowsB, sc6w) for e in range(NLOC)])
    dummy = torch.empty(0, dtype=torch.int32, device=dev)
    w = [wa, wa, weights["w13_gs"].clone(), wb, wb, weights["w2_gs"].clone(), dummy, weights["post_norm_w"].clone(),
         wa, wb, wa, wb, wa, wb]
    sfx = (("-DOKC_PRMTSC=1",) if prmt else ()) + (("-DOKC_SC6W=1",) if sc6w else ())
    return w, sfx


def sow_scratch(dev):
    return [torch.zeros(64 + 4 * 64, dtype=torch.int32, device=dev),
            torch.zeros(EMAX * HD + EMAX * 256, dtype=torch.float32, device=dev),
            torch.zeros(EMAX * HD, dtype=torch.bfloat16, device=dev)]


def emulate(data, weights):
    """cand_keell_p.py semantics in FP32 torch: BF16 gate/up before SiLU, BF16 product, BF16 GEMM2 x BF16(1 + w)."""
    x = data["hidden_states"].float()
    ids = data["topk_ids"].long()
    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    wn = (1.0 + weights["post_norm_w"].float()).to(torch.bfloat16).float()
    bf = lambda t: t.to(torch.bfloat16).float()  # noqa: E731
    for e in torch.unique(ids).tolist():
        if not 0 <= e < NLOC:
            continue
        tok, slot = (ids == e).nonzero(as_tuple=True)
        h = x[tok] @ nvfp4.dequantize(weights["w13"][e], weights["w13_sf"][e], weights["w13_gs"][e]).T
        gt, up = bf(h[:, :HD]), bf(h[:, HD:])
        inter = bf(torch.nn.functional.silu(gt) * up)
        y = bf(inter @ nvfp4.dequantize(weights["w2"][e], weights["w2_sf"][e], weights["w2_gs"][e]).T) * wn
        r = data["topk_weights"][tok, slot].unsqueeze(1) * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-8)
        out.index_add_(0, tok, r * y)
    return out.to(torch.bfloat16)


def special_ids(kind, M, gen):
    if kind == "empty":
        return (torch.arange(8, device="cuda") + 32).repeat(M, 1).to(torch.int32)            # no local route
    if kind == "hot":
        return torch.arange(8, device="cuda").repeat(M, 1).to(torch.int32)                   # 8 local experts, M tokens each
    if kind == "onehot":
        ids = torch.randint(32, 256, (M, 8), generator=gen, device="cuda")
        ids[:, 0] = 5                                                                         # one expert, M tokens
        return ids.to(torch.int32)
    if kind == "allslots31":
        return (torch.arange(8, device="cuda") + 24).repeat(M, 1).to(torch.int32)            # last local experts
    raise ValueError(kind)


def cases():
    out = []
    for M in range(1, 17):
        out.append((M, "normal", 1000 + M))
        out.append((M, "skewed", 2000 + M))
    for M in (1, 2, 4, 7, 8, 9, 15, 16):
        for kind in ("empty", "hot", "onehot", "allslots31"):
            out.append((M, kind, 3000 + M))
    return out


def make_data(M, kind, seed):
    if kind in ("normal", "skewed"):
        return reference.generate_input(M, "ep8", seed, dist=kind)
    d = reference.generate_input(M, "ep8", seed, dist="normal")
    gen = torch.Generator(device="cuda").manual_seed(seed)
    d["topk_ids"] = special_ids(kind, M, gen)
    w = torch.rand((M, 8), generator=gen, device="cuda")
    d["topk_weights"] = (w / w.sum(-1, keepdim=True)).float()
    return d


def run(ext, w, scratch, data, grid):
    x = data["hidden_states"].contiguous()
    out = torch.empty_like(x)
    ext.okc_run(w, scratch, x, data["topk_ids"].to(torch.int32).contiguous(), data["topk_weights"].float().contiguous(), out,
                0, NLOC, grid)
    return out


def graph_replay_test(ext, w, scratch, grid, M, datas, eager_outs):
    """Capture one call, then replay with each input copied in, all queued; outputs must equal the eager bits."""
    sx = datas[0]["hidden_states"].clone()
    sids = datas[0]["topk_ids"].to(torch.int32).clone()
    stw = datas[0]["topk_weights"].float().clone()
    sout = torch.empty_like(sx)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            ext.okc_run(w, scratch, sx, sids, stw, sout, 0, NLOC, grid)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        ext.okc_run(w, scratch, sx, sids, stw, sout, 0, NLOC, grid)
    torch.cuda.synchronize()
    reps = 6 * len(datas)
    outs = []
    for r in range(reps):
        d = datas[r % len(datas)]
        sx.copy_(d["hidden_states"], non_blocking=True)
        sids.copy_(d["topk_ids"].to(torch.int32), non_blocking=True)
        stw.copy_(d["topk_weights"].float(), non_blocking=True)
        g.replay()
        outs.append(sout.clone())
    torch.cuda.synchronize()
    bad = 0
    for r, o in enumerate(outs):
        if not torch.equal(o, eager_outs[r % len(datas)]):
            bad += 1
    return reps, bad


PDL_SRC = r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
// triggers its dependents at once, spins, then writes the dependent's inputs: a dependent that reads before its
// griddepcontrol.wait sees the previous replay's inputs
__global__ void pdl_producer(const uint4* src, uint4* dst, long long n16, long long spin) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const long long t0 = clock64();
  while (clock64() - t0 < spin) {}
  for (long long i = blockIdx.x * (long long)blockDim.x + threadIdx.x; i < n16; i += (long long)gridDim.x * blockDim.x) dst[i] = src[i];
}
void pdl_copy(torch::Tensor src, torch::Tensor dst, int64_t spin) {
  const long long n16 = (long long)(src.numel() * src.element_size() / 16);
  pdl_producer<<<8, 256, 0, at::cuda::getCurrentCUDAStream()>>>((const uint4*)src.data_ptr(), (uint4*)dst.data_ptr(), n16, spin);
}
'''


def pdl_replay_test(ext, w, scratch, grid, datas, eager_outs):
    """Graph: producer kernels (trigger first, write later) -> SOW with programmatic stream serialization."""
    major, minor = torch.cuda.get_device_capability()
    arch = f"{major}{minor}" + ("a" if major == 9 else "")
    prod = load_inline(name=f"sowpdl_{hashlib.sha1(PDL_SRC.encode()).hexdigest()[:8]}_sm{arch}",
                       cpp_sources="void pdl_copy(torch::Tensor src, torch::Tensor dst, int64_t spin);",
                       cuda_sources=PDL_SRC, functions=["pdl_copy"],
                       extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}"], verbose=False)
    M = datas[0]["hidden_states"].shape[0]
    # producer sources (changed between replays, outside the graph) and SOW's static inputs (written by the producer)
    src_x = datas[0]["hidden_states"].clone(); sx = torch.zeros_like(src_x)
    src_ids = torch.zeros((M, 8), dtype=torch.int32, device="cuda"); sids = torch.zeros_like(src_ids)
    src_tw = torch.zeros((M, 8), dtype=torch.float32, device="cuda"); stw = torch.zeros_like(src_tw)
    sout = torch.empty_like(src_x)
    spin = 40000
    def step():
        prod.pdl_copy(src_ids, sids, spin)
        prod.pdl_copy(src_tw, stw, spin)
        prod.pdl_copy(src_x, sx, spin)
        ext.okc_run(w, scratch, sx, sids, stw, sout, 0, NLOC, grid)
    def load(d):
        src_x.copy_(d["hidden_states"]); src_ids.copy_(d["topk_ids"].to(torch.int32)); src_tw.copy_(d["topk_weights"].float())
    ext.okc_set_pdl(1)
    try:
        load(datas[0])
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                step()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            step()
        torch.cuda.synchronize()
        outs = []
        reps = 4 * len(datas)
        for r in range(reps):
            load(datas[r % len(datas)])
            g.replay()
            outs.append(sout.clone())
        torch.cuda.synchronize()
    finally:
        ext.okc_set_pdl(0)
    bad = sum(int(not torch.equal(o, eager_outs[r % len(datas)])) for r, o in enumerate(outs))
    return reps, bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--regimes", default="sc6,prmt,lut")
    ap.add_argument("--ns", type=int, default=2)
    ap.add_argument("--out", default=os.path.join(HERE, "local_sow_test.json"))
    ap.add_argument("--sow-patches", default="", help="comma list of sow_v2_patches to apply (e.g. S1,S2)")
    args = ap.parse_args()
    global SOW_SRC
    if args.sow_patches:
        import sow_v2_patches
        SOW_SRC = sow_v2_patches.apply(SOW_SRC, tuple(args.sow_patches.split(",")))
    t0 = time.time()
    torch.manual_seed(0)
    base = load_base()
    grid = torch.cuda.get_device_properties(0).multi_processor_count
    report = {"gpu": torch.cuda.get_device_name(0), "capability": list(torch.cuda.get_device_capability()),
              "torch": torch.__version__, "sow_src_sha256": hashlib.sha256(SOW_SRC.encode()).hexdigest(),
              "ns": args.ns, "grid": grid, "regimes": {}, "evidence": "MEASURED local sm_120 (not H200)",
              "sow_patches": args.sow_patches}
    all_ok = True
    for regime in args.regimes.split(","):
        weights = make_weights(regime, {"sc6": 11, "prmt": 12, "lut": 13}[regime])
        w, sfx = prepare_bank(base, weights)
        expect = {"sc6": ("-DOKC_PRMTSC=1", "-DOKC_SC6W=1"), "prmt": ("-DOKC_PRMTSC=1",), "lut": ()}[regime]
        assert sfx == expect, (regime, sfx)
        tb = time.time()
        ext = build_ext(list(sfx), args.ns)
        attrs = list(ext.okc_attrs())
        rows = []
        worst_ref, worst_emu = 0.0, 0.0
        ok_regime = True
        per_m = {}
        for (M, kind, seed) in cases():
            scratch = sow_scratch("cuda")
            data = make_data(M, kind, seed)
            out = run(ext, w, scratch, data, grid)
            out2 = run(ext, w, scratch, data, grid)  # second launch: other parity, same scratch
            torch.cuda.synchronize()
            det = bool(torch.equal(out, out2))
            finite = bool(torch.isfinite(out.float()).all())
            ref_ok, ref_msg = None, ""
            local = int(((data["topk_ids"] >= 0) & (data["topk_ids"] < NLOC)).sum())
            if local > 0:
                ref_ok, ref_msg = reference.check_implementation(data, out, weights)
            else:
                ref_ok = bool((out == 0).all())
                ref_msg = "empty-local exact zero" if ref_ok else "empty-local output not zero"
            emu = emulate(data, weights)
            emu_rel = float((out.float() - emu.float()).norm() / emu.float().norm().clamp(min=1e-12)) if local else 0.0
            if ref_ok and local:
                ref = reference.ref_kernel(data, weights)
                worst_ref = max(worst_ref, float((out.float() - ref.float()).norm() / ref.float().norm()))
            worst_emu = max(worst_emu, emu_rel)
            ok = bool(ref_ok) and det and finite and emu_rel < 5e-3
            ok_regime &= ok
            rows.append({"M": M, "kind": kind, "seed": seed, "local_routes": local, "ok": ok, "ref": ref_msg,
                         "emu_rel_l2": emu_rel, "deterministic": det, "finite": finite})
            per_m.setdefault(M, []).append((data, out))
            if not ok:
                print(f"FAIL regime={regime} M={M} kind={kind}: ref={ref_msg} emu={emu_rel:.3e} det={det} finite={finite}", flush=True)
        # queued graph replays with changing inputs, per M
        replay = {}
        for M in sorted(per_m):
            datas = [d for d, _ in per_m[M]]
            eager = [o for _, o in per_m[M]]
            scratch = sow_scratch("cuda")
            reps, bad = graph_replay_test(ext, w, scratch, grid, M, datas, eager)
            replay[M] = {"replays": reps, "mismatch": bad}
            ok_regime &= bad == 0
            if bad:
                print(f"FAIL regime={regime} M={M}: {bad}/{reps} queued replays differ from eager", flush=True)
            if M in (1, 8, 16):
                reps2, bad2 = pdl_replay_test(ext, w, sow_scratch("cuda"), grid, datas, eager)
                replay[M].update(pdl_replays=reps2, pdl_mismatch=bad2)
                ok_regime &= bad2 == 0
                if bad2:
                    print(f"FAIL regime={regime} M={M}: {bad2}/{reps2} PDL replays differ from eager", flush=True)
        report["regimes"][regime] = {"defines": list(sfx), "attrs": attrs, "build_s": round(time.time() - tb, 1),
                                     "cases": len(rows), "failed": [r for r in rows if not r["ok"]],
                                     "worst_rel_l2_vs_reference": worst_ref, "worst_rel_l2_vs_emulation": worst_emu,
                                     "replay": replay, "ok": ok_regime, "rows": rows}
        all_ok &= ok_regime
        print(f"regime={regime} ok={ok_regime} cases={len(rows)} worst_ref={worst_ref:.3e} worst_emu={worst_emu:.3e} "
              f"attrs={attrs} replays={sum(v['replays'] for v in replay.values())} "
              f"replay_mismatch={sum(v['mismatch'] for v in replay.values())} "
              f"pdl_replays={sum(v.get('pdl_replays', 0) for v in replay.values())} "
              f"pdl_mismatch={sum(v.get('pdl_mismatch', 0) for v in replay.values())}", flush=True)
        del ext, w, weights
        torch.cuda.empty_cache()
    report["ok"] = all_ok
    report["wall_s"] = round(time.time() - t0, 1)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)
    print("ALL OK" if all_ok else "FAILURES", flush=True)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
