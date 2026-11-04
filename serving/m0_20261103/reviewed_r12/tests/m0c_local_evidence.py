#!/usr/bin/env python3
"""Round-7 local evidence for M0c (T3 decision 3), judge image, this PC's sm_120 card. The M0c kernel itself is sm_90a-only
(wgmma), so it cannot run here; this shows, with REAL stock Marlin on this card:

  A. write() equivalence. M0c's epilogue helper okc_stock_first, compiled from the M0c module's own CUDA text, applied to
     d4 = acc x 2^-62 and multiplied by gsc = g x 2^62, equals stock Marlin's BF16 output bit for bit, on crafted NVFP4
     layers whose down-GEMM accumulators are EXACT by construction (one-hot inputs, few nonzero codes, power-of-two
     scales: every partial sum is representable in FP32 at stock's 2^-119 scale, subnormal or not) and straddle 2^-7.
     The same values through M0b's epilogue (bf16(d4) first) differ from stock exactly where |acc| < 2^-7 and rounding
     on the subnormal grid differs. A1 also sweeps the helper against the box's independent ref_stock_first on 2^22
     values incl. the 2^-7 boundary and ties.
  B. the case set. For the box's numerics cases (board@0, board@96 incl. every NUM_T case, early@96, late@96; the
     16,384-token prefill is left to the box), with stock A/A: the M0c module oracle (an exact model of what M0c computes)
     vs real stock under the UNCHANGED round-5 rule (bit-identical >= stock A/A - 0.10; batch / row / expert <=
     max(floor, 4 x A/A); median per configuration <= 1e-3); the box's independent reference (ref_*) vs both module
     oracles, bit for bit; and where the M0c oracle differs from the exact (M0b) oracle, with the share of completed
     GEMM outputs below 2^-7. The kernel adds its accumulation-order noise to the oracle (M0b vs its oracle on the box:
     0.93-0.997 bit-identical); on every case without such outputs M0c's output IS M0b's (same expression in that range).
  OKC_SKIP_STALE_LOCK_CLEANUP=1 OKC_GPU_STALL_S=0 OKC_GPU_MAX_S=3600 OKC_MEM=4G dev/gpurun \
      bash serving/m0_20261103/tests/m0c_local_evidence.sh
Numbers are MEASURED on sm_120 (stock + models); never timing evidence.
"""
from __future__ import annotations

import json
import math
import statistics
import sys
import types
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "box"))
import m0_box as B  # noqa: E402

DEV = "cuda"


def helper_src(mod_path: Path) -> str:
    """okc_stock_first exactly as the M0c module carries it (its #if OKC_MRND == 2 block)."""
    text = mod_path.read_text()
    i = text.index("#if OKC_MRND == 2  // serving M0c only")
    j = text.index("#endif\n", i) + len("#endif\n")
    return text[i:j]


def build_epilogues(src: str):
    from torch.utils.cpp_extension import load_inline

    cuda = ("#include <torch/extension.h>\n#include <cuda_bf16.h>\n#define OKC_MRND 2\n" + src + r'''
__global__ void epi(const float* d4, float gsc, __nv_bfloat16* m0c, __nv_bfloat16* m0b, int64_t n) {
  int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    m0c[i] = __float2bfloat16_rn(okc_stock_first(d4[i]) * gsc);                                  // M0c (OKC_MRND == 2)
    m0b[i] = __float2bfloat16_rn(__bfloat162float(__float2bfloat16_rn(d4[i])) * gsc);              // M0b (OKC_MRND == 1)
  }
}
std::vector<torch::Tensor> run(torch::Tensor d4, double gsc) {
  auto m0c = torch::empty(d4.sizes(), d4.options().dtype(torch::kBFloat16));
  auto m0b = torch::empty(d4.sizes(), d4.options().dtype(torch::kBFloat16));
  int64_t n = d4.numel();
  epi<<<(n + 255) / 256, 256>>>(d4.data_ptr<float>(), (float)gsc, (__nv_bfloat16*)m0c.data_ptr(), (__nv_bfloat16*)m0b.data_ptr(), n);
  return {m0c, m0b};
}''')
    major, minor = torch.cuda.get_device_capability()
    return load_inline(name="m0c_epilogue_check", cpp_sources="std::vector<torch::Tensor> run(torch::Tensor d4, double gsc);",
                       cuda_sources=cuda, functions=["run"], verbose=False,
                       extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{major}{minor},code=sm_{major}{minor}"])


def bits(t):
    return t.view(torch.int16)


# ---------------------------------------------------------------------------------------------- A. write() equivalence
E4M3_POW2 = {**{e: (e + 7) << 3 for e in range(-6, 9)}, -7: 0x04, -8: 0x02, -9: 0x01}  # E4M3 byte of 2^e (subnormal below -6)
E2M1_CODE = {0.5: 1, 1.0: 2, 1.5: 3, 2.0: 4, 3.0: 5, 4.0: 6, 6.0: 7}


def crafted_layer(seed: int, ntok: int, w2_scale_exps=(-6, -2)):
    """32 local experts, only expert 0 nonzero; every E4M3 block scale is a NORMAL power of two (stock's NVFP4 Marlin
    preprocessing assumes normal scales: a crafted layer with E4M3-subnormal block scales made stock disagree with the
    exact decode on ~95 % of outputs, MEASURED in this round's first attempt; real Muse Spark scale bytes are 0x44-0x7E).
    Token t is one-hot (1.0) at input feature 16 t. The gate/up global scale is 2^-7. Gate rows k < 64 hold 4.0 x 448
    there (gate = 1792 x 2^-7 = 14; SiLU(14) x up rounds to 14 x up exactly: <= 4 significant bits); up rows hold
    +-{1, 1.5, 2, 3} x 2^e (e in -6..-3: |acc| >= 2^-7, stock's normal range) x 2^-7. Each down row n holds 1-4 nonzero
    codes +-{1, 1.5, 2, 3} at random k < 64 with block scales 2^e' (e' in w2_scale_exps). Down products have <= 6
    significant bits, so every partial sum is exact in FP32 at stock's 2^-119 scale (normal: < 24 bits; subnormal: on
    the 2^-30 true-unit grid), and the accumulators straddle 2^-7 down to stock's zero (2^-15)."""
    g = torch.Generator().manual_seed(seed)
    w13 = torch.zeros((32, 8192, 2048), dtype=torch.uint8)
    w13_sf = torch.full((32, 8192, 256), 0x38, dtype=torch.uint8)       # 1.0 everywhere else
    w2 = torch.zeros((32, 4096, 2048), dtype=torch.uint8)
    w2_sf = torch.full((32, 4096, 256), 0x38, dtype=torch.uint8)
    mags = (1.0, 1.5, 2.0, 3.0)
    up = torch.zeros((64, ntok), dtype=torch.float64)
    gsc = 2.0 ** -7
    for t in range(ntok):
        col, blk = 8 * t, t                                              # feature 16 t: byte 8 t, low nibble; block t
        w13[0, :64, col] = E2M1_CODE[4.0]
        w13_sf[0, :64, blk] = 0x7E                                       # 448
        for k in range(64):
            m = mags[int(torch.randint(0, 4, (1,), generator=g))]
            neg = bool(torch.randint(0, 2, (1,), generator=g))
            e = int(torch.randint(-6, -2, (1,), generator=g))
            w13[0, 4096 + k, col] = E2M1_CODE[m] | (8 if neg else 0)
            w13_sf[0, 4096 + k, blk] = E4M3_POW2[e]
            up[k, t] = (-m if neg else m) * 2.0 ** e * gsc
    wd = torch.zeros((4096, 64), dtype=torch.float64)
    lo_e, hi_e = w2_scale_exps
    for n in range(4096):
        nterms = int(torch.randint(1, 5, (1,), generator=g))
        ks = torch.randperm(64, generator=g)[:nterms].tolist()
        sc = [int(torch.randint(lo_e, hi_e + 1, (1,), generator=g)) for _ in range(4)]   # k blocks 0..3
        for kb in range(4):
            w2_sf[0, n, kb] = E4M3_POW2[sc[kb]]
        for k in ks:
            m = mags[int(torch.randint(0, 4, (1,), generator=g))]
            neg = bool(torch.randint(0, 2, (1,), generator=g))
            byte, high = k // 2, k % 2
            code = E2M1_CODE[m] | (8 if neg else 0)
            w2[0, n, byte] |= (code << 4) if high else code
            wd[n, k] = (-m if neg else m) * 2.0 ** sc[k // 16]
    a = 14.0 * up                                                         # [64, ntok] the down GEMM's input (exact)
    acc2 = (wd @ a).T                                                     # [ntok, 4096] exact in FP64
    w = {"w13": w13.to(DEV), "w13_sf": w13_sf.view(torch.float8_e4m3fn).to(DEV),
         "w13_gs2": torch.full((32, 2), gsc, dtype=torch.float32, device=DEV), "w2": w2.to(DEV),
         "w2_sf": w2_sf.view(torch.float8_e4m3fn).to(DEV), "w2_gs": torch.ones(32, dtype=torch.float32, device=DEV)}
    return w, acc2


def stock_expert_outputs(w, x, ids, tw, lo=96):
    """Stock Marlin's per-route expert outputs [T, top_k, H] (before the finalize) on these weights."""
    from sglang.srt.layers.muse_spark_fp4_moe import MuseSpark1xFp4Experts
    from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin

    m = B.make_layer(w, lo, types.SimpleNamespace(), clone=True)
    for alias, native in (("w13_weight", "gate_up_proj"), ("w2_weight", "down_proj"), ("w13_weight_scale", "gate_up_proj_weight_scale"),
                          ("w2_weight_scale", "down_proj_weight_scale"), ("w2_weight_scale_2", "down_proj_weight_scale_2")):
        setattr(m, alias, getattr(m, native))
    m.w13_weight_scale_2 = torch.nn.Parameter(w["w13_gs2"][:, 0].contiguous(), requires_grad=False)
    prepare_moe_nvfp4_layer_for_marlin(m)
    outs, _ = MuseSpark1xFp4Experts._marlin_expert_outputs(m, x, tw, ids)
    return outs


def part_a(ext) -> dict:
    res = {"crafted": [], "sweep": {}}
    # A1: the helper vs the box's independent reference on a dense sweep (incl. the boundary and ties), FP32 inputs
    g = torch.Generator(device=DEV).manual_seed(1)
    e = torch.empty(1 << 22, device=DEV).uniform_(-30, 4, generator=g)
    acc = (2.0 ** e.double()) * torch.where(torch.rand(1 << 22, device=DEV, generator=g) < 0.5, -1.0, 1.0).double()
    acc = torch.cat([acc, torch.tensor([2.0 ** -7, -2.0 ** -7, 2.0 ** -7 * (1 - 2 ** -20), 2.0 ** -15, 3 * 2.0 ** -15,
                                        -2.0 ** -15, 0.0, 2.0 ** -14 * 127.5, 2.0 ** -14 * 126.5], dtype=torch.float64, device=DEV)])
    acc = acc.to(torch.float32).double()                                   # exactly FP32-representable accumulators
    d4 = (acc * 2.0 ** -62).to(torch.float32)                              # exact power-of-two scaling, normal range
    m0c, m0b = ext.run(d4.contiguous(), 2.0 ** 62)
    ref = B.ref_bf16(B.ref_stock_first(acc)).to(torch.bfloat16)
    sub = acc.abs() < 2.0 ** -7
    res["sweep"] = {"n": int(acc.numel()), "below_2^-7": int(sub.sum()),
                    "m0c_eq_ref": int((bits(m0c) == bits(ref)).sum()),
                    "m0b_eq_ref": int((bits(m0b) == bits(ref)).sum()),
                    "m0b_eq_ref_above_2^-7": int(((bits(m0b) == bits(ref)) | sub).sum() - sub.sum())}
    print(f"A1 sweep: {res['sweep']}", flush=True)
    # A2: real stock Marlin on crafted layers with exact accumulators
    for seed in range(4):
        ntok = 4
        w, acc2 = crafted_layer(100 + seed, ntok)
        x = torch.zeros((ntok, 4096), dtype=torch.bfloat16, device=DEV)
        for t in range(ntok):
            x[t, 16 * t] = 1.0
        ids = torch.tensor([[96, 0, 1, 2, 3, 4, 5, 6]], dtype=torch.int32, device=DEV).repeat(ntok, 1)
        tw = torch.zeros((ntok, 8), dtype=torch.float32, device=DEV)
        tw[:, 0] = 1.0
        stock = stock_expert_outputs(w, x, ids, tw)[:, 0, :].contiguous()   # [T, 4096] bf16
        acc2 = acc2.to(DEV)
        d4 = (acc2 * 2.0 ** -62).to(torch.float32)
        m0c, m0b = ext.run(d4.contiguous(), 2.0 ** 62)
        exact = B.ref_bf16(acc2).to(torch.bfloat16)
        sub = acc2.abs() < 2.0 ** -7
        normal_ok = int(((bits(stock) == bits(exact)) | sub).sum() - sub.sum())
        r = {"seed": seed, "n": int(acc2.numel()), "below_2^-7": int(sub.sum()), "normal": int((~sub).sum()),
             "stock_eq_exact_on_normal": normal_ok,
             "m0c_eq_stock": int((bits(m0c) == bits(stock)).sum()), "m0b_eq_stock": int((bits(m0b) == bits(stock)).sum()),
             "m0b_ne_stock_below_2^-7": int(((bits(m0b) != bits(stock)) & sub).sum()),
             "m0b_ne_stock_above_2^-7": int(((bits(m0b) != bits(stock)) & ~sub).sum()),
             "acc_abs_quantiles": [float(acc2.abs().quantile(q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)]}
        res["crafted"].append(r)
        print(f"A2 crafted seed {seed}: {r}", flush=True)
    # A3 (report only): the same construction with E4M3-SUBNORMAL down block scales (2^-9..2^-7) -- does stock decode them?
    w, acc2 = crafted_layer(200, 4, w2_scale_exps=(-9, -7))
    stock = stock_expert_outputs(w, x, ids, tw)[:, 0, :].contiguous()
    acc2 = acc2.to(DEV)
    want = B.ref_bf16(B.ref_stock_first(acc2)).to(torch.bfloat16)
    res["subnormal_scales"] = {"n": int(acc2.numel()), "stock_eq_stock_scale_model": int((bits(stock) == bits(want)).sum())}
    print(f"A3 E4M3-subnormal block scales (report only): {res['subnormal_scales']}", flush=True)
    return res


# ---------------------------------------------------------------------------------------------- B. the case set
def part_b() -> dict:
    mods = {v: B.load_variant(v, stub=False) for v in ("m0b", "m0c")}
    assert all(m._ORACLE_DTYPE == torch.float64 for m in mods.values())
    norm = B.make_norm(B.base_weights()["post_norm_w"])
    eff_bf16 = norm._get_effective_weight().detach().to(torch.bfloat16)
    eff = 1.0 + mods["m0c"]._kernel_norm_weight(norm).float()
    rows = []
    for kind, lo, sizes in (("board", 0, B.NUM_T), ("board", 96, B.NUM_T), ("early", 96, B.KIND_T), ("late", 96, B.KIND_T)):
        w = B.layer_weights(kind)
        layer = B.make_layer(w, lo, norm)
        gs13 = mods["m0c"]._stock_gate_global_scale(layer.gate_up_proj_weight_scale_2)
        gs2 = mods["m0c"]._stock_down_global_scale(layer.down_proj_weight_scale_2)
        stock_a, stock_b = B.marlin_stock(w, eff_bf16, lo), B.marlin_stock(w, eff_bf16, lo)
        for name, x, ids, tw, cls in B.route_cases(mods["m0c"], lo, sizes, full=True):
            m, aa = B.stock_aa(stock_a, stock_b, x, ids, tw, cls)
            oc = mods["m0c"]._reference(layer, x, ids, tw, gs13, gs2, eff, lo)     # M0c oracle (stock-scale first rounding)
            ob = mods["m0b"]._reference(layer, x, ids, tw, gs13, gs2, eff, lo)     # M0b oracle (exact)
            ref = B.ref_models(layer, eff_bf16, x, ids, tw, lo, torch.float64)
            bd = B.stock_bounds(aa)
            r = {"kind": kind, "lo": lo, "case": name, "class": cls, "T": int(x.shape[0]), "sub_share": ref["sub_share"],
                 "indep_stock_scale_eq_m0c_oracle": B.bit_equal(ref["stock_scale"], oc),
                 "indep_exact_eq_m0b_oracle": B.bit_equal(ref["exact"], ob),
                 "aa": {k: v for k, v in aa.items() if k not in ("rows", "experts")}, "bounds": bd,
                 "m0c_oracle_vs_stock": {"rel": B.rel(oc, m), "row": float(B.row_rel(oc, m).max()), "bit": B.bit_equal(oc, m)},
                 "m0b_oracle_vs_stock": {"rel": B.rel(ob, m), "row": float(B.row_rel(ob, m).max()), "bit": B.bit_equal(ob, m)},
                 "m0c_oracle_vs_m0b_oracle": {"rel": B.rel(oc, ob), "row": float(B.row_rel(oc, ob).max()), "bit": B.bit_equal(oc, ob)}}
            if cls == "iso":
                r["m0c_oracle_vs_stock"]["expert"] = B.worst(B.expert_rel(oc, m))
            # the UNCHANGED round-5 stock rule applied to the M0c oracle (tiny: oracle-gated, stock reported, as on the box)
            v = r["m0c_oracle_vs_stock"]
            checks = {"bit": B.share_ok(v["bit"], bd["bit"]), "batch": B.finite_le(v["rel"], bd["batch"]),
                      "row": B.finite_le(v["row"], bd["row"])}
            if cls == "iso":
                checks["expert"] = B.finite_le(v["expert"], bd["expert"])
            r["r5_pass"] = all(checks.values()) if cls != "tiny" else None
            r["r5_margin_bit"] = v["bit"] - bd["bit"]
            rows.append(r)
            print(f"B {kind}@{lo} {name:12} sub g2 {100 * ref['sub_share']['gemm2']:5.2f}% | indep=M0c oracle "
                  f"{r['indep_stock_scale_eq_m0c_oracle']:.4f} indep=M0b oracle {r['indep_exact_eq_m0b_oracle']:.4f} | M0c oracle vs stock "
                  f"bit {v['bit']:.4f} (floor {bd['bit']:.4f}) rel {v['rel']:.2e} row {v['row']:.2e} r5 {r['r5_pass']} | M0b oracle vs "
                  f"stock bit {r['m0b_oracle_vs_stock']['bit']:.4f} | M0c vs M0b oracle bit {r['m0c_oracle_vs_m0b_oracle']['bit']:.4f} "
                  f"rel {r['m0c_oracle_vs_m0b_oracle']['rel']:.2e}", flush=True)
        del stock_a, stock_b, layer
        torch.cuda.empty_cache()
    gated = [r for r in rows if r["r5_pass"] is not None]
    by_cfg = [r["m0c_oracle_vs_stock"]["rel"] for r in gated]
    summary = {"cases": len(rows), "gated": len(gated), "r5_pass": sum(1 for r in gated if r["r5_pass"]),
               "min_bit_margin": min(r["r5_margin_bit"] for r in gated),
               "min_bit_margin_case": min(gated, key=lambda r: r["r5_margin_bit"])["case"],
               "max_rel_vs_stock": max(r["m0c_oracle_vs_stock"]["rel"] for r in gated),
               "median_rel_vs_stock": statistics.median(by_cfg),
               "indep_identity_m0c": sum(1 for r in rows if r["indep_stock_scale_eq_m0c_oracle"] == 1.0),
               "indep_identity_m0b": sum(1 for r in rows if r["indep_exact_eq_m0b_oracle"] == 1.0),
               "m0c_differs_from_exact_cases": [(r["kind"], r["lo"], r["case"], round(r["sub_share"]["gemm2"], 4),
                                                 round(r["m0c_oracle_vs_m0b_oracle"]["bit"], 4), r["m0c_oracle_vs_m0b_oracle"]["rel"])
                                                for r in rows if r["m0c_oracle_vs_m0b_oracle"]["bit"] < 1.0],
               "m0c_differs_without_subnormal_outputs": [(r["kind"], r["lo"], r["case"]) for r in rows
                                                         if r["m0c_oracle_vs_m0b_oracle"]["bit"] < 1.0
                                                         and r["sub_share"]["gemm1"] == 0 and r["sub_share"]["gemm2"] == 0]}
    print(f"B summary: {json.dumps(summary)}", flush=True)
    return {"rows": rows, "summary": summary}


def main() -> int:
    torch.backends.cuda.matmul.allow_tf32 = False
    parts = sys.argv[1] if len(sys.argv) > 1 else "AB"
    out = {"device": torch.cuda.get_device_name(), "m0c_module_md5": B.md5(B.ART["m0c"]), "parts": parts}
    ext = build_epilogues(helper_src(B.ART["m0c"]))
    out["A"] = part_a(ext)
    if parts == "A":
        a = out["A"]
        ok_a = all(r["m0c_eq_stock"] == r["n"] and r["stock_eq_exact_on_normal"] == r["normal"] for r in a["crafted"])
        print(f"M0C_LOCAL_EVIDENCE part A only: A={ok_a}", flush=True)
        return 0 if ok_a else 1
    out["B"] = part_b()
    a = out["A"]
    ok_a = (a["sweep"]["m0c_eq_ref"] == a["sweep"]["n"] and all(r["m0c_eq_stock"] == r["n"] and r["stock_eq_exact_on_normal"] == r["normal"]
                                                                  for r in a["crafted"]))
    s = out["B"]["summary"]
    ok_b = s["r5_pass"] == s["gated"] and s["indep_identity_m0c"] == s["cases"] and s["indep_identity_m0b"] == s["cases"] \
        and not s["m0c_differs_without_subnormal_outputs"]
    out["verdict"] = {"A_write_equivalence": ok_a, "B_case_set": ok_b}
    dst = Path("/out" if Path("/out").is_dir() else HERE / "out") / "m0c_local_evidence.json"
    dst.write_text(json.dumps(out, indent=1, default=str))
    print(f"M0C_LOCAL_EVIDENCE {'OK' if ok_a and ok_b else 'BAD'} A={ok_a} B={ok_b} -> {dst}", flush=True)
    return 0 if ok_a and ok_b else 1


if __name__ == "__main__":
    sys.exit(main())
