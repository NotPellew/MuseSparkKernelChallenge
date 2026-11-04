#!/usr/bin/env python3
"""Round-6 diagnosis of the H200 numerics FAIL (h200/results/m0qual_20261103T065326Z, late@96 x2^-8_T32): stock Marlin vs
the exact model, per element, on THIS PC's sm_120 card (stock Marlin and the FP64 oracle run here; the M0b kernel is
sm_90a-only, so M0b's side comes from the box's own stage_numerics.json / numerics_rows.pt).

The box's exact weights, inputs and stock wrapper are reused (box/m0_box.py: layer_weights, route_cases, marlin_stock,
make_layer, make_norm), so every case here is the box's case. Per case:
  M      stock Marlin (one prepared copy, first run), plus its A/A arm (rerun; a second prepared copy)
  O      the module's oracle (_reference, FP64): the exact model with stock's BF16 points, first rounding at full scale
  O_re   this file's re-implementation of O (asserted bit-identical to O on every case: the models below share its code)
  Os     the stock-scale model: O with stock Marlin's documented arithmetic added -- its NVFP4 decode keeps the
         accumulator at 2^-119 x the true value (marlin_utils_fp4.py: global scale x 2^(126 - 7)) and write() rounds that
         FP32 value to BF16 there, i.e. on the BF16 SUBNORMAL grid (2^-133 = 2^-14 in true units) wherever |acc| < 2^-7
  Os_ftz Os with the FP32 accumulator flushed to zero below 2^-126 (the alternative mechanism, a flushing datapath)
Metrics: rel L2, worst row, bit-identical share for every pair; per GEMM the share of outputs with |acc| < 2^-7 (the
outputs stock rounds on the subnormal grid); at the failing case the per-element split of {O != M} by whether Os == M;
per row the box's M0b-vs-stock / M0b-vs-oracle distances next to the local O-vs-stock distance.
  OKC_SKIP_STALE_LOCK_CLEANUP=1 OKC_GPU_STALL_S=0 OKC_GPU_MAX_S=3600 OKC_MEM=4G dev/gpurun \
      bash serving/m0_20261103/tests/stock_subnormal_probe.sh
Numbers are MEASURED on sm_120 (stock + models) or copied from the box files (labelled box); never timing evidence.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "box"))
import m0_box as B  # noqa: E402

S119 = 2.0 ** -119            # stock's accumulator scale (BF16 activations: exponent bias 2^7 - 2^1 = 126, minus 7)
SUB = 2.0 ** -7               # |acc| below this is subnormal at 2^-119 (2^-126 is the FP32 / BF16 normal minimum)
BOX = Path(os.environ.get("M0_PROBE_BOX", "/box"))
LO = 96
SWEEP = (6, 0, -2, -4, -5, -6, -7, -8, -9, -10, -12, -16, -20)


def bit(a, b) -> float:
    return float((a.view(torch.int16) == b.view(torch.int16)).float().mean())


def pair(a, b) -> dict:
    return {"rel": B.rel(a, b), "row": float(B.row_rel(a, b).max()), "bit": bit(a, b)}


class Models:
    """O re-implemented with a switchable first rounding; mirrors the module's _reference / _oracle_expert / _oracle_gemm
    line for line (asserted bit-identical to the module's O on every case)."""

    def __init__(self, mod):
        self.mod = mod
        self.stats = {}

    def gemm(self, a, codes, sf, gs, mode: str, tag: str):
        m = self.mod
        acc = a @ m._dequant(codes, sf, torch.ones((), device=codes.device)).T
        st = self.stats.setdefault(tag, [0, 0])
        st[0] += int((acc.abs() < SUB).sum())
        st[1] += acc.numel()
        if mode == "exact":
            first = m._bf16(acc)
        else:
            s = (acc.cpu() * S119).to(torch.float32)          # stock's FP32 accumulator (subnormal grid 2^-149 below 2^-126)
            if mode == "stock_ftz":
                s = torch.where(s.abs() < 2.0 ** -126, torch.zeros_like(s), s)
            first = (s.to(torch.bfloat16).to(torch.float64) / S119).to(device=acc.device, dtype=acc.dtype)
        return m._bf16(first * gs.to(m._ORACLE_DTYPE))

    def expert(self, xe, w13, s13, w2, s2, gs13, gs2, eff, mode):
        m = self.mod
        h = self.gemm(xe, w13, s13, gs13, mode, "gemm1")
        gate, up = h[:, :m._INTER], h[:, m._INTER:]
        a = m._bf16(gate / (1.0 + torch.exp(-gate)) * up)
        y = self.gemm(a, w2, s2, gs2, mode, "gemm2")
        z = y * eff
        return z * torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + m._POST_NORM_EPS)

    def reference(self, layer, x, ids, tw, gs13, gs2, eff, lo, mode):
        m = self.mod
        out = torch.zeros((x.shape[0], m._HIDDEN), dtype=m._ORACLE_DTYPE, device=x.device)
        xd, effd = x.to(m._ORACLE_DTYPE), eff.to(m._ORACLE_DTYPE)
        for e in torch.unique(ids).tolist():
            if not lo <= e < lo + m._LOCAL_EXPERTS:
                continue
            le = e - lo
            tok, slot = (ids == e).nonzero(as_tuple=True)
            z = self.expert(xd[tok], layer.gate_up_proj[le], layer.gate_up_proj_weight_scale[le], layer.down_proj[le],
                            layer.down_proj_weight_scale[le], gs13[le], gs2[le], effd, mode)
            out.index_add_(0, tok, z * tw[tok, slot].to(m._ORACLE_DTYPE).unsqueeze(1))
        return out.to(torch.float32).to(torch.bfloat16)

    def run(self, *args):
        """(O_re, Os, Os_ftz, subnormal shares per GEMM of THIS input)."""
        self.stats = {}
        o_re = self.reference(*args, "exact")
        shares = {k: v[0] / max(1, v[1]) for k, v in self.stats.items()}
        return o_re, self.reference(*args, "stock"), self.reference(*args, "stock_ftz"), shares


def box_cases() -> dict:
    p = BOX / "02_numerics/run/stage_numerics.json"
    if not p.exists():
        return {}
    d = json.loads(p.read_text())
    return {(c["kind"], c["lo"], c["case"]): c for c in d["cases"] if c["variant"] == "m0b" and c["config"] == "default"}


def main() -> int:
    torch.backends.cuda.matmul.allow_tf32 = False
    mod = B.load_variant("m0b", stub=False)
    assert mod._ORACLE_DTYPE == torch.float64 and mod._STOCK_DOUBLE_ROUNDING
    models = Models(mod)
    boxc = box_cases()
    norm = B.make_norm(B.base_weights()["post_norm_w"])
    eff_bf16 = norm._get_effective_weight().detach().to(torch.bfloat16)
    eff = 1.0 + mod._kernel_norm_weight(norm).float()
    out = {"device": torch.cuda.get_device_name(), "lo": LO, "cases": [], "sweep": [], "elements": {}, "rows": {}}
    keep = {}
    for kind in ("board", "early", "late"):
        w = B.layer_weights(kind)
        layer = B.make_layer(w, LO, norm)
        gs13 = mod._stock_gate_global_scale(layer.gate_up_proj_weight_scale_2)
        gs2 = mod._stock_down_global_scale(layer.down_proj_weight_scale_2)
        stock_a, stock_b = B.marlin_stock(w, eff_bf16, LO), B.marlin_stock(w, eff_bf16, LO)
        cases = B.route_cases(mod, LO, B.KIND_T, full=True)
        sweep = [(f"sweep x2^{e}_T32", *B.scaled_input(LO, e), "sweep") for e in SWEEP]
        for name, x, ids, tw, cls in cases + sweep:
            m1, m2, mb = stock_a(x, ids, tw), stock_a(x, ids, tw), stock_b(x, ids, tw)
            o = mod._reference(layer, x, ids, tw, gs13, gs2, eff, LO)
            o_re, os_, osf, shares = models.run(layer, x, ids, tw, gs13, gs2, eff, LO)
            if bit(o_re, o) != 1.0:
                raise RuntimeError(f"{kind} {name}: re-implemented oracle differs from the module's ({bit(o_re, o):.6f})")
            r = {"kind": kind, "case": name, "class": cls, "T": int(x.shape[0]), "sub_share": shares,
                 "aa": {"rerun": pair(m2, m1), "copies": pair(mb, m1)}, "O_M": pair(o, m1), "Os_M": pair(os_, m1),
                 "Osftz_M": pair(osf, m1), "O_Os": pair(o, os_)}
            bc = boxc.get((kind, LO, name))
            if bc and bc.get("stock") == "marlin":
                r["box"] = {k: bc.get(k) for k in ("vs_oracle", "oracle_bit_equal", "vs_marlin", "marlin_bit_equal",
                                                   "oracle_vs_marlin", "row_vs_marlin", "row_vs_oracle")}
            (out["sweep"] if cls == "sweep" else out["cases"]).append(r)
            print(f"{kind:5} {name:18} sub g1 {100 * shares.get('gemm1', 0):5.2f}% g2 {100 * shares.get('gemm2', 0):5.2f}% | "
                  f"O~M rel {r['O_M']['rel']:.2e} bit {r['O_M']['bit']:.4f} | Os~M rel {r['Os_M']['rel']:.2e} bit "
                  f"{r['Os_M']['bit']:.4f} | Osftz~M bit {r['Osftz_M']['bit']:.4f} | O~Os bit {r['O_Os']['bit']:.4f} | "
                  f"A/A bit {min(r['aa']['rerun']['bit'], r['aa']['copies']['bit']):.4f}"
                  + (f" || box OvsM {bc['oracle_vs_marlin']:.2e} M0b~M bit {bc['marlin_bit_equal']:.4f} M0b~O bit "
                     f"{bc['oracle_bit_equal']:.4f}" if r.get("box") else ""), flush=True)
            if (kind, name) in (("late", "x2^-8_T32"), ("late", "T1"), ("board", "x2^-8_T32"), ("early", "x2^-8_T32")):
                keep[(kind, name)] = (m1.cpu(), o.cpu(), os_.cpu(), x, ids)
        del stock_a, stock_b, layer
        torch.cuda.empty_cache()
    # per element at the failing case and its neighbours: of the elements where the exact model and stock differ, how
    # many does the stock-scale model reproduce?
    for (kind, name), (m1, o, os_, x, ids) in keep.items():
        d_om = o.view(torch.int16) != m1.view(torch.int16)
        d_osm = os_.view(torch.int16) != m1.view(torch.int16)
        d_oos = o.view(torch.int16) != os_.view(torch.int16)
        n = d_om.numel()
        e = {"n": n, "O_ne_M": int(d_om.sum()), "O_ne_M_and_Os_eq_M": int((d_om & ~d_osm).sum()),
             "O_eq_M_and_Os_ne_M": int((~d_om & d_osm).sum()), "O_ne_Os": int(d_oos.sum()),
             "O_ne_Os_and_Os_eq_M": int((d_oos & ~d_osm).sum())}
        e["share_of_O_ne_M_explained_by_Os"] = e["O_ne_M_and_Os_eq_M"] / max(1, e["O_ne_M"])
        e["share_of_O_ne_Os_where_stock_follows_Os"] = e["O_ne_Os_and_Os_eq_M"] / max(1, e["O_ne_Os"])
        out["elements"][f"{kind}@{LO}|{name}"] = e
        print(f"ELEMENTS {kind}@{LO} {name}: {e}", flush=True)
    # per row at the failing case: the box's M0b-vs-stock and M0b-vs-oracle rows next to the local O-vs-stock rows
    rows_pt = BOX / "02_numerics/run/numerics_rows.pt"
    if rows_pt.exists():
        rs = torch.load(rows_pt, map_location="cpu")
        for (kind, name), (m1, o, os_, x, ids) in keep.items():
            tag = f"m0b|default|{kind}@{LO}|{name}"
            if tag not in rs:
                continue
            br = rs[tag]
            out["rows"][tag] = {"box_M0b_vs_stock": br["rows_vs_marlin"].tolist(), "box_M0b_vs_oracle": br["rows_vs_oracle"].tolist(),
                                "local_O_vs_stock": B.row_rel(o, m1).float().tolist(), "local_Os_vs_stock": B.row_rel(os_, m1).float().tolist()}
        # T1 in context: the per-row M0b-vs-oracle distribution of every default-config case per weights kind (box)
        dist = {}
        for tag, st in rs.items():
            v, cfg, kl, case = tag.split("|")
            if v == "m0b" and cfg == "default":
                dist.setdefault(kl, []).extend(float(t) for t in st["rows_vs_oracle"].tolist() if math.isfinite(float(t)))
        out["row_dist_m0b_vs_oracle"] = {}
        for kl, vals in sorted(dist.items()):
            s = sorted(vals)
            q = lambda p: s[min(len(s) - 1, int(round(p * (len(s) - 1))))]  # noqa: E731
            out["row_dist_m0b_vs_oracle"][kl] = {"n": len(s), "p50": q(0.5), "p90": q(0.9), "p99": q(0.99), "max": s[-1]}
        for kl in ("board@96", "early@96", "late@96"):
            t1 = boxc.get((kl.split("@")[0], LO, "T1"))
            dd = out["row_dist_m0b_vs_oracle"].get(kl)
            if t1 and dd:
                s = sorted(dist[kl])
                rank = sum(1 for v in s if v <= t1["vs_oracle"]) / len(s)
                dd["T1_value"], dd["T1_percentile"] = t1["vs_oracle"], rank
                print(f"ROWS {kl}: M0b-vs-oracle per-row p50 {dd['p50']:.2e} p90 {dd['p90']:.2e} p99 {dd['p99']:.2e} max "
                      f"{dd['max']:.2e} (n={dd['n']}); T1 = {t1['vs_oracle']:.2e} at percentile {100 * rank:.1f}", flush=True)
    dst = Path("/out" if Path("/out").is_dir() else HERE / "out") / "stock_subnormal_probe.json"
    dst.write_text(json.dumps(out, indent=1))
    print("STOCK_SUBNORMAL_PROBE done", dst, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
