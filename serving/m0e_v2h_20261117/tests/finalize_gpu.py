#!/usr/bin/env python3
"""V2E T3 (DECISION_fable.md 3.8), local GPU: finalize.route_norm_weighted_sum (the regrouped call's per-token sum)
against stock's _post_expert_norm_weighted_sum_kernel (sglang/kernels/ops/moe/muse_spark_post_expert_finalize_triton.py,
the tree's own copy), bit for bit, on the equivalent dense input. Both files are loaded by path (they import only torch
and triton), run on this PC's GPU through dev/gpurun.

  OKC_MEM=8G dev/gpurun .venv-judge/bin/python -I -B serving/m0e_v2e_20261114/tests/finalize_gpu.py --tree <v2e tree> [--out FILE]

Dense equivalents of a call's (y rows, pos, scores):
  B  stock as Marlin calls it (_forward_marlin: APPLY_NORM, weight-first, slot ids): BF16 expert outputs e [T, 8, H]
     and the BF16 norm weight w, where the regrouped rows are y = e x w in FP32 (exact: the kernel's ybuf rows are
     this product). The pass criterion: bit-identical BF16 output;
  A  report only: stock compiled for another of its constexpr variants (APPLY_NORM without a weight) on the dense
     FP32 rows yd[t, k] = y[pos[t, k]], its FP32 output rounded to BF16 by torch. MEASURED on this PC (triton 3.8.0,
     sm_120): A differs from B, stock's own call, in about 1 in 10 rows, not only at FP32 rounding ties, so stock's
     kernel is not bit-stable across its own variants; the differing rows and the largest difference in BF16 steps
     are recorded;
and the rule for rows without a live slot: exactly +0 (bits 0x0000). Several widths (1 to 1,537 tokens), positions
spread over a larger row buffer, garbage in the rows no slot points to, and dead slots with large scores. Prints
FINALIZE_GPU <ok>/<n> OK; exit 0 only if all pass. --mutant reverses the slot order in the kernel source (negative
control: the bit-identity must fail).
"""
import argparse
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond), str(detail)[:400]))
    print(f"{'OK  ' if cond else 'FAIL'} {name}" + (f"  [{detail}]" if detail != "" else ""), flush=True)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def case(fin, stock, t, rows, seed, dev, *, dead_frac=0.4):
    g = torch.Generator(device=dev).manual_seed(seed)
    h = 4096
    e = torch.randn((rows, h), generator=g, device=dev).mul(3.0).to(torch.bfloat16)
    e[::7] *= 2.0 ** -20  # rows with a mean square far below eps
    w = (1.0 + 0.5 * torch.randn((h,), generator=g, device=dev)).to(torch.bfloat16)
    w[17] = 14.875  # one large gain, as the real post-expert norm has
    y = e.float() * w.float()  # exact FP32 products, as the kernel's ybuf rows
    used = torch.randperm(rows, generator=g, device=dev)[: t * 8].view(t, 8)
    live = torch.rand((t, 8), generator=g, device=dev) >= dead_frac
    live[: max(1, t // 9)] = False  # tokens without a live slot
    pos = torch.where(live, used, torch.full_like(used, -1)).to(torch.int32).contiguous()
    scores = torch.rand((t, 8), generator=g, device=dev)
    scores = torch.where(live, scores, torch.full_like(scores, 1.0e4)).contiguous()  # dead slots must not leak
    garbage = torch.ones(rows, dtype=torch.bool, device=dev)
    garbage[pos[pos >= 0].long()] = False
    y[garbage] = float("nan")  # rows no slot points to are never read
    out = torch.full((t, h), float("nan"), dtype=torch.bfloat16, device=dev)
    fin.route_norm_weighted_sum(y, pos, scores, out, eps=1e-8)
    ids = torch.where(live, torch.zeros_like(pos), torch.full_like(pos, -1))
    gather = pos.clamp(min=0).long()
    yd = torch.where(live.unsqueeze(-1), y[gather], torch.zeros_like(y[gather]))
    a32 = stock.fused_post_expert_norm_weighted_sum(yd, scores, norm_weight=None, eps=1e-8, weight_first=True,
                                                    apply_norm=True, slot_expert_ids=ids)
    a = a32.to(torch.bfloat16)
    ed = torch.where(live.unsqueeze(-1), e[gather], torch.zeros_like(e[gather]))
    b = stock.fused_post_expert_norm_weighted_sum(ed, scores, norm_weight=w, eps=1e-8, weight_first=True,
                                                  apply_norm=True, slot_expert_ids=ids)
    bits = out.view(torch.int16)
    empty = ~live.any(1)
    # A's last step is torch's FP32 -> BF16 rounding; the kernels round inside Triton. Where the two differ, the FP32
    # value must be an exact tie (low 16 bits 0x8000) and the kernel's BF16 must be one of its two neighbours.
    diff = bits != a.view(torch.int16)
    low = a32.view(torch.int32) & 0xFFFF
    tie = (low == 0x8000) & torch.isfinite(a32)
    hi = (a32.view(torch.int32) >> 16).to(torch.int16)  # truncation: the lower neighbour in magnitude
    neighbour = (bits == hi) | (bits == (hi.to(torch.int32) + 1).to(torch.int16))
    def ordinal(bf):
        v = bf.contiguous().view(torch.int16).to(torch.int64)
        return torch.where(v < 0, -(v & 0x7FFF), v & 0x7FFF)
    return {
        "A_report_exact": torch.equal(bits, a.view(torch.int16)),
        "A_report_elements_off": int(diff.sum()),
        "A_report_elements_off_at_ties": int((diff & tie & neighbour).sum()),
        "A_report_max_steps": int((ordinal(out) - ordinal(a)).abs().max()),
        "B": torch.equal(bits, b.view(torch.int16)),
        "empty_plus_zero": bool((bits[empty] == 0).all()) and bool(empty.any()),
        "finite": bool(torch.isfinite(out.float()).all()),
        "A_report_rows_off": int((bits != a.view(torch.int16)).any(1).sum()),
        "rows": t,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True)
    ap.add_argument("--out", default=str(HERE / "out/finalize_gpu.json"))
    ap.add_argument("--mutant", action="store_true")
    a = ap.parse_args()
    tree = Path(a.tree)
    dev = torch.device("cuda", 0)
    fin_path = tree / "python/sglang/srt/layers/moe/muse_spark_wgs/finalize.py"
    with tempfile.TemporaryDirectory() as td:
        if a.mutant:  # negative control: slots summed 7..0 instead of 0..7
            text = fin_path.read_text()
            old = "    for k in tl.static_range(TOPK):\n        q = tl.load(pos_ptr + tok * TOPK + k)\n"
            new = "    for kk in tl.static_range(TOPK):\n        k = TOPK - 1 - kk\n        q = tl.load(pos_ptr + tok * TOPK + k)\n"
            assert text.count(old) == 1
            fin_path = Path(td) / "finalize_mutant.py"
            fin_path.write_text(text.replace(old, new, 1))
        fin = load("v2e_finalize", fin_path)
        stock = load("v2e_stock_finalize", tree / "python/sglang/kernels/ops/moe/muse_spark_post_expert_finalize_triton.py")
        rec = {"device": torch.cuda.get_device_name(dev), "capability": torch.cuda.get_device_capability(dev),
               "torch": torch.__version__, "triton": __import__("triton").__version__, "mutant": a.mutant, "cases": {}}
        for t, rows, seed in ((1, 64, 1), (31, 512, 2), (32, 300, 3), (384, 3200, 4), (777, 6400, 5), (1537, 14592, 6)):
            r = case(fin, stock, t, rows, seed, dev)
            rec["cases"][f"T{t}"] = r
            check(f"T3 finalize == stock's kernel as stock Marlin calls it, bit for bit (B), T = {t} tokens over {rows} "
                  f"rows; tokens without a live slot +0; output finite (A: report only)",
                  r["B"] and r["empty_plus_zero"] and r["finite"], r)
        r = case(fin, stock, 500, 4000, 9, dev, dead_frac=0.0)
        check("T3 all slots live, T = 500: B bit for bit (A: report only)", r["B"] and r["finite"], r)
    n_ok = sum(1 for _, ok, _ in RESULTS if ok)
    print(f"FINALIZE_GPU {n_ok}/{len(RESULTS)} OK  {rec['device']} sm_{rec['capability'][0]}{rec['capability'][1]} "
          f"torch {rec['torch']} triton {rec['triton']}" + (" (mutant)" if a.mutant else ""))
    rec["results"] = RESULTS
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1) + "\n")
    return 0 if n_ok == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
