#!/usr/bin/env python3
"""V2G T3 (DECISION_fable.md 3.4; DECISION_fable_t3.md 6), in the release image on the local GPU (tools/image_run.sh gpu):
the patched shard GEMM against the replicated rows.

Shard side: the tree's models/muse_spark._row_shard_gemm (bf16_gemm_dispatch with cuBLAS's reductions kept in FP32) on
layernorm_sp.shard_token_rows' split; replicated side: bf16_gemm_dispatch at the process default, as stock calls it.
Pooler ([T, 8192] x [4096, 8192]^T) and unpooler ([T, 4096] x [8192, 4096]^T), every captured bucket T = 4,096 ..
16,384 (step 512), all 8 shards, unit-RMS BF16 inputs, synthetic N(0, 1/K) weights, each shard against the FP64 product.
Bound (unchanged): every element where shard != replicated differs by at most 1 BF16 ulp unless |FP64| < 1e-3 x the
row's RMS; at most 1 % of the elements differ; per shard, ||shard - FP64|| <= 1.25 x ||replicated - FP64||. Expected on
this GPU: 0 differing elements. After every call PyTorch's allow_bf16_reduced_precision_reduction is at its default.
Controls (must fail): (1) the helper without the flag write (the plain dispatch) at T = 4,096, both GEMMs; (2) the helper
without the restore (its source with the finally's assignment removed): the default-flag assertion.
Prints GEMM_SHARD_IMAGE <ok>/<n> OK; exit 0 only if all pass.
"""
import argparse
import inspect
import json
import sys
import textwrap
from pathlib import Path

import torch

RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond), str(detail)[:700]))
    print(f"{'OK  ' if cond else 'FAIL'} {name}" + (f"  [{str(detail)[:400]}]" if detail != "" else ""), flush=True)


def ordinal(t):
    b = t.contiguous().view(torch.int16).to(torch.int32)
    return torch.where(b < 0, -32768 - b, b)


class Group:
    world_size, rank_in_group = 8, 0


def compare(gemm_shard, dispatch, layernorm_sp, x, w, wd, default):
    """All 8 shards of x against the replicated rows; returns the tally and whether the flag stayed at its default."""
    t = x.shape[0]
    full = dispatch(x, w, None)
    flag_ok = policy() == default
    tally = {"differ": 0, "elements": 0, "over_1ulp": 0, "max_ulp": 0, "max_err_ratio": 0.0}
    c = -(-t // 8)
    g = Group()
    for r in range(8):
        g.rank_in_group = r
        sh = gemm_shard(layernorm_sp.shard_token_rows(x, group=g), w)
        flag_ok &= policy() == default
        lo, hi = r * c, min(t, (r + 1) * c)
        sh, fr = sh[: hi - lo], full[lo:hi]
        ref = x[lo:hi].double() @ wd.T
        d = (ordinal(sh) - ordinal(fr)).abs()
        tiny = ref.abs() < 1e-3 * ref.pow(2).mean(1, keepdim=True).sqrt()
        tally["differ"] += int((d > 0).sum())
        tally["elements"] += d.numel()
        tally["over_1ulp"] += int(((d > 1) & ~tiny).sum())
        tally["max_ulp"] = max(tally["max_ulp"], int(d.max()))
        e_sh, e_fr = (sh.double() - ref).norm().item(), (fr.double() - ref).norm().item()
        tally["max_err_ratio"] = max(tally["max_err_ratio"], e_sh / e_fr if e_fr else (0.0 if e_sh == 0 else float("inf")))
    return tally, flag_ok


def policy():  # V2G-R1: both fields of PyTorch's BF16 reduction policy
    mm = torch.backends.cuda.matmul
    return (mm.allow_bf16_reduced_precision_reduction, mm.allow_bf16_reduced_precision_reduction_split_k)


def within(tally):
    return tally["over_1ulp"] == 0 and tally["differ"] <= 0.01 * tally["elements"] and tally["max_err_ratio"] <= 1.25


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import sglang.srt.models.muse_spark as ms
    from sglang.srt.layers import layernorm_sp
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    dev = torch.device("cuda", 0)
    default = policy()
    gen = torch.Generator(device=dev).manual_seed(2026)
    rec = {"device": torch.cuda.get_device_name(dev), "default_flag": default, "cases": []}
    plain = lambda x, w: bf16_gemm_dispatch(x, w, None)  # noqa: E731 - the helper without the flag write
    src = textwrap.dedent(inspect.getsource(ms._row_shard_gemm))
    cut = "        matmul.allow_bf16_reduced_precision_reduction = allowed\n"
    no_restore = None
    if src.count(cut) == 1:  # a tree without the restore line has no mutant to build; control (2) then fails
        ns = {"torch": torch, "bf16_gemm_dispatch": bf16_gemm_dispatch}
        exec(src.replace(cut, "        pass\n"), ns)  # the helper without the restore
        no_restore = ns["_row_shard_gemm"]
    for name, k, n in (("pooler", 8192, 4096), ("unpooler", 4096, 8192)):
        w = (torch.randn((n, k), generator=gen, device=dev) / k ** 0.5).to(torch.bfloat16)
        wd = w.double()
        x_all = torch.randn((16384, k), generator=gen, device=dev).to(torch.bfloat16)
        bad, flags_ok, worst = [], True, {"differ": 0, "max_err_ratio": 0.0}
        for t in range(4096, 16385, 512):
            tally, flag_ok = compare(ms._row_shard_gemm, bf16_gemm_dispatch, layernorm_sp, x_all[:t], w, wd, default)
            rec["cases"].append({"gemm": name, "T": t, **tally})
            flags_ok &= flag_ok
            worst["differ"] += tally["differ"]
            worst["max_err_ratio"] = max(worst["max_err_ratio"], tally["max_err_ratio"])
            if not within(tally):
                bad.append((t, tally))
        check(f"T3 {name}: _row_shard_gemm on all 8 shards against the replicated rows at all 25 buckets (4,096-16,384) "
              f"within the unchanged bound; {worst['differ']} elements differ in all (expected 0), max shard / "
              f"replicated error ratio {worst['max_err_ratio']:.3f}; the flag at its default after every call",
              not bad and flags_ok, {"failing": bad[:2], "flags_ok": flags_ok, **worst})
        tally, _ = compare(plain, bf16_gemm_dispatch, layernorm_sp, x_all[:4096], w, wd, default)
        check(f"T3 control (1) {name}: the helper without the flag write (the plain dispatch) at T = 4,096 is outside "
              f"the bound ({tally['differ']} elements differ, ratio {tally['max_err_ratio']:.3f})", not within(tally), tally)
        if name == "pooler":
            flag_ok = True
            if no_restore is not None:
                _, flag_ok = compare(no_restore, bf16_gemm_dispatch, layernorm_sp, x_all[:4096], w, wd, default)
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = default
            check("T3 control (2): the helper without the restore fails the default-flag assertion", not flag_ok,
                  {"flag_ok": flag_ok, "mutant_built": no_restore is not None})
        del x_all
        torch.cuda.empty_cache()
    n_ok = sum(1 for _, ok, _ in RESULTS if ok)
    print(f"GEMM_SHARD_IMAGE {n_ok}/{len(RESULTS)} OK  {rec['device']}")
    rec["results"] = RESULTS
    Path(a.out).write_text(json.dumps(rec, indent=1) + "\n")
    return 0 if n_ok == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
