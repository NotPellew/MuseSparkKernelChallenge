"""Round-2 local checks: force a choice for every shape (FA3 replaced by an argument-checking torch mock), and
check each shape with reference.check_implementation (eager; the mock syncs).

usage: python test_r2.py <cand.py> --force "h128:0" [--set tests|scored|nearby|all|"<shape>"] [--routing]
  --force kind:arg  h128:<ns> | hyb:<ns> | none (the candidate's own routing, FA3 mocked present)
"""
from __future__ import annotations

import argparse
import sys

import torch

import harness_ad as H
import reference

CALLS = []


def mock_fa3(*, q, k_cache, v_cache, page_table, cache_seqlens, cu_seqlens_q, max_seqlen_q, softmax_scale,
             causal, window_size, scheduler_metadata=None, num_splits=0, pack_gqa=None, k_descale=None,
             v_descale=None):
    fp8 = torch.float8_e4m3fn
    d = q.shape[2]
    assert q.dtype == fp8 and q.dim() == 3 and d in (64, 128) and q.is_contiguous(), (q.dtype, q.shape)
    assert k_cache.dtype == fp8 and v_cache.dtype == fp8 and k_cache.dim() == 4 and k_cache.shape[3] == d
    assert v_cache.shape == k_cache.shape
    assert page_table.dtype == torch.int32 and cache_seqlens.dtype == torch.int32
    assert cu_seqlens_q.dtype == torch.int32 and cu_seqlens_q.numel() == page_table.shape[0] + 1
    assert causal is True and isinstance(max_seqlen_q, int) and isinstance(num_splits, int)
    assert pack_gqa in (None, True, False)
    assert scheduler_metadata is None or num_splits == 0
    if d == 128:
        assert scheduler_metadata is None and k_cache.shape[2] == 1
    batch, hkv = page_table.shape[0], k_cache.shape[2]
    for x in (k_descale, v_descale):
        assert x is None or (x.dtype == torch.float32 and tuple(x.shape) == (batch, hkv)), x
    CALLS.append((d, hkv, num_splits))
    page = k_cache.shape[1]
    hq = q.shape[1]
    kf = k_cache.view(-1, hkv, d)
    vf = v_cache.view(-1, hkv, d)
    out = torch.empty(q.shape, dtype=torch.bfloat16, device=q.device)
    left = window_size[0]
    for b in range(batch):
        total = int(cache_seqlens[b])
        q0, q1 = int(cu_seqlens_q[b]), int(cu_seqlens_q[b + 1])
        lq = q1 - q0
        t = torch.arange(total, device=q.device)
        rows = page_table[b].long()[t // page] * page + t % page
        keys = kf[rows].float() * (1.0 if k_descale is None else float(k_descale[b, 0]))
        vals = vf[rows].float() * (1.0 if v_descale is None else float(v_descale[b, 0]))
        for j in range(lq):
            p = total - lq + j
            lo = max(0, p - left) if left >= 0 else 0
            qq = q[q0 + j].float().view(hkv, hq // hkv, d)
            att = torch.einsum("kgd,tkd->kgt", qq, keys[lo:p + 1]) * softmax_scale
            out[q0 + j] = torch.einsum("kgt,tkd->kgd", att.softmax(-1), vals[lo:p + 1]).reshape(hq, d)
    return out, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cand")
    ap.add_argument("--force", default="none")
    ap.add_argument("--set", default="all")
    ap.add_argument("--only-l", type=int, default=0, help="only shapes with this q_len (0 = all)")
    args = ap.parse_args()
    mod = H.load_module(args.cand)
    mod._HAS_FA3, mod._fa3 = True, mock_fa3
    if args.force != "none":
        kind, arg = args.force.split(":")
        if kind == "c1":
            mod.FORCE = (kind, tuple(int(x) for x in arg.split(",")))
        else:
            mod.FORCE = (kind, (int(arg), None))
    sets = {"tests": H.TESTS, "scored": H.SCORED, "nearby": H.NEARBY, "all": H.TESTS + H.SCORED + H.NEARBY}
    ok_all = True
    for i, shape in enumerate(sets.get(args.set, [args.set])):
        kw = H.parse(shape)
        if args.only_l and kw.get("q_len", 1) != args.only_l:
            continue
        CALLS.clear()
        ok_all &= H.run_case(mod, shape, 4000 + 17 * i, False)
        print(f"     fa3 calls (dim, hkv, ns): {CALLS}")
    print("ALL OK" if ok_all else "SOME FAILED")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
