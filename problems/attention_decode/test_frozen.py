"""Local checks for a frozen candidate (no H200 needed).

1. routing: every scored shape resolves to its _TABLE entry (with FA3 mocked present); tests and nearby
   shapes print the path they take, with FA3 present and absent.
2. --mock-fa3: run shapes through reference.check_implementation with FA3 replaced by a torch mock that
   asserts FA3's argument types/shapes, so the H200-only routing (hybrid for untuned verify) and its glue
   (page sizes, kv scales, dp heads) are exercised locally. Eager only (the mock syncs).

usage: python test_frozen.py <cand.py> [--mock-fa3] [--set tests|scored|nearby|all]
"""
from __future__ import annotations

import argparse
import sys

import torch

import harness_ad as H
import reference


def mock_fa3(*, q, k_cache, v_cache, page_table, cache_seqlens, cu_seqlens_q, max_seqlen_q, softmax_scale,
             causal, window_size, scheduler_metadata=None, num_splits=0, pack_gqa=None, k_descale=None,
             v_descale=None):
    fp8 = torch.float8_e4m3fn
    assert q.dtype == fp8 and q.dim() == 3 and q.shape[2] == 64 and q.is_contiguous(), (q.dtype, q.shape)
    assert k_cache.dtype == fp8 and v_cache.dtype == fp8 and k_cache.dim() == 4
    assert page_table.dtype == torch.int32 and cache_seqlens.dtype == torch.int32
    assert cu_seqlens_q.dtype == torch.int32 and cu_seqlens_q.numel() == page_table.shape[0] + 1
    assert causal is True and isinstance(max_seqlen_q, int) and isinstance(num_splits, int)
    assert pack_gqa in (None, True, False)
    assert scheduler_metadata is None or num_splits == 0
    batch, hkv = page_table.shape[0], k_cache.shape[2]
    for d in (k_descale, v_descale):
        assert d is None or (d.dtype == torch.float32 and tuple(d.shape) == (batch, hkv)), d
    page = k_cache.shape[1]
    hq = q.shape[1]
    kf = k_cache.view(-1, hkv, 64)
    vf = v_cache.view(-1, hkv, 64)
    ks = 1.0 if k_descale is None else k_descale[:, :1].float()
    vs = 1.0 if v_descale is None else v_descale[:, :1].float()
    out = torch.empty(q.shape, dtype=torch.bfloat16, device=q.device)
    left = window_size[0]
    for b in range(batch):
        total = int(cache_seqlens[b])
        q0, q1 = int(cu_seqlens_q[b]), int(cu_seqlens_q[b + 1])
        lq = q1 - q0
        t = torch.arange(total, device=q.device)
        rows = page_table[b].long()[t // page] * page + t % page
        keys = kf[rows].float() * (ks if isinstance(ks, float) else ks[b])
        vals = vf[rows].float() * (vs if isinstance(vs, float) else vs[b])
        for j in range(lq):
            p = total - lq + j
            lo = max(0, p - left) if left >= 0 else 0
            qq = q[q0 + j].float().view(hkv, hq // hkv, 64)
            att = torch.einsum("kgd,tkd->kgt", qq, keys[lo:p + 1]) * softmax_scale
            out[q0 + j] = torch.einsum("kgt,tkd->kgd", att.softmax(-1), vals[lo:p + 1]).reshape(hq, 64)
    return out, None


def cfg_of(shape):
    kw = H.parse(shape)
    d = reference.generate_input(seed=1, **kw)
    return d["config"], d["page_table"].shape


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cand")
    ap.add_argument("--mock-fa3", action="store_true")
    ap.add_argument("--set", default="all")
    args = ap.parse_args()
    mod = H.load_module(args.cand)
    ok_all = True

    real_has, real_fa3 = mod._HAS_FA3, mod._fa3
    mod._HAS_FA3, mod._fa3 = True, mock_fa3
    for s in H.SCORED:
        cfg, pts = cfg_of(s)
        want = mod._TABLE[mod._shape_key(cfg)]
        got = mod._choice(cfg, pts)
        ok = got == want
        ok_all &= ok
        print(f"{'OK  ' if ok else 'BAD '} route[fa3] {mod._fmt(got):32s} {s}")
    for s in H.TESTS + H.NEARBY:
        cfg, pts = cfg_of(s)
        mod._HAS_FA3 = True
        a = mod._fmt(mod._choice(cfg, pts))
        mod._HAS_FA3 = False
        b = mod._fmt(mod._choice(cfg, pts))
        mod._HAS_FA3 = True
        print(f"     route fa3={a:28s} nofa3={b:28s} {s}")
    if not args.mock_fa3:
        mod._HAS_FA3, mod._fa3 = real_has, real_fa3
        print("ROUTING OK" if ok_all else "ROUTING BAD")
        sys.exit(0 if ok_all else 1)

    sets = {"tests": H.TESTS, "scored": H.SCORED, "nearby": H.NEARBY, "all": H.TESTS + H.SCORED + H.NEARBY}
    for i, shape in enumerate(sets.get(args.set, [args.set])):
        ok_all &= H.run_case(mod, shape, 3000 + 13 * i, False)
    print("ALL OK" if ok_all else "SOME FAILED")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
