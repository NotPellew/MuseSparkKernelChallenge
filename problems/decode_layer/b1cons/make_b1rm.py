#!/usr/bin/env python3
"""Removed-ideal arm: skip _boundary1 at T<=8 when K5 is sk2f. Does not edit cand_gld_hw2.py.

Outputs are wrong. Timing only. The CUDA text is unchanged, so the extension name stays.
"""
from __future__ import annotations

import hashlib
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
BASE = ROOT / "problems/decode_layer/gemm_largeT/cand_gld_hw2.py"
OUT = pathlib.Path(__file__).resolve().parent / "v_rm.py"
MD5_PREFIX = "408fee1e"

OLD = """        gld = GLD_DISC and T > 32 and S == 1 and P.dtype in (torch.bfloat16, torch.float32)   # NotPellew gld
        _boundary1[(T,)](P, S, T, data[\"stream\"], state[\"gate1\"], state[\"gate1\"], state[\"g_preffn\"], s1, h,
                         num_warps=16, USE_PDL=_pdl(T), launch_pdl=_pdl(T),
                         DISC=gld, PLINE=128 // P.element_size())
"""

NEW = """        # b1cons removed-ideal. stream is fp32 [T, 8192] (reference.generate_input). Skip K4 only when
        # K5 is the fused sk2f launch (bfpf) and T is 1 or 8. T>=16 still runs _boundary1. Outputs are wrong.
        mmp_b1 = state.get(\"mm_pick\", {})
        pp_b1 = mmp_b1.get((T, \"pr\"), mmp_b1.get((_bucket(T), \"pr\"), False))
        b1_skip = (gate is None and S == 1 and P.dtype == torch.bfloat16 and T <= 8
                   and pp_b1 == \"bfpf\" and state.get(\"bfp\") is not None)
        if not b1_skip:
            gld = GLD_DISC and T > 32 and S == 1 and P.dtype in (torch.bfloat16, torch.float32)   # NotPellew gld
            _boundary1[(T,)](P, S, T, data[\"stream\"], state[\"gate1\"], state[\"gate1\"], state[\"g_preffn\"], s1, h,
                             num_warps=16, USE_PDL=_pdl(T), launch_pdl=_pdl(T),
                             DISC=gld, PLINE=128 // P.element_size())
"""

BANNER = (
    "# b1cons removed-ideal arm. Lab only. Skips _boundary1 at T<=8 when the pooler is sk2f (bfpf).\\n"
    "# Outputs are wrong. Timing only. CUDA source is the cand_gld_hw2 text, unedited.\\n"
)


def main() -> None:
    text = BASE.read_text()
    digest = hashlib.md5(text.encode()).hexdigest()
    if not digest.startswith(MD5_PREFIX):
        sys.exit(f"base md5 {digest} does not start with {MD5_PREFIX}")
    n = text.count(OLD)
    if n != 1:
        sys.exit(f"boundary1 site: expected 1 match, found {n}")
    out = BANNER + text.replace(OLD, NEW, 1)
    if out.count("fence.proxy.async.shared::cta") != text.count("fence.proxy.async.shared::cta"):
        sys.exit("fence count changed")
    if text.count("fence.proxy.async.shared::cta") != 17:
        sys.exit(f"base fences {text.count('fence.proxy.async.shared::cta')} != 17")
    OUT.write_text(out)
    print(f"wrote {OUT} base md5 {digest} fences 17")


if __name__ == "__main__":
    main()
