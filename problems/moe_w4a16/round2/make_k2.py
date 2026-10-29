#!/usr/bin/env python3
"""MoE round 2 arm K2 (Kimi, dev/research/moe_round2/design_kimi.md section 2, candidate 2): DEFINE-ONLY. The skinny WS
builds (TINY / TINY2 / MID) switch from WSB (per-unit CTA_SYNC, thread 0 refills) to the existing non-WSB path with
OKC_WSRF=1 (each compute warp releases its slot on its own: fence + __syncwarp + arrive; compute warp 0 waits for all
releases and refills; partials go to the helper with NW arrivals). WSBL's compute-side tail is guarded by OKC_WSB, so it
is off too (its WSBL / WSBLK defines stay in the tuples, inert). No device-code edit: the kernel text is c1b's.
Feature-OFF control = c1b itself (same text, the WSB defines): the A/A anchor of the A/B is that control.

  python3 problems/moe_w4a16/round2/make_k2.py      (writes cand_k2.py next to this file)
"""
import hashlib
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
SRC = os.path.join(ROOT, "problems", "moe_w4a16", "unitready", "cand_push_c1b.py")
C1B_MD5 = "832a2eaefea0f102a92c17009a3010a7"


def rep(t, old, new, n=1):
    c = t.count(old)
    assert c == n, (c, n, old[:90])
    return t.replace(old, new)


def main():
    raw = open(SRC, "rb").read()
    assert hashlib.md5(raw).hexdigest() == C1B_MD5, "c1b changed"
    t = raw.decode()
    t = rep(t, 'name=f"okc_moe_w4a16_c1b_{tag}_sm{arch}"', 'name=f"okc_moe_w4a16_k2wsrf_{tag}_sm{arch}"')
    i = t.index("\nTINY_DEFINES = (")
    j = t.index("\nMID_MAX_M = 16")
    blk = t[i:j]
    blk = rep(blk, '"-DOKC_WSB=1"', '"-DOKC_WSB=0", "-DOKC_WSRF=1"')        # TINY (double-quoted tuple)
    blk = rep(blk, "'-DOKC_WSB=1'", "'-DOKC_WSB=0', '-DOKC_WSRF=1'", n=2)  # TINY2, MID
    t = t[:i] + blk + t[j:]
    first, rest = t.split("\n", 1)
    assert first == "# okc: problem=muse_moe_w4a16", first
    t = (first + "\n# MoE round 2 arm K2 (problems/moe_w4a16/round2/make_k2.py, base c1b " + C1B_MD5[:8] + "): skinny builds "
         "OKC_WSB=0 + OKC_WSRF=1 (define-only).\n" + rest)
    out = os.path.join(HERE, "cand_k2.py")
    open(out, "w", encoding="utf-8").write(t)
    print(f"{os.path.relpath(out, ROOT)} md5 {hashlib.md5(t.encode()).hexdigest()} bytes {len(t.encode())}")


if __name__ == "__main__":
    main()
