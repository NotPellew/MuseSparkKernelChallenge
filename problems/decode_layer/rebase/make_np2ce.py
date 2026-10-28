"""Generate cand_vj_np2ce.py (np2c-based twin of make_np2de.py, after F2 lost: ROOFLINE §14) = cand_vj_np2c.py (read only, md5-checked) with NP_READ_PROXY_FENCE's CUDA < 13.4 branch a
truly empty macro (no asm), orchestrator 2026-10-28 ~08:20 UTC (dev/kb/infra.md UPDATE: on 13.0 the empty
`asm volatile("" ::: "memory")` cost 5.2 % in prefill, job 0283). The CUDA >= 13.4 branch (PTX 9.4 read-only fence)
is unchanged.

Why it is safe at all 11 sites (R1..R11, table in make_np2c.py): the release right after each fence is already an
unconditional compiler memory barrier, so the empty clobber added no ordering:
  R1-R4 (MoE)   CTA_SYNC(): asm volatile("bar.sync 1, NT" : "memory") or __syncthreads()
  R11 (attn)    asm volatile("bar.sync 2, NP" : "memory")
  R5, R6 (MoE), R7-R10 (sk2): __syncwarp() (bar.warp.sync: not a no-memory intrinsic), then lane 0's
                mbarrier.arrive asm with "memory"
A 13.0 SASS check (lab/arrive_check.py) compares, per kernel, the stage loads before every arrive in np2d and np2de.
Extension names np2c_ -> np2ce_.
usage: python3 problems/decode_layer/rebase/make_np2de.py
"""
import hashlib
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
SRC = HERE / "cand_vj_np2c.py"
OUT = HERE / "cand_vj_np2ce.py"
NP2D_MD5 = "ef265935566ed8d2a51754311754e448"
s = SRC.read_text()
if hashlib.md5(s.encode()).hexdigest() != NP2D_MD5:
    sys.exit("cand_vj_np2c.py is not the np2c this generator was written for")


def sub(old, new, count=1):
    global s
    c = s.count(old)
    if c != count:
        sys.exit(f"{c}x (want {count}): {old[:100]!r}")
    s = s.replace(old, new)


sub("# Changes by team NotPellew (cand_vj_np2c = cand_vj_np2b + read-only WAR proxy fences, rebase/make_np2c.py; np2b =\n",
    "# Changes by team NotPellew (cand_vj_np2ce = np2c with an empty read-only fence on CUDA < 13.4, rebase/make_np2ce.py;\n"
    "# np2c = cand_vj_np2b + read-only WAR proxy fences, rebase/make_np2c.py; np2b =\n")
sub('#define NP_READ_PROXY_FENCE() asm volatile("" ::: "memory")\n',
    '#define NP_READ_PROXY_FENCE() do { } while (0)   // NotPellew np2de: no asm; every site\'s release (bar.sync / __syncwarp +\n'
    '                                                 // mbarrier.arrive asm) is already a "memory" compiler barrier\n', 3)
sub('name=f"np2c_', 'name=f"np2ce_', 3)
OUT.write_text(s)
print(f"wrote {OUT} {len(s.encode())} bytes md5 {hashlib.md5(s.encode()).hexdigest()}")
