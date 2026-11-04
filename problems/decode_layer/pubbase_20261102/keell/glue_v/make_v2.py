"""keell/cand_keell_p3_sow6_v2.py = keell/cand_keell_p3_sow6.py (68f7db0f) + one exact-once patch V2. Deterministic.

  V2  T <= 8: boundary 2 runs on the file's own 8-CTA cluster kernel b2c (glue_cluster_boundary<4,32,POST=true,...>,
      already built at every prepare by _graft_glue_module() and already used at T = 16) instead of the Triton
      _boundary2 (one CTA per row). Dispatch only: the `T <= 8 or` short-circuit in front of _graft_boundary(post=True)
      goes; _graft_boundary itself is unchanged and takes b2c only for an S = 1, BF16, full-width (8192 columns,
      nu == 8192) branch, i.e. exactly the [1, T, 8192] all-gather buffer the T <= 8 unpooler writes (N2b: b2c reads
      all 8192 columns after its griddepcontrol.wait; no tail statistic, no zero-tail shortcut). Anything else
      (FP32 / split branch, Marlin-only, a 1024-wide fallback) still falls back to the Triton _boundary2.
      Same BF16 boundaries as _boundary2: bf16(branch), bf16(bf16(f) * bf16(1 + w_post)) before the sum of squares,
      bf16(post-norm) before beta2, FP32 residual s2, next norm on FP32 s2 times bf16(1 + w_next), BF16 output.

Usage: python3 -I make_v2.py [--check]
"""
import argparse
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import gen_common  # noqa: E402

PATCHES = [
    ("""    if T <= 8 or not _graft_boundary(P, S, T, s1, state, True, s2, out, nu=nu):
""",
     """    # NotPellew V2 (glue_v/make_v2.py): T <= 8 also takes the full-width 8-CTA cluster boundary 2 (b2c), as T = 16
    if not _graft_boundary(P, S, T, s1, state, True, s2, out, nu=nu):
""", 1),
]
HEADER = [
    "NotPellew p3_sow6_v2 (generator keell/glue_v/make_v2.py, 2026-11-02): parent keell/cand_keell_p3_sow6.py (md5",
    "68f7db0f) + exact-once patch V2: at T <= 8 boundary 2 runs on the file's full-width 8-CTA cluster kernel b2c (as",
    "at T = 16) instead of the Triton _boundary2; dispatch only, all 8192 gathered columns are read after the wait.",
]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    gen_common.build(PATCHES, HEADER, "cand_keell_p3_sow6_v2.py", check_only=a.check)
