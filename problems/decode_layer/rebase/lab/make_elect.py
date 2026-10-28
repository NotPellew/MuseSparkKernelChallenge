"""LAB (orchestrator 2026-10-28 ~10:20 UTC, NewCUDA H200 result 3: elect.sync vs `if (lane == 0)` for the single-thread
TMA issue = 0.984 on an issue-dominated ring). Per-kernel variants of cand_vj_np2c.py (read only):
  v_elsk2.py  sk2 producer warp: the ring refill loop runs on the elect.sync leader instead of lane 0
  v_elmoe.py  MoE: WGS weight / x producers (`if ((threadIdx.x & 31) != 0) return;` -> leader only) and the WS helper's
              prologue issue loop
Both loops use warp-uniform values only, so any single elected lane is equivalent. Extension names np2el?_.
usage: python3 problems/decode_layer/rebase/lab/make_elect.py"""
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
base = (HERE.parent / "cand_vj_np2c.py").read_text()
ELECT = r'''
__device__ __forceinline__ bool np_elect_one() {   // LAB elect.sync: exactly one leader among the converged warp
  uint32_t p = 0;
  asm volatile("{\n .reg .pred P;\n elect.sync _|P, 0xffffffff;\n selp.u32 %0, 1, 0, P;\n}\n" : "=r"(p));
  return p != 0;
}
'''


def must(s, a, b, n=1):
    c = s.count(a)
    if c != n:
        sys.exit(f"{c}x (want {n}): {a[:90]!r}")
    return s.replace(a, b)


v = base.replace('name=f"np2c_', 'name=f"np2els_')
v = must(v, "// NotPellew np2c: for the read-only sk2 sites (R7..R10)\n", ELECT + "// NotPellew np2c: for the read-only sk2 sites (R7..R10)\n")
v = must(v, "    // producer warp: lane 0 refills the ring\n    if (lane == 0) {\n",
         "    // producer warp: the elected leader refills the ring (LAB elect.sync)\n    if (np_elect_one()) {\n")
(HERE / "v_elsk2.py").write_text(v)

v = base.replace('name=f"np2c_', 'name=f"np2elm_')
anchor = "// NotPellew np1b K6: generic global stores that a TMA (async proxy) read consumes after a release/acquire handoff\n"
v = must(v, anchor, ELECT + anchor)
v = must(v, "  if ((threadIdx.x & 31) != 0) return;\n", "  if (!np_elect_one()) return;   // LAB elect.sync\n", 2)
v = must(v, "  if (lane == 0)\n    for (int q = S.preissued; q < OKC_NS && q < N; ++q) ws_issue(p, S, q, nA, a0, b0, ring);\n",
         "  if (np_elect_one())   // LAB elect.sync\n    for (int q = S.preissued; q < OKC_NS && q < N; ++q) ws_issue(p, S, q, nA, a0, b0, ring);\n")
(HERE / "v_elmoe.py").write_text(v)
print("ok")
