"""LAB ONLY: repro variants of stack8b (f26366b8) for the 29d5090c35d64521 submit failure (O1 off on the judge).
  v1_o1off.py      = stack8b with NP_O1 = False (the judge run's path: _boundary1 at T <= 8, the 8-token fused instance,
                     RR, rw8's routing-warp router epilogue). Python-only change: same builds as stack8b.
  v2_o1off_norw.py = v1 + rw8 only when O1 is on (o1f): with O1 off the consumers finalize the router again and hand the
                     verdict on barrier 2 (= v2bw4's path). bf16_proj renamed rw8x_.
usage: python3 problems/decode_layer/stack/repro/make_repro.py
"""
import hashlib
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
s0 = (HERE.parent / "cand_stack8b.py").read_text()
if hashlib.md5(s0.encode()).hexdigest() != "f26366b89f5a7f2e604d225025dbbff8":
    sys.exit("cand_stack8b.py is not the expected base")


def rep(s, old, new):
    if s.count(old) != 1:
        sys.exit(f"{s.count(old)}x: {old[:100]!r}")
    return s.replace(old, new)


v1 = rep(s0, "NP_O1 = True   # NotPellew o1:", "NP_O1 = False   # LAB repro: O1 forced off (was True) # NotPellew o1:")
v1 = "# LAB ONLY: stack8b with O1 forced off (stack/repro/make_repro.py); never submit\n" + v1
v2 = rep(v1, "      if (M <= 8) {   // NotPellew rw8: the routing warps' router epilogue only up to 8 tokens",
         "      if (o1f) {   // LAB repro v2: rw8 only with O1 on (was: M <= 8)")
v2 = rep(v2, "    if (MT == 1 && M <= 8) {   // NotPellew rw8", "    if (MT == 1 && o1f) {   // LAB repro v2 (was: M <= 8)")
v2 = rep(v2, 'name=f"rw8c_dl_okc_bf16proj_v86y4_{arch}"', 'name=f"rw8x_dl_okc_bf16proj_v86y4_{arch}"')
for n, t in (("v1_o1off.py", v1), ("v2_o1off_norw.py", v2)):
    (HERE / n).write_text(t)
    print(n, hashlib.md5(t.encode()).hexdigest())
