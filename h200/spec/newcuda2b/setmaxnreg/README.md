# setmaxnreg — the 1.74× Thor claim, on a 384-thread Hopper CTA

**Hypothesis (CLAIMED, doc #1):** CUTLASS PR #3308 reports 1.74× after enabling `setmaxnreg` (529 MB spill → 0).
Shape: 384 threads = 1 producer warpgroup (TMA ring, 4×8 KB stages) + 2 consumer warpgroups with `NACC=200`
register-resident accumulators. `__launch_bounds__(384, 1)` lets ptxas use at most 168 registers (65536/384), so the
plain arm must spill; the other arm adds `setmaxnreg.dec(40)` / `inc(232)` (128·40 + 256·232 = 64512 ≤ 65536 — the
CUTLASS/FA3 configuration). Arms: `none`, `smnr`, `none_aa`.

**What result changes our plan.** If `setmaxnreg_vs_none` ≥ 5 %, every warp-specialised kernel we write gets launch
bounds + setmaxnreg and a SASS grep; the MoE consumer (96 regs / 17 warps) and the attention math warps are the
targets. If it is ~1.00, the claim does not transfer to our shape and we stop spending review time on it. The SASS
numbers in `meta["sass"]` are the mechanism, not decoration: they say whether ptxas even compiled the two arms
differently.

**MEASURED (compile-only, this machine, nvcc 13.4):** for **sm_90a** the setmaxnreg arm is `SETMAXREG=2, 0 bytes
spill, 0 LDL/STL` while `none` is `233 LDL/STL, 540 B spill stores` — so ptxas *does* model the dynamic budget and
the mechanism is real on Hopper. For **sm_120a** both arms are identical (238 LDL/STL each, `SETMAXREG=0`: ptxas drops
it), which is why the local timing is a NOISE 1.0000 and cannot be used as evidence either way.

**MEASURED locally (sm_120, 3 blocks):** 831.5 µs vs 831.5 µs, ratio 1.0000 NOISE — expected, see above.
The H200 run repeats the SASS probe with the box's own nvcc (the judge toolchain), so it also answers "does CUDA 13.0
keep the instruction", which is the elision risk infra.md flags.
