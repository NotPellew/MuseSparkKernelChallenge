# KernelLab answer 28d: independent review of decode np2w (ASK_GROKBOT_np2w_review.md)

Written 2026-10-28 ~20:00 CET by KernelLab (Grok Bot). No GPU and no quota used. No okc, no gpurun, no git, and no candidate file was edited.
Labels: **MEASURED** means I ran or read it myself this session. **CLAIMED** means it comes from someone else's doc or log, or from public reverse-engineering, and I did not re-measure it.

## Verdict: **CLEAN**, with 2 minor non-blocking FINDINGS (F1, F2 below)

np2w is np2b plus exactly the intended WAR fix. In all 16 `skinny_tma_kernel` instantiations, the SASS orders the slot hand-back after every LDS.128 of the stage has written back, through a true data dependency. No MEMBAR was added and no legality issue is introduced.
The remaining caveat (F1) is the one already known in 28b: this is a hardware-dependency argument, not a PTX-memory-model guarantee.

## 1. Diff scope: PASS (MEASURED)
- `md5(cand_vj_np2w.py) = f94e8b59fd6080533f379383e6506085`, `md5(cand_vj_np2b.py) = 37a338910e963c3c0c5640f288f0051c`. Both match the ASK.
- `diff np2b np2w` has 4 hunks:
  1. a header comment (L5-6);
  2. `const uint32_t zmask = (uint32_t)M >> 31;` before the consumer stage loop (L9643);
  3. the arrive site (L9666-9673): `__syncwarp(); if (lane == 0) mbar_arrive(empty0 + 8*slot);` becomes the `dep` / `__reduce_or_sync` / `& zmask` / `mbar_arrive(empty0 + 8*slot + dep)` block;
  4. the extension name `np2b_… → np2w_dl_okc_bf16proj_v86y4` (L11700).
- Nothing else changed.
- `make_np2w.py` md5-checks np2b and then applies 4 exact `sub()`s. I ran it with its output pointed at a mktemp dir, and the output md5 was **f94e8b59…, byte-exact**. I deleted the temp dir afterwards.
- Preflight on my /tmp copies (MEASURED, nvcc 13.0 = `~/.local/cuda13.0/nvcc13`, `PREFLIGHT_DUMP_SASS`):
  - "78 kernels identical to base, 16 shown". The 16 are exactly the `skinny_tma_kernel` instantiations.
  - The attention TU and all 4 moe TUs build to device code identical to np2b.
  - My run printed `VERDICT FAIL` **only** because of `entry: no TASK.md above the candidate`. That is an artefact of running on a /tmp copy; the base np2b copy fails the same way. The orchestrator's in-tree `cand_vj_np2w.preflight.json` says PASS.

## 2. Every load is covered: PASS. "One register per load suffices" is CLAIMED, not documented.
- Source (MEASURED): `for q < NL: dep |= wr[q].x`, where `NL = CHUNK/512`. That ORs one destination register from each of the NL `ld.shared.v4.u32` loads (each load is `asm volatile`, so none can be dropped or merged).
- SASS (MEASURED with my own script `dev/research/np2w_sass_depcheck_2026-10-28.py`):
  - For each instantiation, the script takes the straight-line window from the stage's `SYNCS.PHASECHK.TRANS64.TRYWAIT` (full barrier) to the `REDUX`.
  - It back-slices the REDUX source operand through LOP3/MOV.
  - It checks that at least one destination register of **every** LDS in the window is in that slice.
  - Result: **16/16 OK**. Covered/LDS per stage = 3/3 (11 kernels), 6/6 (1), 8/8 (4, the fp32-out HL router kernels).
  - Example, `skinny_tma_kernel<1,4,1,4,8,…>`:
    ```
    2e10 LDS.128 R4,[R16]   2e30 LDS.128 R8,[R16+0x200]   2e50 LDS.128 R12,[R16+0x400]
    2e60 LOP3.LUT R17, R12, R8, R4, 0xfe     (R12|R8|R4 = the .x of each load)
    2e70 REDUX.OR UR4, R17
    2e80 IMAD.U32 R19, RZ, RZ, UR4
    2e90 @!P0 LOP3.LUT R19, R19, R38, RZ, 0xc0   (& zmask)
    2ea0 @!P0 IMAD.IADD R19, R21, 0x1, R19       (+ empty barrier address)
    2eb0 @!P0 SYNCS.ARRIVE.TRANS64.A1T0 RZ, [R19+URZ+0x40], RZ
    ```
- Why one register is enough (CLAIMED, not in NVIDIA docs):
  - On Volta through Hopper, a variable-latency instruction (LDS/LDG/…) is assigned **one** write-scoreboard (SB0-5) in its control bits. That scoreboard is released when the instruction's write-back completes.
  - Any consumer of any of its destination registers waits on that one scoreboard. So a fixed-latency LOP3 that reads `R4` cannot issue until the whole LDS.128 has returned. A 128-bit LDS is one instruction with one scoreboard; it is never split into four separately-tracked writes.
  - Sources: Jia, Maggioni, Staiger, Scarpazza, "Dissecting the NVIDIA Volta GPU Architecture via Microbenchmarking" (arXiv 1804.06826, §2 "control information": read/write barrier per instruction), and the maxas / turingas control-code write-ups.
  - NVIDIA's own ISA docs (CUDA Binary Utilities, sm_90 instruction list) do **not** document scoreboard semantics. So this is "verified by reverse-engineering plus measurement", not "quoted from the ISA".
- Empirical support: FENCE_STRESS round 2 (job 0437, CLAIMED; I read the data file but did not re-run) reports "consume" (dependency, no fence) clean in 12/12 variants. The no-fence twin was dirty on about 2.5 % of reads.
- Also, the compiler cannot weaken this. The loads are `asm volatile` with register outputs, and ptxas must honour the RAW dependency on `R4/R8/R12` regardless of how it schedules.

## 3. zmask is not foldable but is zero at run time: PASS (MEASURED). See F2.
- `zmask = (uint32_t)M >> 31`, where `M` is the `int M` kernel argument.
- SASS (MEASURED): `@!P0 LDC R23, c[0x0][0x248]` followed by `@!P0 SHF.R.U32.HI R23, RZ, 0x1f, R23` (in `<1,16,1,4,4,…>`). In other instantiations it is hoisted into a register (R38 above). It comes from the constant bank, so **ptxas did not fold it**. The `LOP3 & zmask` plus `IADD` are present in all 16.
- Zero at run time: the launcher passes `M` (int64 → int), which is the token count. The kernel itself requires `M ≥ 0`: it sizes `x_bytes = M*XS*2…`, computes `zero_row = xs_base + M*XS*2`, and uses `t < M` guards. Decode T is 1..256. So `M >> 31 == 0` for every input the launcher can legitimately pass, including M = 0 (CLAIMED: the problem's valid shape range; MEASURED: the kernel code).
- Effect on the mbarrier address: `empty0 + 8*slot + 0`, which is unchanged and 8-byte aligned.

## 4. SASS ordering: PASS (MEASURED)
For all 16 instantiations, the script checks that:
- (a) there is exactly one `REDUX.OR` per kernel, and it precedes the stage's `SYNCS.ARRIVE.TRANS64.A1T0`;
- (b) the arrive's address register is forward-tainted by the REDUX destination (UR4 → IMAD.U32 → LOP3 & zmask → IADD → `[Rx+URZ+off]`): **True 16/16**;
- (c) there is no LDS between the REDUX and the arrive, and no LDS after the arrive in the same basic block: **0 / 16 kernels**.

Preflight `war` (inflight_at_arrive) = 0 and `lda` (LDS after arrive) = 0 for every skinny kernel. np2b showed war = 3/6/8 on the same kernels (MEASURED in my run and in the orchestrator json).
Registers: 63-95 per kernel, spill 0/0. The `cta` (blocks per SM) column is the same as np2b. Instruction count grew by +2 to +16 per kernel (MEASURED in the preflight notes). The hot loop gains 1 LOP3, 1 REDUX, 1 IMAD, 1 LOP3 and 1 IADD per stage.

## 5. Warp convergence: PASS (MEASURED, by reading the code)
- Block = `(NW+1)*32` threads (launcher L9944), so every warp is full: no partial warps.
- The producer warp (`warp == NW`) returns before the consumer loop and never reaches the redux.
- All NW consumer warps run the same `nst = NS/KS` trip count. That depends only on template args, `Kc` and `WS`, not on lane or warp.
- No `return` or `break` sits between the loop head and the redux.
- The `xbar` wait is executed under `dg < 2`, which is uniform across the warp.
- `mbar_wait` is a per-thread `TRYWAIT` spin (SASS: `SYNCS.PHASECHK.TRANS64.TRYWAIT P0 / @!P0 BRA`). Lanes may leave it at different times, but they all reach the redux, and `redux.sync` with the full mask waits for all 32. ptxas also emits `WARPSYNC.ALL` right after the first LDS.
- The only `continue` (`dg == 3`) comes **after** the arrive, and `dg` is a uniform kernel argument.
- Does it replace `__syncwarp()`? Yes, and it is stronger.
  - `__syncwarp` only gave convergence plus intra-warp memory ordering. It did **not** make lane 0 wait for its own or other lanes' in-flight LDS. That gap was the bug.
  - `redux.sync` gives the same convergence. Lane 0's arrive address also carries a data dependency on every lane's loaded values.
  - Intra-warp memory ordering of smem writes is not needed at this site: nobody writes smem between the loads and the arrive.

## 6. Legality: PASS (MEASURED by code reading)
- No cross-call state: `zmask` and `dep` are registers that live for one stage.
- No precision change: `wr[]` is consumed exactly as before. `dep` is used only as an address offset that is always 0.
- No work moves out of the timed call: same kernels, same launches, same grid.
- Nothing touches the harness, caching, or timing paths.
- The extension name change only forces a rebuild.

## Findings (non-blocking)
- **F1: PTX-letter caveat (known, CLAIMED, from 28b §1).**
  - The PTX memory model gives no proxy-causality for "generic read → mbarrier.arrive (release.cta) → async-proxy TMA write". The spec-legal tool is a proxy fence.
  - The read-only form (PTX 9.4) is rejected by the judge's nvcc 13.0, and it compiled to a NOP on 13.4 anyway. The full `fence.proxy.async.shared::cta` costs a MEMBAR.ALL.CTA.
  - np2w instead relies on data dependency: the read is performed once its value is in a register. This is the same reasoning CUTLASS's RS mixed-input mainloop relies on when it releases buffers after consumption without a fence.
  - Risk: a future arch or driver could, in principle, break it. The measured evidence (0437 clean in 12/12; the twin dirty) supports it on H200 today.
- **F2: zmask robustness.**
  - `M >> 31` is safe because `M ≥ 0` is a real invariant of this kernel; negative M would already break `x_bytes` and `zero_row`.
  - WAR_TRIAGE's suggestion of a host-passed literal-0 argument would be strictly more robust against a future ptxas value-range analysis. If a kernel arg were proven non-negative (it is not today, as the `LDC`+`SHF` in the SASS shows), `M >> 31` could fold to 0, and the dependency would then vanish silently.
  - Mitigation without changing np2w: keep the preflight `war = 0` gate on every rebuild with a new nvcc. It catches exactly this failure mode.
- Not reviewed: the GPU gate (job 0444) and the A/B (job 0445). Their result files are not in `lab/results` on this PC yet.

## Reproduce (CPU only)
```
PREFLIGHT_DUMP_SASS=/tmp/x .venv/bin/python dev/tools/preflight.py <copy of np2w> --base <copy of np2b> --jobs 1
python3 dev/research/np2w_sass_depcheck_2026-10-28.py /tmp/x/<np2w bfp>.sass   # -> "ALL OK", 16 lines
```
