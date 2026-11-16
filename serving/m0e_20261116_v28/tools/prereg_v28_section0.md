# PRE-REGISTRATION: M0e v28 box job, v27 plus the stock-path JIT warm-up and the E-D fix, on the v2e patch {{NEW8}} on SGLang 297e54fd (made by tools/repin_v28.py from this template; NOT RUN)

## 0. v28: what changes against v27 (this section governs; v27's pre-registration below governs everything else)

**Why v28.** v27 (PREREG e0b2cd08, PINS 7647a186, MD5SUMS 65db7d58) ran on the H200 on 2026-11-14, 23:00:36-23:20:50 UTC
(the third start; 20.2 GPU-min; `h200/results/m0e_20261114T203045Z/raw_results`, operator report
`h200/results/m0e_ops_20261114T203045Z/ATTEMPT3_REPORT.md`): STAGE 2 PASS, Part B PASS, the memory part PASS, and the
extension INCOMPLETE. Its stock stage hit its 240-s cap (exit 124), so every later extension process failed on the stock
stage's missing outputs; SPEED INCOMPLETE; job exit 3. v28 repairs exactly that; v27 stays sealed and unused.

**The cause (MEASURED).**
- The stock record holds only the inputs written in its first 2.35 s: not one of the eight items finished. The stage
  wrote T = 753's U routes (the timing blocks found them) and stalled in the first stock forward.
- NVML (`raw_results/nvml_memory.csv`): from about 23:13:30 to the kill at 23:17:16 the GPU held a flat 3,007 MiB at 0 %
  utilisation, for about 226 s: CPU work, not GPU work.
- The stock path builds `sglang.kernels.jit`'s Marlin MoE GEMM (`moe_wna16_marlin`, nvcc, `load_jit`) on its first call.
  On this PC (pinned to CPUs 6,7,14,15) v28's jit stage recorded exactly one build, `moe_wna16_marlin(bf16, is_ep=true,
  no bias, ...)`, 87.4 s for sm_120, and the stock stage then took 25.7 s for both dry-run items (v27's dry run: 125-147 s).
  The stock hook is not the cost: 0.014 s per layer on the H200 (v27's memory part, stock arm).
- The cache works across processes in one container: stage 2b's first stock server spent 255.9 s in its first CUDA-graph
  shape (the JIT builds), and the next server in the same container 0.9 s.

**How long the build takes on the H200 (MEASURED inputs, derived estimate).** The patch's WGS module is the same kind of
single-unit nvcc build, and both sides have timed it: the H200's warm-up built
`sgl_muse_wgs_moe_738f2613_wgs_prmt_scales1_wgs_sc6_scales1_sm90a` in 55.7 s (60.0 and 62.7 s in earlier runs), and this
PC, pinned, built the same module for sm_90a in 25.8 and 25.2 s. So the H200 VM compiles 2.18-2.46 times slower. This PC
built `moe_wna16_marlin` for sm_90a (`override_jit_cuda_arch(9, 0)`, empty cache) in 108.5 and 104.3 s
(`dev/research/v28_stock_jit_20261116/measure_compile.py`). **Estimate for the H200: 227-267 s**, consistent with the
run's own lower bound (still building after 226 s).

### 0.R The repair (`box/run_m0e.sh` section 4x, `box/v2e_probe.py` stage `jit`)

- **Two report-only stages run before the stock stage**, each a fresh probe process in the stage 3 container under its own
  cap:
  - `jit` (the stock tree, `--kind stock`): the K / B item's real layer (L59.r0, from the extension's fetch), forwarded
    with U routes at the smallest shape and with the real router's routes at the smallest and largest shapes (the stock
    stage's paths);
  - `jit_forced` (the patched tree, `--kind forced`): the same item forced to stock (num's B2 path), forwarded at B2's
    first shape.
- Every `load_jit` call is recorded with its arguments and seconds. No verdict reads these records. If they fail, the
  stock stage builds under its own cap as in v27, so no verdict can pass that would otherwise fail.
- **One JIT cache for every extension stage**: the launcher sets `SGLANG_JIT_CACHE_DIR=/tmp/v2e_jit` for each `docker exec`
  of the extension. `/tmp` persists across them (MEASURED in v27's run: the timing blocks read the stock stage's files
  there). The build key is the sources' content and the environment, not the tree's path. MEASURED locally:
  `jit_forced` loaded the stock tree's build in 0.0 s, and num, whose B2 built again in v27's dry run, took 30.1 s, not
  130 s.
- **Caps:** `EXT_JIT=480` (1.8 x the estimate's upper end, 2.1 x the run's lower bound) and `EXT_JIT_FORCED=480` (a cache
  hit takes about 15 s; the cap covers a full build should the cache ever miss, so that num would not build in its own
  300 s). Every other cap is v27's: the stock stage keeps 240 s for its own work (25.7 s locally after the warm-up).
- **The budget is v27's.** The stop plan, the deadlines, the stage windows, **Cap: 60 GPU-min** and the worst case of
  **59.0 GPU-min** are unchanged: every extension step is still clipped to EXT_END (stage 3's STAGE_END - 180), and a
  step left with less than 60 s is skipped.
  - In v27's run, the extension's window was 1,064 s (Part B and the warm-up took 136 s) and the fetch with the stock
    tree took 19 s.
  - Expected use on the H200 (CLAIMED): about 19 + 300 (jit) + 20 (jit_forced) + 50 (stock) + 150 (num) + 3 x 100 (timing)
    + 50 (nsys), about 890 s, within the window. Should the jit stage run near its cap, the timing blocks or nsys are cut,
    which makes SPEED INCOMPLETE, never a verdict. Stage 3's extension rules need only the stages up to num.
- Expected use of the whole job: about 25 to 30 GPU-min (CLAIMED: v27's 20.2 MEASURED, plus the extension's stages, which
  now run).

### 0.E The E-D fix (Fable's v27 design call, `serving/m0e_20261114_v27/DECISION_fable_v27.md` section 8)

- **One precondition per item, shared by every reader of its records:** S3 (`dispatch_rule`) accepts an item's dispatch
  records only if num's layer record for it says fast. That is the condition under which `reads_num` requires the item's
  digests, so the read set and S3 cannot disagree about an item. The erratum E-D of v27 (`DECISIONS.log.t3`) is
  therefore a rule of the sealed scorer here.
- Sol's five rows (`REVIEW_v27_sol.md` B1) are fixtures SOLD1-SOLD5; SOLD6 is the same for the K / B item, SOLD7 for a
  missing item record. Rows 4 and 5 read SPEED GO on v27's scorer and SPEED INCOMPLETE on v28's (the runner's fail-first
  control `ff_v27_v2e_score_sold_controls`).
- The mutation catalogue gains pair mutants for this coupling: every item's layer flag set false, its layer record
  removed, or its whole num record removed, each together with all its digests (24 in all). None keeps EXTENSION PASS or
  SPEED GO; on v27's scorer 16 of them read SPEED GO.
- No further invariant is added.

**Unchanged from v27:** the patch (v2e **{{NEW}}**; its STAGE 1 PASS is recorded in `serving/m0e_v2e_20261114/STAGES.log`),
M1's bounds (446,595,635 and 335,880,934 B), B2's 2^-10, the items, the stages' rules, the memory part (E1 / E2) and
every operator file.

**The GO: none in this packet.** T3 reports Yannic's conditional GO for one start once v28 is sealed and Sol's light QA is
clean; T3 records it and asks him again if the QA is not clean. Per T3's ruling, a further
BLOCKING finding after Sol's re-check goes to Fable 5.2 (AGENTS.md "Review gates").

**Local tests on this PC follow Yannic's CPU rule** (2026-11-14): pinned to CPUs 6,7,14,15 (`taskset`, `nice -n 19`,
`ionice -c 3`; every container with `--cpuset-cpus=6,7,14,15 --cpu-shares=2`), one heavy job at a time.
