# vjeux `muse_moe_w4a16.py` (v216x) versus our `r20/cand_r20_fc.py`

## 0. Scope and verdict

Compared read-only: `/home/yannic/okc_ext/okc-2026/muse_moe_w4a16.py` and `problems/moe_w4a16/r20/cand_r20_fc.py`, plus our judge profiles `cand_r19_fc.9578a411...txt`, `cand_r20_fc.8bac3aa1...txt`, `cand_r20_fa.e197b550...txt`, and the measured fsk outcome in `DESIGN_r21.md` §11-12. The external file was not executed.

The reported vjeux result is **2.3245x** (job `13b0d9a4a61f4035`, v216x), versus r20_fc's **1.9754x** and the scored r19 row's **1.9300x**: +17.7% over r20_fc and +20.4% over the row. I do not have its per-shape times or a vjeux profile on this machine, so the performance discussion below separates source facts from hypotheses to test tonight.

**Architectural verdict:** vjeux is a strong base because it combines one persistent launch with large TMA stages, cost-balanced work, specialized tiny builds, and a cheaper dequant. It is not safe to rebase verbatim: its TMA slot-release protocol lacks required proxy fences, its in-grid waits have no cooperative-launch guarantee, and prepare has no nearby-shape or replay validation.

## 1. Beam's static model: confirm the important parts, correct the rest

- **Confirmed:** PRMT + IMAD scale decode is real (`OKC_PRMTSC=1` when every scale is a positive normal E4M3 byte). The main module is WGS: four RS-wgmma consumer warpgroups, one TMA weight-producer warp, and one x-producer warp. Weight stages are 36,864 B, split into four 9,216-B warpgroup slices.
- **Not three builds by M.** The normal path has **four** modules/dispatch entries:
  - `TINY_DEFINES`: M <= 4;
  - `TINY2_DEFINES`: 5 <= M <= 8;
  - `MID_DEFINES`: 9 <= M <= 16, tiny-style with experts split into <= 8-token jobs;
  - `MAIN_DEFINES`: M >= 17, the WGS build.
- M >= 64 selects `moe_fused<true>` instead of `<false>` for inlining, but this is the same main module, not another build.
- There is also a scale-unsafe fallback (`MAIN_FALLBACK_DEFINES`, LUT/mma.sync rather than WGS) when PRMT is not exact. Nearby/held-out scale distributions need that path tested too.
- Despite the file docstring's “one persistent kernel plus two tiny ones,” there is no separate `route_kernel` or `final_kernel` launch. Routing, both GEMMs, norm statistics, and final combine all occur inside `moe_fused`. A call is one launch per <= 384-token chunk.

## 2. Per-bucket structural comparison

### Small and middle buckets

| M | vjeux route, launches, load/MMA | vjeux warp roles and register bound | r20_fc route and where its time goes |
|---|---|---|---|
| 1 | TINY, one launch. TMA unit copies (36 KB). mma.sync, 8 compute warps. FAST1=2 preissues the first touched-expert units. | 8 compute warps + 1 WS helper (epilogue/TMA). `__launch_bounds__(288,1)`, cap 227 regs/thread; actual usage needs tracing. WSB + WSBL=2 tail. | Three launches: K1/K2/K3, LDG register rings and mma.sync. K1 KS8, K2 KS4, no DFL. Judge: 32.95 us; K1 16.6, K2 12.6, combine 3.0. Fixed startup/reduction/tail cost dominates. |
| 4 (test) | TINY as above, same single launch. | Same 9-warp layout. | Same three-kernel structure. The test exercises the tiny path but not a scored bucket. |
| 8 | TINY2, one launch. TMA + mma.sync; FAST1=2, CPF=0, WSBL=1. | 8 compute + 1 helper, cap 227. | Three launches with DFL overlap. Judge: 75.30 us; K1 44.0, K2 27.4, combine 8.7. A tail and K2 ramp remain. |
| 16 | MID, one launch. TMA + mma.sync, tiny-style; experts with > 8 tokens become multiple <= 8-token jobs. | 8 compute + 1 helper, cap 227. Weight re-streaming is small on normal routing (~3% of experts) but large on skew. | Three launches, K1/K2 DFL. Judge: 104.78 us; K1 55.8, K2 33.7, combine 13.7. |
| 32 | MAIN WGS, one persistent launch. TMA 36-KB stages + RS-wgmma. Cost-weighted stream-K with fixups. | 16 consumer warps (4 WGs) + weight producer + x producer = 576 threads. `__launch_bounds__(576,1)` caps at 113, **not 96**. Comments mentioning 96 are not an allocation guarantee and there is no `setmaxnreg`. | Three launches, mma.sync + DFL. Judge: 135.54 us; K1 96.6, K2 55.0, combine 14.9. |
| 33 (test) | MAIN WGS as above. | Same 18-warp layout. | Same three-kernel structure; important nearby test for the WGS path. |

### Large buckets

| M | vjeux route | r20_fc route and measured result |
|---|---|---|
| 128 | MAIN WGS, one persistent launch, cost model tuned around 96-256. Hot jobs split at 64 tokens. | One fused wsk K1+K2 launch + board combine. Judge 211.60 us; wsk 200.8, combine 5.0. r20's measured win over r19 was about 6.4%. |
| 256 | MAIN WGS as above, one launch. | One fused wsk + combine. Judge 268.46 us; wsk 224.2, combine 7.8. r20's measured win over r19 was about 10.9%. |
| 257 (test) | MAIN WGS, still one <= 384-token chunk. | Same wsk path. This is a necessary graph/replay and hot-routing test. |
| > 384 | Repeated persistent launches, one per 384-token chunk. | wsk through 362; r19 mkw hybrids at 512/1024 and one-pass W128 above 1024. vjeux's chunking and the different large-bucket routes need a separate A/B. |

### Why vjeux is likely faster, and what may still cost it time

Source-supported advantages:

1. **One launch per chunk** removes K1/K2/K3 launch and ramp boundaries. Tiny builds also preissue weights and move epilogues off the compute warps.
2. **Large TMA stages** are the feed family that beat LDG by 10-15% in Opus's judge probe. The WGS cost-weighted ranges target the tail imbalance that fsk also addressed.
3. **WGMMA on the main path** and DQ7 (7 ALU + 2 IMAD.SHL per eight codes) reduce consumer work. PRMT scale construction avoids the LUT in the common scale distribution.
4. **Balanced stage scheduling** is better than our round-robin tasks at small batch, especially at bs1-32.

Likely residual costs to measure, not assume away:

- WGS performs an upfront xA gather and has cross-CTA stream-K fixups and designated finishers. This is a different cost center from our DFL, but not free.
- `OKC_WGSFINSS=1` makes the final pass compute sum-of-squares from y and then **read y again** for output. It is L2-resident, but it is still two y reads inside the persistent launch; our combine reads y once in a separate PDL kernel.
- MID re-streams experts per 8 tokens on skew. WGS splits hot jobs at 64 tokens. Routing distribution therefore changes both bytes and tail shape.
- A single persistent kernel ends with an in-grid barrier and final work. At bs1, that barrier and the last combine can still dominate; one launch does not imply fixed cost is zero.

The fsk lesson is directly relevant: its main kernel beat our whole path, but split-K y reduction and combine returned 6-20 us. vjeux avoids fsk's exact inter-column split-K combine, yet its own stream-K fixups, final two-pass norm, and in-grid barrier can have the same kind of latency. Per-kernel ncu alone cannot clear those; nsys and end-to-end paired times are required.

## 3. Load, repack, routing, combine, graph, and prepare

### Weight layouts

vjeux keeps the original NVFP4 information but makes several same-width permutations:

- base packed codes/scales;
- fat-order `[256-row unit][16 stages][32 KB codes | 4 KB scales]`;
- unit-order `[16-row block][32 KB codes | 4 KB scales]`;
- WGS `[256-row unit][16 stages][4 warpgroups][9,216 B]`.

The WGS slice contains 8 KB natural-k codes and 1 KB scales per warpgroup. Scales use the PRMT-friendly `[j][h]` layout. These are lossless permutations, not wider dequantized banks. Preparing all variants means one more weight-bank copy than a minimal single-route implementation needs.

r20_fc similarly uses lossless L13 permutations for the board, mkw, and wsk. Its wsk stage is a sequence of 2,304-B (64-row, k64) units rather than vjeux's 36-KB unit. r20's L13 costs 9 integer ops; vjeux's DQ7 layout is cheaper on paper and needs SASS/issue validation.

### Routing and combine

vjeux builds jobs in every CTA: fat jobs first, then skinny jobs, with expert order within each class. WGS uses cost-weighted stage ranges and global fixups for units cut between CTAs. The final norm/combine is inside the persistent kernel.

r20 rebuilds deterministic per-expert pair lists in every CTA. K1 releases per-expert counters; K2 acquire-polls them (DFL) so K2 can start during K1's tail. K3 is a separate PDL kernel and resets the counters. At bs >= 91, wsk instead does a cooperative fused K1+K2 with internal releases/polls and then the same K3.

### PDL / CUDA graph structure

vjeux sets `PDL=False`, correctly for a one-launch call. Its `griddepcontrol.wait` and `launch_dependents` are effectively inert without the launch attribute. Graph safety instead depends on its generation counter, double-buffered sum-of-squares storage, and zeroing of per-launch flags.

r20 is a genuine PDL chain: `griddep_launch` at kernel entry, dependent K2/K3 with `griddepcontrol.wait`, and DFL acquire/release on the small buckets. wsk adds a cooperative launch for its in-grid waits.

### Prepare-time work and tuning

vjeux compiles the selected static variants and repacks the weights. `DIAG=False`, `DIAG_VARIANTS={}`, and `DIAG_BW=False`: there is no runtime timing or per-shape tuning in the scored path. Cost tables and tiny/main variants were tuned offline. There is no prepare correctness self-test, occupancy sweep, graph validation, or launch-refusal fallback.

r20 also has frozen tables, not online tuning, but adds self-tests against FP32, graph replay checks, occupancy queries, and an exact-size launch sweep before enabling wsk. Those guards found real issues in our earlier rounds and should be retained.

## 4. Rebase plan

### Phase A — make vjeux a safe base, before any performance claim

1. **Close the TMA WAR protocol.** After generic LDS of a TMA-filled stage, every consumer lane must execute `fence.proxy.async.shared::cta` before the warp's empty-barrier arrive / before a thread-0 TMA refill. The WGS weight empty arrive around source line 2804, skinny refill after `CTA_SYNC` around 1326-1329, and WS slot release around 2134-2135 need review and the appropriate per-lane fence + `__syncwarp` + lane-0 arrive. Existing fences at function entry and before wgmma do not discharge this per-slot WAR requirement.
2. **Make in-grid waiting explicit and safe.** WGS's grid barrier and the `doneA` / `doneAs` / `xready` waits currently use a plain launch with grid = #SMs. Use a cooperative launch for the affected builds, query occupancy with the exact block/smem configuration, and sweep every dispatchable size before enabling the route. A refusal must select a safe fallback before graph capture.
3. **Stress the workspace generation protocol.** The `ss` double buffer, `wgs_fix` load-then-zero partials, and `doneA` / `doneAs` / `xready` resets are valid only if the grid barrier and release/acquire order hold. Require bitwise queued-replay stress, counter checks, and poison controls before rebase.
4. **Keep `DIAG` and `DIAG_BW` False.** No diagnostic timing, bandwidth microbenchmark, or extra diagnostic variant belongs in prepare or the timed path.
5. **Validate actual registers.** WGS has `__launch_bounds__`, so a future `setmaxnreg` would be retained by ptxas, but there is none now. Do not infer 96 registers from comments. Trace actual allocation and spills before changing warp count or N.

### Phase B — add the guards vjeux lacks

- Eager and graph tests at M = 1, 4, 5, 8, 9, 16, 17, 33, 64, 65, 257, 384, 385, plus 128-skewed and nearby normal/skewed shapes.
- Explicit boundary tests for 4/5, 8/9, 16/17, 63/64, 383/384/385, and > 1024.
- Exact-size cooperative launch sweeps for each WGS/collective build; prepare fallback to a proven path on failure.
- Replay stress at every adopted route, including several hundred queued replays with fresh graphs and cold L2.
- A generic-scale test that takes `MAIN_FALLBACK_DEFINES`; do not let the PRMT-only WGS path silently cover unsupported scale bytes.

### Phase C — offer our measured engines as alternatives, not additive promises

1. **r20 wsk at bs 91-362.** Keep vjeux tiny/MID paths initially, then A/B wsk against vjeux WGS at 91, 128, 181, 256, 300, 361. Evidence for wsk: paired r20 gains of 6.4% at 128, 11% at 181, 11.6% at 192, 10.9% at 256, 13.9% at 300, and 17% at 361. If those deltas reproduce against vjeux, the two affected scored loads could gain roughly 2-4% on the overall MoE geomean. If vjeux WGS is already faster, keep it instead.
2. **r19 mkw for large/robustness buckets.** Its hybrid at 256 was about 34 us faster than the older board route, with much larger gains at 512-1024 and one-pass W128 above 1024. It is the natural candidate to replace vjeux's 384-token chunking above 362 and especially above 1024. These are mostly nearby-shape gains, not a claimed scored-speedup.
3. **Keep protocols and scratch separate.** vjeux's one-kernel route keeps `PDL=False`; our wsk/mkw routes retain their PDL/DFL chain and independent counter buffers. Do not share generation counters or workspace between the two families.
4. **Do not carry rejected r21k work.** zgc, zcc, and unfinished ptx are not rebase inputs. zcc's bs64 launch failure remains a separate open bug, not something to port into vjeux.

### Expected gain and risk posture

The expected baseline improvement is the already reported vjeux 2.3245x versus our 1.975x, not “2.3245 plus all our deltas.” wsk/mkw are optional per-bucket replacements selected only by paired A/B. The fence and cooperative-launch work is correctness-critical; r20 measured cooperative launch overhead at <= 0.2 us, so it should not be a material speed cost. Nearby guards affect robustness rather than the scored geomean and are still required for final review.

## 5. H200 evidence needed before final adoption

- Per-shape vjeux versus r20 timing and traces from `h200/vjeux_cmp`, including actual WGS/tiny register counts and smem.
- ncu at all six scored buckets to separate feed, consumer, fixup, and final-combine costs.
- nsys timelines for launch boundaries, xA gather, in-grid waits, and final work.
- memcheck/synccheck for every build family, plus fresh-input graph soak and counter-reset checks.
- SASS review of every TMA slot release added in Phase A, and confirmation that `DIAG` / `DIAG_BW` remain False.

Adopt only after correctness is clean and paired end-to-end ratios favor the rebased route. `h200/vjeux_cmp/results/moe__vjeux.json` currently records a local sm_120 WGS build failure (wgmma unsupported), so it is not performance evidence.
