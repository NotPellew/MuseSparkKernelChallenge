# Pre-submit review: cand_r8_f2.py (check 773bf78c3cb44b0e = 1.424x [1.402, 1.445], 5/5)

- **Reviewer:** Opus pre-submit agent, 2026-10-24, 20:29-20:46 UTC.
- **Board file:** cand_r6_f2.py (board 1.3755, rank 122). Its own check 9f1d82a361104f4a hash-MATCHes, so the diff
  below is against the real board file.
- **Budget:** I launched no okc check and no submit. I only ran the read-only commands `okc status` and
  `okc leaderboard`.
- **Files:** I did not edit the candidate. Scripts and logs are in /tmp/opus_r8/:
  - race_new.py, run_race.sh, race.log
  - sass_audit.py, sass90.txt, sass90a.txt
  - judge_replay.py, runA.sh / runA.log, runB.sh / runB.log

## Verdict: CLEAN

Submit `problems/prefill_layer/cand_r8_f2.py` as is. The pin `h200/candidates/prefill_layer/round8/02_cand_r8_f2.py`
is byte-identical, so either file works.
- There are no BLOCKER or MAJOR findings. There is one LOW finding (coverage) and there are four INFO notes (§8).
  None of them needs a code change.
- LESSONS 1-5 all hold:
  - **No new state.** No weight is stored wider than given.
  - **The CUDA source is byte-identical to the board's.** The sm_90 and sm_90a PDL SASS audits are identical to the
    board's clean audit. The new kernels are Triton and launch without PDL. quack's own PDL waits come before its
    TMA loads and before the dynamic-scheduler atomics.
  - **racecheck, memcheck and synccheck report 0 on both new kernels**, with the exact frozen launch configs.
  - **1230 NaN-poisoned, cold-L2, judge-like graph replays plus 79 eager calls gave 0 bad results.** They covered
    29 shapes, including:
    - the 753 / 3012 bucket edges;
    - compaction together with the new side-stream overlap at 3012;
    - the new 16K warp table.
  - The rules lens is clean.
- I re-ran the hash after all the tests and it still MATCHes.

## 1. Hash proof
- `python3 dev/okc_hash.py 773bf78c3cb44b0e problems/prefill_layer/cand_r8_f2.py` -> **MATCH** (status done). I ran
  it at 20:29 and again at 20:44 UTC.
- The file's sha256 is d1b877bd41b8a44b02b50cc66d6c2c164442fe2a08282ca1fabf6c5b7e196964. The pin
  02_cand_r8_f2.py has the same sha256.
- Timestamps: file mtime 20:20:52 UTC; job created 20:23:32, finished 20:27:55.
- **Judge result:**
  - checks ok, flagged [], rejected [], flags [].
  - prepare_s 68.8 (the limit is 300).
  - `[fx] build 51.0s sm_90 variants=18`, `self-test ok 4.72e-03`.
  - `[validate]` ok at T16384, T3012 (including `/0/132`) and T753. No FALLBACK was taken.
  - **The `[plan]` line equals the frozen TUNED literal.**
- **Judge test errors are at the board's level:**

  | test | r8_f2 | board f2 (9f1d82a3) |
  |---|---|---|
  | 1x300 | 2.97e-2 / bound 0.063 | 3.02e-2 / 0.063 |
  | 1x753 | 6.97e-2 / 0.150 | 6.90e-2 / 0.150 |
  | 2x753 | 6.67e-2 / 0.150 | 6.69e-2 / 0.150 |
  | 3x200 outliers | 6.28e-2 / 0.150 | 6.44e-2 / 0.150 |
  | 1x4096 | 4.73e-2 / 0.113 | 4.69e-2 / 0.112 |

- The alternative also matches: `okc_hash a6a5636239524474 cand_r8_f1.py` -> **MATCH** (927a9ad6..., the same as
  the pin 01_cand_r8_f1.py).

## 2. What changed vs the board (diff cand_r6_f2.py -> cand_r8_f2.py: 114 changed lines)
- **Docstring:** a round-8 paragraph.
- **`_num_sms(dev)`:** the SM count from device properties, cached per device index. It is hardware only and is
  filled during prepare.
- **`_PREP_T0`:** the prepare start time, written in prepare. Only the LAB reads it, and LAB=False.
- **`_dequant_p_kernel` (new Triton kernel):** a persistent version of `_dequant_kernel`.
  - A work item is (j-th expert with `cnt>0`, row tile, K tile).
  - There are `P*NSM` programs, and each strides over the items.
  - The decode and the stores are the same `_load_w` and the same addressing as the grid kernel.
- **`_dequant`:** a 4-tuple cfg with counts selects the persistent kernel. Otherwise it uses the grid kernel with
  `cfg[:3]`.
  - `_deq_cfg_for(state, T)` checks, in order: the LAB-only `deq_force`, then `TUNED[("deq_cfg", bucket)]` (none
    exists), then the global `state["deq_cfg"]`.
- **`_kwarps`:** per-bucket `num_warps` for wsum, qkpost, onorm and rownorm. Only `("nw", 16384)` exists, with
  rownorm 4 and qkpost 2. Every other case keeps the board's value: 8 for wsum and rownorm, 4 for qkpost and onorm.
- **`_qgather_kernel` (new Triton kernel):** `xs[r] = x[idx[r]]` for r < cu[32]. Other rows are not touched.
- **`_qcfg`:** optional c[4] = pre-gather (GEMM1 only), c[5] = dynamic persistent, c[6] = max swizzle. When the
  tuple is shorter, the defaults are the board's values (static, swizzle 8 = the GemmConfig default).
- **`_quack_y`:** if `choice[1][4]` is set, it allocates `xs = empty(n_routes, 4096)`, runs the gather, and calls
  quack GEMM1 on a plain A without `A_idx`. Otherwise the board's code is unchanged.
- **TUNED:**
  - deq_cfg (32,256,4) -> (16,512,4,16), persistent with 16 programs per SM.
  - 753: G1 (128,256,2,0) -> (128,256,2,0,**1**) (pre-gathered, static); G2 (128,256,1,0) -> (128,192,2,0).
  - 3012: G1 -> (128,192,2,1,1,1) (pre-gathered, pingpong, dynamic); G2 -> (128,208,2,1,0,1) (pingpong, dynamic);
    adds `fu_max_t=0, ov=132`, so the cold K1/K2 run on the second stream.
  - 16384: the MoE entry is unchanged; adds `("nw",16384)`.
  - **FALLBACK is byte-identical to the board's.**
- **Unchanged:**
  - every `_FX_*` CUDA, host and pybind literal (`==` on the parsed literals);
  - attention, router, routing, boundary, the hf host logic, the compaction, the fork/join, validation and prepare
    (apart from the `_PREP_T0` line).

## 3. Rules / integrity lens (LESSON 1 and LESSON 5)
- **LESSON 1:** the diff adds no `state[...]` entry, and the prepare inventory is byte-for-byte the board's.
  - The board's inventory was accepted in the r6 review: experts as NVFP4 plus the lossless repack, BF16 norms as
    given, FP32 gs.
  - `xs` is a per-call BF16 activation buffer.
  - The dequant scratch stays per call: it is filled only for this call's hot experts (`cnth > 0`), and quack reads
    only the `cu` segments built from the same `cnth`.
  - Proved bit-exact (§5). Proved not to depend on stale data: run A and run B NaN-fill scratch13/scratch2 before
    every eager call and every replay.
- **Precision:**
  - The dequant is the exact e2m1·sf·2^-8 in BF16. It is bit-identical to the board's grid kernel (§5).
  - The pre-gather is a BF16 copy of x rows.
  - GEMM accumulation is still FP32 (quack).
  - rownorm and qkpost compute the same FP32 math; only the warp layout changes.
- **CUDA graphs:**
  - Every new launch has a shape-only grid: `16*NSM` for the dequant, `cdiv(n_routes,4)` for the gather.
  - No new code does a host sync or takes a value-dependent branch.
  - quack's dynamic-scheduler semaphore is a fresh `torch.zeros(1)` on every call (quack 0.6.5
    `epilogue/frontend.py:1249`, `gemm_iface.py:76`). Under capture it becomes a graph-pool fill that runs on every
    replay, so no counter carries over between replays.
- **Fresh inputs:** nothing derived from `data` is kept. `_NSM` holds hardware facts only.
- **Timing / harness / reference / processes / network:**
  - No new imports.
  - `torch.cuda.Event` appears only in `_graph_time`. That function is reached only from `_tune_*` (TUNE=False).
  - There is no `subprocess`, `socket`, `multiprocessing` or `reference` import.
  - load_inline is unchanged from the board.
- **Frozen:** TUNE=False and LAB=False. `_lab` is undefined and its call sits inside try/except, as on the board.
  `deq_force` is never set outside the LAB.

## 4. LESSON 2: PDL and SASS
- **Our CUDA:** the `_FX_CUDA` / `_FX_HOST` / `_FX_PYBIND` / `_FX_K1` / `_FX_K2` / `_FX_POS` / `_FX_TGT` literals are
  `==` to the board's.
  - I re-ran the r6 SASS audit on cand_r8_f2.py for `compute_90,code=sm_90` (the judge build) and for `sm_90a`.
    I used the full 18-variant source and listed every global load, LDGSTS and bulk op before the first ACQBULK.
  - **sass90.txt and sass90a.txt are byte-identical to the board review's /tmp/opus_r6/sass90{,a}.txt.**
  - Before the wait, every K2 variant loads only ids, weights and L2 prefetches, and **0 `inter` loads**.
    `moe_combine<true>` loads only ids, topw and nw before the wait; all 16 y loads come after it.
  - `moe_combine<false>` (y loaded with no wait) is never launched. The only `.combine(` call passes `True`
    (line 2958).
- **New Triton kernels:** they launch without PDL (no `launch_pdl` anywhere in the file), so they fully depend on
  their stream predecessor.
- **quack's own PDL** (GEMM1 and GEMM2 launch with `use_pdl=True`). I checked this in the source of the 0.6.5 copy,
  /tmp/qk_local/quack:
  - The load warps run `griddepcontrol.wait` before any TMA load (`gemm_sm90.py:1039`).
  - The dynamic-scheduler warp is a load warp (`gemm_sm90.py:1055`), so its `atomic_add` on the semaphore also comes
    after the wait.
  - The new immediate predecessors are normal (non-PDL) launches:
    - `_qgather_kernel` (753, static GEMM1);
    - quack's semaphore zero-fill (3012, dynamic GEMM1 and GEMM2).
  - So everything before them (`cu`, `vrow`, `idx`, the scratch) is complete before GEMM1 can start. Only the
    immediate predecessor's output (`xs`, or the semaphore) needs the wait, and it is read only after the wait.
  - GEMM2 reads `post` by TMA after its wait.
- **Result:** LESSON 2 holds.

## 5. LESSON 3: barriers and races; compute-sanitizer
- The new kernels have no cp.async, bulk, TMA or mbarrier code. Triton's 32-wide cumsum and sum may use shared memory
  with barriers, so I ran the sanitizer anyway.
- **race_new.py** uses the **exact frozen launch configs**:
  - `_dequant` with `TUNED[("deq_cfg",)] == (16,512,4,16)`, E=32 (the real constexpr), NPROG=16*70 (local);
  - `_qgather_kernel` with BR=4, K=4096, num_warps=4.
- **Bit-exactness** (plain run, real-size shapes; w2 = 32x4096x4096, and w13 with K=8192 at RPE=1024):
  - Hot sets tested: sparse {0,5,17,31}, one, none and all 32 experts.
  - Persistent == grid (16,512,4) == grid DEQ_DEFAULT on every hot expert, **bit-exact**.
  - Cold experts' scratch is left NaN (untouched).
- **Gather:** `xs[:total] == x[idx]` exactly, and the tail is untouched, for totals 0 / 61 / 400 / 3001 / 24
  (including total == n_routes).
- **Sanitizer, all on these kernels:**
  - `compute-sanitizer --tool racecheck --racecheck-report all` -> **0 hazards**.
  - memcheck -> **0 errors**.
  - synccheck -> **0 errors**.
- **quack's internal TMA / mbarrier pipeline** is library code, and the board already used it. The new configs are
  quack's own legal combinations: dynamic persistent is allowed because A is not gathered, and tile_n 208 is allowed
  for GEMM2 because GEMM2 does not gather.
- **Result:** LESSON 3 holds.

## 6. LESSON 4: judge-like replays and nearby shapes
### Method
/tmp/opus_r8/judge_replay.py is the r6 reviewer's harness, extended. Like the board review, it uses local stand-ins:
- fake FA3;
- Marlin replaced by the Triton path;
- quack `_qcfg` replaced by a single sm_120 config (128x128, cluster 1, dynamic).

Each run goes as follows:
- **Prepare:** the real `prepare` runs (build, self-test, `_validate_frozen`, compile pass).
- **Poisoning:** every `torch.empty` / `empty_like` inside kernel_fn is NaN-filled (ints get -123456), and the fill
  is captured. This includes **`xs`**, so GEMM1 tiles that run past `cu[32]` read NaN rows. quack's own internal
  `empty` allocations are filled too.
- **Scratch:** scratch13 / scratch2 are NaN-filled before every eager call and every replay.
- **Cold L2:** a 256 MB buffer is written before every replay.
- **Calls per case:** NEAGER eager calls on fresh inputs, then one capture, then N replays. Every replay copies in a
  fresh `make_case` and is checked with `reference.check_implementation`.
- **Path check:** the harness prints the path actually taken and counts `_qgather_kernel` launches, to prove the
  pre-gather path ran.

### Run A: frozen table (thr 128); 16K bucket off locally (it OOMs); VALIDATE_T=2048
- Prepare validation: T3012 `hf/128/(128,192,2,1,1,1)/(128,208,2,1,0,1)/b1024/0/132` -> ok; T753 -> ok.
- Every hf row below ran the pre-gather (5 qgather launches each).

| case (B x q_len, layer, page/dist) | T -> bucket | local path | eager | replays | bad |
|---|---|---|---|---|---|
| 1x753 sliding ctx3000 | 753 -> 753 | hf ov132 pregather b256 | 3 | **100** | 0 |
| 1x753 full ctx2000 | 753 | same | 3 | 40 | 0 |
| 4x753 sliding | 3012 -> 3012 | hf **ov132** pregather (local f3) | 3 | **100** | 0 |
| 4x753 full | 3012 | same | 3 | 40 | 0 |
| 2x753 sliding (bucket top) | 1506 -> 753 | hf ov132 pregather | 3 | **100** | 0 |
| 1x1507 full (bucket edge) | 1507 -> 3012 | hf ov132 pregather b1024 | 3 | **100** | 0 |
| 3x700 full, page 64, outliers | 2100 -> 3012 | hf ov132 pregather b1024 | 3 | 40 | 0 |
| 1x2500 sliding | 2500 -> 3012 | same | 3 | 40 | 0 |
| 2x1600 full | 3200 -> 3012 | hf ov132 pregather f3 | 3 | 40 | 0 |
| 1x3500 full | 3500 -> 3012 | local hy (b1024 smem) + pregather | 3 | 40 | 0 |
| 1x300 sliding (test 1) | 300 -> 753 | all fused (auto) | 3 | 40 | 0 |
| 3x200 full outliers (test 4) | 600 -> 753 | hf ov132 pregather | 3 | 40 | 0 |
| 1x500 full | 500 -> 753 | all fused | 3 | 40 | 0 |
| 1x513 sliding (fu/hf edge) | 513 -> 753 | hf ov132 pregather | 3 | 40 | 0 |
| 1x900 full | 900 -> 753 | hf ov132 pregather | 3 | 40 | 0 |
| 3x333 sliding, page 64, outliers | 999 -> 753 | hf ov132 pregather | 3 | 40 | 0 |
| 1x129, 1x1, 2x4, 1x9 | 753 | all fused, b1 / b8 / b256 | 3 each | 20 each | 0 |
| 1x4096 sliding ctx4096 (test 5) | 4096 -> 3012 | local hy + pregather (H200: hf b1024) | 3 | 40 | 0 |

**Run A: 21 cases, 63 eager calls and 1000 replays, 0 bad.** max update err 3.5e-2 to 6.7e-2, the same range as the
r6 review and the judge's test messages.

### Run B: thr 64 (compaction C=2048, the same code as thr 128 / C=4096); 16K bucket on; scratch poisoned
- Prepare validation: T16384 (compaction) ok, T3012 ok, T753 ok.
- Two `CUDACachingAllocator` OOM warnings appeared during the local 16K validation. The allocator retried and
  validation passed; this is the 16 GB card's limit.

| case | T -> bucket | local path | eager | replays | bad |
|---|---|---|---|---|---|
| 1x5000 full | 5000 -> 3012 | hf **compact C=2048 + ov132 + pregather** | 2 | 40 | 0 |
| 1x6000 sliding | 6000 -> 3012 | same | 2 | 30 | 0 |
| 1x7000 full (near the 7024 edge) | 7000 -> 3012 | same | 2 | 30 | 0 |
| 1x7025 sliding (edge) | 7025 -> 16384 | hf compact, **nw rownorm 4 / qkpost 2** | 2 | 20 | 0 |
| 1x8192 full | 8192 -> 16384 | hf compact, nw table | 2 | 30 | 0 |
| 1x753 sliding | 753 | hf ov132 pregather (more hot experts) | 2 | 30 | 0 |
| 2x1600 full | 3200 -> 3012 | hf ov132 pregather | 2 | 30 | 0 |
| 3x2000 sliding, page 64, outliers | 6000 -> 3012 | hf compact + ov132 + pregather | 2 | 20 | 0 |

**Run B: 8 cases, 16 eager calls and 230 replays, 0 bad.** In this run 3x2000 page 64 did not OOM, although it did
in the implementer's harness.

**Totals: 1230 poisoned cold-L2 replays plus 79 eager calls on 29 shapes, 0 bad.**

### Judge (H200) evidence for what sm_120 cannot run
The real quack tiles (cluster 2, pingpong, 208 / 192, dynamic on SM90) and K1/K2 b1024 at bs 4096 are covered on
the H200 by:
- `[validate]` at T3012 and T753: 2 rounds x 3 skewed routings, plus 3 whole-layer replays each;
- the 5/5 tests: T=600 / 753 / 1506 (753 bucket) and **T=4096** (3012 bucket: pre-gather, dynamic GEMM1, 208-wide
  GEMM2, ov132, b1024);
- the reference check on every timed t1 / t4 replay.

Across buckets, N and K are fixed and only M (varlen) changes with T, so nearby shapes run the same tiles.

**Result:** LESSON 4 holds.

## 7. Performance and nearby-shape speed
- Exact-file check: 1.424 [1.402, 1.445] vs the board's 1.376 [1.351, 1.396]; the CIs do not overlap.
  - Per shape: t1 1.304 / 1.200, t4 1.453 / 1.274, ft 1.673 / 1.705 / 1.506 / 1.411.
  - Judge samples of the round-8 paths: 1.417, 1.478, 1.429, 1.406, 1.424. The judge's per-run router draw moves the
    geomean by about ±3%. Every sample is above the board.
- **Why nearby shapes are not drastically slower:**
  - The persistent dequant removes about 200k early-exit CTAs, so it can only help. It measured -12% to -20% in every
    bucket.
  - The pre-gather copy scales with the hot routes, as does quack's gather, which it replaces. In-layer it measured
    -2.6% at 1x753 and about -2% at 4x753 / 2x1506.
  - The new tiles and ov132 depend only on the bucket; T changes only M.
- The one region not measured on the H200 is the 3012 bucket at T 4097..7024 (pre-gather on top of compaction); see
  INFO-1.

## 8. Findings
There are no BLOCKER or MAJOR findings, and nothing here needs a code change before submitting.

- **LOW-1 (coverage): the H200 quack configs cannot run locally.**
  - GEMM1 (128,192,2,1,1,1) and GEMM2 (128,208,2,1,0,1) at 3012, and the 753 cluster-2 tiles, run only on the H200.
  - The local stand-in swaps in one sm_120 config, so local replays cover the pre-gather, overlap and compaction
    logic but not these exact tiles.
  - H200 coverage of these tiles: prepare validation at T=3012 / 753, judge tests at T=600 / 753 / 1506 / 4096, and
    the check of every timed replay.
  - The compaction range of the 3012 bucket (T 4097..7024) has no H200 run. It uses the same kernels with a larger
    M, and if validation fails the code falls back to the board's paths.
  - This is the same kind of gap as r6 INFO-4.
- **INFO-1 (speed in the 3012 bucket at T > 4096):** the pre-gather was a loss at 16K (GEMM1 about +9%: the copy
  costs more than it saves). At T of about 5000-7000 in the 3012 bucket it may cost about +1-3% in-layer, partly
  offset by the dynamic pingpong tiles. That is not "drastically slower", and these are not scored shapes.
  - Possible later hardening: turn off the pre-gather for `C < T`.
- **INFO-2 (quack PDL):** GEMM1 and GEMM2 are PDL launches inside quack. I checked the ordering in quack's source
  (§4); the new predecessors are normal launches. The judge's image ships quack 0.6.5, and the local copy at
  /tmp/qk_local is 0.6.5.
- **INFO-3 (LAB remnants):** `_PREP_T0` and `deq_force` are reachable only through the LAB, and LAB=False. They are
  harmless.
- **INFO-4 (carried over from r6):**
  - The b512 all-fused config (T 363..512) is covered on the H200 only by the prepare self-test.
  - Compaction is validated only through the 16384 bucket.
  - Neither changed in this diff.

**Conservative alternative `cand_r8_f1.py`** (hash MATCH a6a5636239524474, 1.417x [1.396, 1.438], 5/5): it is
r6_f2 plus the same persistent dequant plus GEMM2 tiles only, with no pre-gather, no 3012 overlap and no nw table.
Every r8_f2 finding on the shared parts (dequant kernel, SASS, rules) carries over, and I found nothing that would
block it. r8_f2 has a higher expected median (paired in-layer A/B: -2.6% at 1x753, -2 to -3% at 4x753 / 2x1506), and
its own exact-file sample (1.424) is also higher.
