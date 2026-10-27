# PRE-SUBMIT REVIEW (Sonnet 5.5): cand_o10i_cz_frozen.py (o10h + the MoE track's r18_fb kernels)

**Verdict: CLEAN.** There is no blocker and no major issue. One low-severity latent item (L1, inherited from the MoE track, self-healing) and a few nits are listed at the end. Nothing needs to change before submitting.

- No `okc check` or `okc submit` was run. Only the read-only hash proof (`dev/okc_hash.py`) touched the judge's records.
- The reviewed file was not modified (md5 7ac7b65d6ed8adcd2f4bb8b7d23b5f3d before and after).
- Kimi's o10i review (`dev/research/kimi_presubmit_decode_o10i*.md`) was not read.
- Every GPU job ran through `dev/gpurun` (8 GB cap, shared 14 GB slice) on the local 5070 Ti (sm_120). The sm_90 builds were CPU-only (`OKC_NOLOCK=1`) with a private `TMPDIR`, so no cached author build was reused. CUDA_HOME was `/usr/local/cuda-13.4`, nvcc 13.4.92.
- Scripts are in `/tmp/rev_o10i/` and logs are in `/tmp/rev_o10i/out/`. The agent's own scripts in `o13/` were used only for a cross-check (section 4, `sass_audit_k2.py`; section 5, `o11/budget_sim_o11.py`). Everything else is my own code.

## 0. Identity (PASS)

- `python3 dev/okc_hash.py 6ae1ab0c5dfe4791 problems/decode_layer/cand_o10i_cz_frozen.py` gives `MATCH job=6ae1ab0c5dfe4791 ... problem=muse_decode_layer status=done`.
- md5 is 7ac7b65d6ed8adcd2f4bb8b7d23b5f3d.
- `python3 o13/make_o10i.py cand_o10h_cz_frozen.py /tmp/rev_o10i/regen_cz.py` reproduces the file byte for byte (`cmp` identical).
- `o13/ms_snapshot_r18fb.py` is byte-identical to `problems/moe_w4a16/cand_r18_fb.py` (md5 4b2445a9, sha256 34dd0424...).
- The judge log of the exact file (`o13/L-2.log`) shows:
  - `[build] 51.0s arch=sm_90 variants=14` and `[ms] ready in 51.8s`;
  - `[ms] dfl check: T4 dfl ... T8 dfl ... T32 dfl ... T128 dfl ... T256 dfl`, every entry `e0e+00 g0e+00` (DF bit-identical to DF off, eager and graph, on the H200);
  - no DF OFF, LEAN, SKIP, `unavailable` or fallback line; 8 `[a9] ok`; `[budget] prepare (cz) done at 208.2s`.

## 1. Diff against o10h: only the MoE block, its estimate and the plans (PASS)

`/tmp/rev_o10i/diffcheck.py` compares the two files at AST level and by raw line diff.

- 412 top-level statements in each file. 405 are AST-identical.
- The 7 that differ:
  - the module docstring (L48-52, a 5-line note);
  - `_ms_CUDA_SRC` (the only changed string constant that matters);
  - `_ms_K1_SHAPES` and `_ms_K2_SHAPES` (one a2 shape each);
  - `_ms_DEFAULTS_BOARD` and `_ms_DEFAULTS`;
  - the `_ms_POS` loop;
  - `_ms_setup` (only the `(r18 FB)` log label);
  - `PREP_EST_S` (`"ms"` 55.0 to 59.0, L10571).
- Multiset of all string constants in the file: only 3 differ (the CUDA source, the log label and the docstring).
- Raw line diff: 14 hunks. All are inside the MS block (L1139-3638), plus the docstring and L10571.
- So the attention kernels (C1, WV9, SL, SL2, WV8), the compressed projections (lskc/cz), the budget logic (`_admit`, `_mandatory`, `_breserve`, ...), the plans, `prepare`, `_warm_plans` and all fallbacks are byte-identical to the board file.

## 2. The MoE source equals the reviewed cand_r18_fb.py (PASS)

**Byte comparison** (`/tmp/rev_o10i/cudacmp.py`, `pycmp.py`):
- `_ms_PYBIND` is identical to `PYBIND`.
- `_ms_CUDA_SRC` differs from `CUDA_SRC` in exactly 3 lines, all of them the documented BF16 post-norm patch of the unused mega/SSQ path:
  - the `nw` member (`const float*` becomes `const __nv_bfloat16*`);
  - the two lines `z0` / `z1` (1 + w formed in FP32).
- `_ms_HOST_TMPL` differs in exactly the matching host lines: a `TORCH_CHECK(nw.scalar_type() == at::kBFloat16, ...)` and the `reinterpret_cast`.
- The Python driver: 61 common top-level names, compared as ASTs after removing the `_ms_` prefix. Identical except:
  - the three strings above;
  - `DEFAULTS` and `DEFAULTS_BOARD`: buckets 512 and 1024 cut (the layer maps T > 256 to the 256 entry), and bucket 16 with pdl field 1 instead of 163 (DF off);
  - the `os` to `_ms_os` rename in `build_ext`;
  - the MoE file's own `prepare` and `kernel_fn`, which the layer replaces with `_ms_setup` and `_ms_fused2`.
- `_K1_SHAPES`, `_K2_SHAPES`, `POS`, `_repack_one`, `_repack`, the occupancy code and the launch glue are identical modulo naming.

**SASS comparison for sm_90** (`/tmp/rev_o10i/build_sass.py`, `sasscmp.py`):
- Flags were the file's own: `-O3 -std=c++20 -gencode=arch=compute_90,code=sm_90 --expt-relaxed-constexpr -lineinfo`.
- Two cold builds:
  - the layer, with `_ms_setup`'s own variant selection: 14 `moe_gemm` plus `moe_combine<false/true>`, 16 functions, 28 s;
  - `cand_r18_fb.py` with its full variant list: 27 functions, 31 s.
- All 16 layer functions are **text-identical including addresses and encodings** to the MoE build, and `cuobjdump -res-usage` (registers, stack, smem) is equal for all 16.
- They are also identical, 16 of 16, to the MoE track's archived Opus-audited `problems/moe_w4a16/r18/logs/fb_sm90.sass`.

## 3. Repack and norm weight (PASS)

`/tmp/rev_o10i/repack_check.py` uses the layer's real `_ms_repack_one`, once with POS13 (the file) and once with o10h's POS11.

- POS13 is a permutation of the 32 bit positions (asserted at import and re-asserted in my script).
- Ground truth: for every (output a0..a3, half lo/hi, code 0..15), a one-hot word decodes through `dequant13` to the BF16 pattern `(sign << 15) | (e1 e0 m << 6)`, with all other fragments 0. 200,000 random words with all 8 codes round-trip exactly.
- Real repack on random NVFP4 bytes (gated R = 128 and ungated R = 64): the scale layout is unchanged, the old (`dequant`, POS11) and new (`dequant13`, POS13) decoded fragments are identical for all 98,304 words, and the popcount per word is preserved. So the change is a re-placement of the same bits, with bit-identical MMA fragments.
- Storage after `_ms_setup` on the real weights (`/tmp/rev_o10i/storage.py`), every byte count equals the given one:

  | tensor | repacked | given |
  |---|---|---|
  | w13 codes (int32) vs NVFP4 | 536,870,912 B | 536,870,912 B |
  | w13 scales (uint8) vs e4m3 | 67,108,864 B | 67,108,864 B |
  | w2 codes | 268,435,456 B | 268,435,456 B |
  | w2 scales | 33,554,432 B | 33,554,432 B |
  | global scales (FP32, x256) | 128 B each | 128 B each |
  | `norm_w` (post_expert_norm) | BF16, 8,192 B | BF16, 8,192 B, bit-identical |

- The only extra state is `rdy` (32 int32) and `zrow` (4096 BF16 zeros).
- The kernel adds 1 to the BF16 norm weight in FP32 (`combine`'s `nw` is BF16, enforced by a host `TORCH_CHECK`).

## 4. PDL / DFL in the layer (PASS)

### 4a. SASS audit (own tool: `/tmp/rev_o10i/sass_audit.py`, log `out/sass_audit.log`)

It is a path-sensitive abstract interpreter over each function's CFG, run on my own sm_90 build of the layer's 16 functions:
- It folds `a.pdl` (c[0x0][0x268]) and `a.dflow` (c[0x0][0x2d0]) through MOV/ULDC/ISETP/PLOP3, so the predicated skip of ACQBULK is decided exactly.
- It tracks "waited" (ACQBULK executed, or in the DF scenario a strong counter load followed by CCTL.IVALL).
- It taints every register with the kernel parameters it was built from (forward dataflow).
- It lists every global read reachable before the wait.

Results per variant class:

| class | scenario | global reads before the wait |
|---|---|---|
| K1, 7 builds incl. the new a2 `(2,2,2a)` and a4 `(2,2,4a)` | pdl 1, dflow 0 and 1 | 5 x LDG.CONSTANT of `ids` (param 0x210) only. `x` (0x230, the pre-expert norm output) and the `out` buffer are never read before ACQBULK. PREEXIT is at the top of the kernel. |
| K2 non-DFL, 3 builds | pdl 1 | `ids` and the W2 prologue (LDG.NA.128 of 0x218/0x220) only |
| K2 DFL, 4 builds incl. the a2 K2 `(2,2,2a)` | pdl 1, dflow 0 | `ids` and W2 prologue; every LDGSTS of `inter` after ACQBULK |
| K2 DFL | pdl 1, dflow 1 (poll) | `ids`, W2 prologue and the one strong poll load of `rdy` (0x2c8). ACQBULK is unreachable; all 72/48/24/24 LDGSTS of `inter` are after strong-load + CCTL.IVALL. |
| combine<true> | pdl 1 | `ids` and `topw` only. `y` is read after ACQBULK, and so is the `rdy` reset (STG at 0x13a0, ACQBULK at 0x12d0, predicated on `rdy != nullptr`). |

- K1 release chain: in the DF scenario each of the 4 DFL K1 builds has exactly one REDG on `rdy`, and on every path to it STG < BAR.SYNC 0 < MEMBAR.ALL.GPU < REDG holds. With dflow 0 the REDG is unreachable in all 4 DFL K1 builds.
- The DF poll compares the loaded count against `need`. For the a2 K2 I read the SASS: `need = ceil(c / (8 w)) * k1nrbg` with `w = min(k1nt8, c <= 8 ? 1 : c <= 16 ? 2 : 4)` when `k1adapt`. This matches K1's `build_routing` width rule and K1's `NRBG`, and the host passes K1's `nt8`, `adapt` and `nrbg` in `_ms_gemm2`.
- A naive scan flags `combine<false>` because it has no ACQBULK. It is only launched without the PDL attribute (the host passes the same `pdl` flag to the launch and to the template choice), so it is stream-ordered. This is not a defect.
- Cross-check with the agent's `o13/sass_audit_k2.py` on my SASS: "ALL after strong-load+CCTL.IVALL" for the 4 DFL K2s. The older `r18/rev/sass_audit.py` K2 mode reports NOT ORDERED because it does not prune on `dflow`/`pdl`. That is its known limitation, and the path-sensitive audit above supersedes it.
- The final acquire after the spin loop is elided by ptxas to a bare CCTL.IVALL (the loop's last load is a relaxed strong load that already saw `>= need`). This is the same information the MoE review recorded as I1; the DF check is bit-exact on the H200.

### 4b. Counters are reset on every path

- No DF: `a.rdy = dflow ? ptr : nullptr` for both GEMMs and `combine(..., nrdy = 32 if df else 0)`. The counters are never touched. SASS confirms no REDG is reachable at dflow 0.
- DF: DF is only chosen when both kernels are DFL builds after every substitution (sfgen, fallback3, smem) and `fz` is off (`_ms_fused2` L3609). The separate `combine` zeroes `rdy[0..31]` after its wait.
- Runtime: `rdy == 0` after every one of the ~2,300 checked graph replays (section 6) and after every one of the ~2,170 block-level calls.
- DF self-check fallback:
  - A mismatch or non-finite result: both runs completed, so `combine` already reset the counters, and the bucket is set to DF off.
  - An exception inside the check (finding L1 below): counters can stay non-zero. I injected exactly that failure (K2 launch of the T128 DF run raises after K1 released counters, `/tmp/rev_o10i/exc_test.py`). The T128 bucket correctly went DF OFF, `rdy` was all zero after `prepare` (the warm-up's first DF combine cleans it), and the 4 following layer calls passed. So the hazard is real in principle and self-healing in practice.

### 4c. Forward progress

- K1 and K2 execute `griddepcontrol.launch_dependents` (PREEXIT) at their very start. K2 therefore launches only after every K1 CTA has started, and combine only after every K2 CTA has started. K1's grid is `num_sms * min(cps, occ)`, so the whole grid is resident. K2's spinning CTAs cannot starve an unscheduled K1 CTA. K1 waits only on row_norm, whose CTAs were all resident before K1 could launch.
- On the layer's streams: the `side` stream (router and routing) is joined into `main` before K1 can launch (before row_norm when k1pdl, otherwise after it). The plans have `pfw2 = 0`, `pfu = 0` at all 7 buckets (confirmed in the `[plans]` print), so the `pf` stream is never forked. Nothing else runs concurrently with the MoE block, and nothing else spins.
- Empirical: the slow-producer test (section 6) never hung or timed out in ~2,000 replays.
- On the H200 the host-side check gives the sm_90 shared-memory need of every variant at every T up to 1024 (`variant_smem`, `/tmp/rev_o10i/smem_check.py`): the maximum is 125 KB (a4 K1 at T1024) against the 227 KB opt-in limit. So no variant falls back to fallback3 for shared memory on the judge, at T256, T264 or elsewhere. Locally (limit 101,376 B) the a4 K1 fits only up to bs 34.
- `griddepcontrol` dependence on the routing output: `ids` is read by K1 before its wait. The routing kernel is not PDL-launched and its stream joins `main` before row_norm (L6754-6763), so `ids` is complete. This is pre-existing (o8 onward) and unchanged.

## 5. Prepare budget (PASS)

**Own exhaustive model** (`/tmp/rev_o10i/budget_model.py`). I re-implemented `_mandatory` / `_admit` / `_admit_a9` / `_admit_warm`, the csl2/swv combined builds, the sl2/wv8/wv9 optional builds, `_lt_setup`, the a9 gate, the warm-up and the cz wrapper from the source. It is exhaustive over all 2^11 subsets of {ms, lsk, csl2, swv, c1, sl, sl2, wv8, wv9, lt, cz} failing late (charged their full duration).

- Durations are the worst slow-node values observed on earlier judge runs (the PRESUBMIT_opus_o10f.md table). The MS build is my extrapolation: r17's 52.1 s times the cold sm_90a compile ratio 28.7/26.9 = 55.6 s. Sensitivity is shown at 51.8 s (L-2's ready time) and 59.0 s (the estimate itself).
- Calibration: at x0.94 with no failure the model gives a plain end of 185.4 s against the judge's 186.5 s (L-2).

| node speed | no failure, cz twin | worst over failure sets (ms 55.6) | worst at ms 51.8 | worst at ms 59.0 |
|---|---|---|---|---|
| x1.00 | 228.4 s (cz on) | **232.2 s** (swv late) | 228.4 s | 235.6 s |
| x1.15 | 226.8 s (cz skipped) | **246.9 s** (csl2 late, LEAN) | 246.0 s | 250.8 s |
| x1.30 | 237.7 s (cz skipped) | **279.1 s** (csl2 late, LEAN) | 274.2 s | 283.5 s (ms + csl2 late) |

- Beyond the requested envelope: x1.45 gives 291.7 s (ms + swv late). x1.60 with no failure runs LEAN and ends at 270.7 s.
- No failure set reaches 300 s at x1.00, x1.15 or x1.30, for any of the three MS durations.

**Cross-check with the real prepare code** (`o11/budget_sim_o11.py`, virtual clock, `--est ms=55.6 --cz-nocores`):

| scenario | simulated prepare |
|---|---|
| x1.00, no failure | 222.2 s |
| x1.00, swv late | 228.6 s |
| x1.00, cz late | 214.7 s |
| x1.15, no failure | 221.9 s |
| x1.15, csl2 late (LEAN) | 246.6 s |
| x1.30, no failure | 232.7 s |
| x1.30, csl2 late (LEAN) | **278.6 s** (13/13 tests pass under the LEAN board routes) |
| x1.30, ms + csl2 late | 281.4 s |

These agree with the model within about 1 s on the late-failure cases. The agent's `o13/sim` set did not include the x1.30 late-csl2 case; mine does, and it is still 21 s under the limit.

Estimate headroom: the first mandatory admission (`_mandatory("ms")`, L10641) has `0.2 + 1.35 * (EST_ms + 109.5) <= 250` and goes LEAN only above EST_ms of about 75 s. The value 59 leaves a 16 s margin at the very first decision.

## 6. Judge-like replays and the poison tests (PASS)

All runs use the cz file itself with `CZ_CORES = False` (so all 7 cz configs run locally, as on the H200), and the fresh state of `prepare`.

**Replays** (`/tmp/rev_o10i/stress.py`): kernel_fn is captured once per case into a CUDA graph. Each replay gets a fresh input (new seed: lengths, page table, cache, stream, local_start), a 256 MB L2 flush, then `reference.check_implementation` on the replay's outputs, plus `rdy == 0`.
- Shapes: T = 1, 4, 5, 8, 9, 16, 17, 32, 33, 48, 64, 128, 129, 256, 264 as decode (batch = T), plus T = 8, 16, 32, 48, 64, 128, 256, 264 as verify (batch x q_len 8: 1x8, 2x8, 4x8, 6x8, 8x8, 16x8, 32x8, 33x8), each in sliding and full. That is 46 shapes. Contexts 2,000 to 80,000, spreads fixed / agentic / mixed.
- Board weights (seed 5353): 46 x 30 = **1,380 checked replays, 0 bad, rdy_bad 0**.
- Held-out weights (weights seed 777, router seed 4242): 46 x 20 = **920 replays, 0 bad**.
- Routes taken (logged per case):
  - T1: board bucket 1 (DF off).
  - T4-5: bucket 4, DF.
  - T8-9: bucket 8 with the new K1 KS2, DF.
  - T16-17: bucket 16, DFL builds with DF off.
  - T32, 33, 48, 64: bucket 32, the a2 pair, DF.
  - T128, 129: bucket 128, the a2 pair, DF (FL 3).
  - T256, 264: bucket 256, a4 K1 requested. **Locally this runs fallback3**, because the a4 K1 needs 104-105 KB of shared memory against the card's 101,376 B.
- Other fallback paths run end to end:
  - generic-scale kernels (a planted denormal E4M3 scale, `sf_fast` False): 100 of 100 OK;
  - MS disabled (`MS_ENABLE = False`, the non-MS expert path): 100 of 100 OK;
  - wide-scale experts (`wide_scales=True`, block scales 2^-6..448): 120 of 120 OK.
- The 13 tests, the 12 scored and the 7 nearby cases pass locally with eager plus graph replay (`local_check.py cand_o10i_cz_frozen.py --graph`, logs `out/local_*.log`).

**MoE block level** (`/tmp/rev_o10i/block_test.py`): the layer's own `_ms_fused2` on adversarial per-expert token counts. Counts at the a2 tile boundaries (8/9, 16/17, 24/25, 32/33, 40/41, 64/65, = T), hot experts (1, 3, 8 shared by all tokens), uniform and skewed routings. 25 values of T (1 to 512). Every table bucket's K1/K2 pair is run (DF on where the table has it), against the same kernels with DF off and against the FP32 reference MoE (`reference._experts`), eager and under graph replay (two replays), with `rdy == 0` after each call.
- Real file: 1,400 cases, 0 bad. Worst error against the FP32 reference 2.4e-3. **DF versus DF-off differ by exactly 0** (bit-identical), in eager and in graph.
- For T <= 33 the bucket-256 entry's a4 DFL K1 fits locally, so the dequant-once K1 with its DF release chain is covered at those sizes too.
- Generic-scale weights: 280 cases, 0 bad. Wide-scale weights: 105 cases, 0 bad.

**DFL slow-producer poison test and NOPOLL control** (`/tmp/rev_o10i/make_poison.py` writes three COPIES under /tmp, the reviewed file is untouched):
- `poison_slow`: every K1 DFL CTA with `blockIdx.x % 5 == 2` sleeps 40 us at the start of every task.
  - Layer: the DF self-check keeps DF at T4, T8, T32 and T128 (and at T256, trivially so locally). 12 shapes x 20 = **240 of 240 OK**.
  - Block level, including the a4 K1 at small T: 385 of 385 OK.
- `poison_nopoll`: the same, and `wait_ready()` returns immediately (K2 never waits).
  - The self-check turns DF OFF at T4 (e 5e-1 / g 5e-1), T8, T32 and T128 (g 3e-1 to 4e-1). The layer then passes 240 of 240.
- `poison_nopoll_nocheck`: NOPOLL with the self-check disabled.
  - Layer: **220 of 240 FAIL** (NaN/Inf or L2 errors 0.35 to 0.81 against bounds of 0.12-0.15). Only the T16 case, which has DF off, passes.
  - Block level: 57 of 84 cases bad. They are all the DF buckets 4, 8, 32, 128 and 256 (the 3 non-failing bucket-256 cases are the T128 ones, where the a4 K1 does not fit locally and runs fallback3 with DF off). Buckets 1 and 16 (DF off) are never bad.
  - So the poison is effective, the polls are what keep DF correct, and the self-check is a working safety net.

## 7. Rules (PASS)

`/tmp/rev_o10i/rules_scan.py` (AST + regex) and reading:
- **Graph-capturable.** kernel_fn is captured once and replayed ~2,300 times. The only `.synchronize()` reachable by name from `kernel_fn` is the `dbg` branch (L6826), which is taken only if `state["dbg"]` is set. `state["dbg"]` exists only inside the warm-up self-check (it is popped there). The judge never sets it.
- **Fresh inputs.** Nothing derived from `data` is cached. The replays above feed different inputs into a graph captured once, and the layer passes.
- **FP8 KV, queries at least E4M3, every key attended.** The attention and routing code is AST-identical to the board's o10h, which the c1q review covered (section 1).
- **No timing, harness, process, network or reference import.** The imports are `torch`, `triton`, `sgl_kernel`, `sglang` (the baseline's own modules, used by the FA3 / Marlin fallbacks), the problem's `nvfp4` helper, and `hashlib`, `math`, `os`, `statistics`, `tempfile`, `time`, `types`, `typing`. There is no `reference` / `checks` import, no `subprocess`, `socket`, `urllib`, `requests`, `multiprocessing` or `threading`. `time.time()` appears only in `prepare` for the budget and log lines. `torch.cuda.Event` appears only in the TUNE sections, which are off.
- **Native code only via `load_inline`.** The cuBLASLt `dlopen` is inside the load_inline source and unchanged from o10h (reviewed before).
- **Frozen.** `TUNE`, `TUNE3`, `TUNE3B`, `TUNE3C`, `TUNE4`, `TUNE5`, `TUNE8`, `TUNE11`, `_ms_TUNE`, `O8_MS_EXTRA`, `R4_MS_EXTRA` and `SELF_CHECK_LOCAL` are all False. The runtime checks (DF self-check, a9 gate, warm-up, cz checks) can only fall back.

## 8. Fallbacks route to the board path (PASS)

| failure | route | evidence |
|---|---|---|
| DF self-check mismatch or exception | that bucket runs the same kernels with pdl field 1 (DF off, K2 waits) | NOPOLL control: DF OFF at four buckets, layer 240 of 240 |
| a variant needs more shared memory than the device offers | fallback3 = the r15 board K1 `(8,4,1,1,1)` / K2 `(8,4,1,1,513)` pair (non-DFL, `df = 0`) | T256 and T264 run it locally, 0 bad |
| a scale byte outside the fast set | generic-scale kernels (non-DFL) | planted denormal scale, 100 of 100 OK, block level 280 of 280 |
| `_ms_setup` raises (build or setup failure) | `state["ms"] = None`, so the Marlin experts + `_post_expert_kernel` path | `MS_ENABLE = False` run passes locally via `_experts_fallback`; the Marlin kernel itself cannot run here |
| optional module fails or is not admitted | the a9 route's `_fb` route, else the board route (`_a9_prune`, `_board_route`) | budget sim: x1.30 late csl2 gives LEAN and 13 of 13 tests |
| cz skipped or failed | the plain plans are kept | sims: cz skipped at x1.15 and above, late cz failure 214.7 s |

## What stays judge-only (local card is sm_120, 101,376 B of shared memory per block)

- **The a4 dequant-once K1 at T >= 182** (the bucket-256 entry: T256, T264, V256, V264) runs fallback3 locally. Its dataflow code is covered locally only at bs <= 34 (forced through the table in the block test, including the poison and NOPOLL controls). At T256 it has run only on the H200:
  - the exact file's self-check `T256 dfl bs192 / bs256 e0 g0`;
  - the scored v32s/v32f shapes (T256) and the 13 tests of L-2, which reference-check every call.
- **T264** uses the same kernels at a slightly larger bs. Its shared memory (105 KB) fits the H200. I did not see a run of it there.
- **Execution of the sm_90 binaries** (I audited and compared their SASS; I ran the sm_120 builds), real PDL residency and timing on 132 SMs, and the real latency of the K2 spin-wait under the judge's routing skew.
- **Marlin and FA3**, the targets of the "MS unavailable" and non-a9 attention fallbacks, are not available locally. The local run used the Python stand-ins.
- **Score and timing.** I made no timing claims.

## Issues

Line numbers refer to `cand_o10i_cz_frozen.py`.

| id | severity | where | how confirmed | fix |
|---|---|---|---|---|
| L1 | LOW, latent, inherited (the MoE review's L1 for r17/r18_fb) | L3532-3534 (`_ms_df_check` except branch) | By reading. Injected a K2 launch failure after K1 released counters (`exc_test.py`): `rdy` was all zero after `prepare` (the warm-up's first DF combine resets it) and the first 4 layer calls passed. So it self-heals in practice. | Optional hardening: `st["rdy"].zero_()` after the `torch.cuda.synchronize()` in the except branch (or once at the end of `_ms_df_check`). Not needed for this submission. |
| N1 | NIT | L1382-1388 (`dequant`, the L11 decoder), L3146-3154 (`_ms_DEFAULTS_BOARD`, with its new bucket-4 line), L3422 (`_ms_fused`) | By reading and grep: no call sites reach them in the frozen file. | Delete for an upstream version. The MoE review already lists `dequant` as I6 and `_ms_DEFAULTS_BOARD` as dead code. |
| N2 | NIT, upstream | the `rdy` buffer, `_ms_setup` L3572 | By reading. One counter buffer per state, so two overlapped instances (streams or layers) would corrupt each other's counters. The judge replays one graph at a time. | Give each concurrent instance its own `rdy` (the MoE review's L2). |
| I1 | INFO | NOTES.md review guide and `o13/run_sims.sh` | `--est ms=55` sets the simulated actual MS build time, not the file's estimate (59). The sims are valid for the file as submitted. | None. |
| I2 | INFO | the "What stays judge-only" list above | | The H200 run of the exact file (L-2) is the evidence for those items. |

Not re-done: the o10h-versus-o10i SASS skeleton comparison for the 11 functions shared with o10h's build (it was outside the 8 requested checks), and the attention/projection kernels' own correctness (byte-identical to the board and previously reviewed).
