# stack10 skew-stress job (built 2026-10-30, NOT run; nothing here ran on a GPU)

Window B draft item 2 (Kimi's and DeepSeek's runtime ask, KernelLab 30zf / 30zg): stack10 (`cand_stack10.py`, md5 1c7a451e) = stack9 + V1z, where the TINY2 (T 5..8) and MID (T 9..16) MoE builds request only the skinny ring as dynamic shared memory (147,328 B).
The device code is identical to stack9's (preflight). What V1z could break is a shared-memory access beyond the smaller request, which happens only in a fat unit (an expert with more than 8 routes). A fat unit traps by design in the WS tiny builds, and MID splits an expert with more than 8 routes into ceil(routes / 8) jobs.
This job drives exactly those routings through the candidate's own router.

Run (H200 dev box, repo root): `bash problems/decode_layer/stack/stack10/s10skew_jobs.sh all` (modes: `smem`, `cases`, `compare`, `san`). Exit 0 = `S10SKEW ALL OK`; 1 = a check failed; **2 = STOP (smem mismatch)**.
Results and logs: `h200/results/s10_skew/` (`smem.log`, `cases_run.log`, `cases_compare.log`, `san_memcheck.log`, `cases/pt/*.pt`).

## Files (pinned in `MD5SUMS_skew`; `MD5SUMS` pins stack10 itself, the force files, stack9, stack8d)
| file | what |
|---|---|
| `s10skew_jobs.sh` | the job: md5 gates, ext_cache install (as `s10_jobs.sh`), the three steps in order smem, cases, san |
| `skewlib.py` | the skew inputs (`CASES`, `build_case`, `replicate`, `local_hist`) |
| `skew10.py` | checks 1 + 2: run phase (sides one at a time) and compare phase (CPU only; `--selftest` exercises the rules on fabricated results) |
| `smem10.py` | check 4 |
| `san_skew.py` | check 3 (the light driver of `np2rr_v2b/san_w4.py` with the skew cases) |

## How the skew is produced (legal inputs, the candidate's own router)
A case is a `reference.generate_input` input (batch = T, q_len 1, page 1, ctx 8000, spread fixed, dist soft) in which the first `same` requests are made identical: same residual stream, same normalized attention input, same cached K / V pages (request b's pages are copies of request 0's; equal lengths).
Identical inputs go through identical attention, boundary and router arithmetic, so the candidate's router sends all `same` tokens to the same top-8. Nothing is overridden in the kernel.
`build_case` checks the realised routing against the reference's fp64 router and retries the data seed (up to 40) until:
- the identical tokens have the same reference top-8 set;
- the busiest LOCAL expert has exactly `same` routes (U cases: the other tokens avoid every local expert the group uses);
- the 8th / 9th biased-score gap of the group is at least 2e-3, so a harmless near-tie flip cannot dissolve the case.

`local_start` is the judge's rule: the 32-expert range with the most routes.

| case | T | identical | layer | what it hits |
|---|---|---|---|---|
| S8 | 8 | 8 | sliding | TINY2 edge: 8 routes on each of the group's experts (the largest job TINY2 may see; a fat unit would trap) |
| S9 | 9 | 9 | sliding | MID, first fat expert: 9 routes -> jobs 8 + 1 |
| U9 | 9 | 8 | sliding | MID: exactly 8 on the busiest local expert (no split) plus one token elsewhere |
| S16 | 16 | 16 | sliding | MID: 16 routes -> 8 + 8 |
| U16 | 16 | 15 | sliding | MID: **15 routes on the busiest local expert** -> 8 + 7, the 16th token elsewhere |
| S16F | 16 | 16 | full | S16 on a full-attention layer |

The group's experts that fall in the local range all get `same` routes, so there are usually two or three local experts at the peak (printed per case).
T 8 uses batch 8, q_len 1 (not a verify block: verify tokens of one request differ by position and cannot be made identical).

## What runs
**Check 4 (first; mismatch = STOP).** `smem10.py` does two measurements.
1. A second module copy is built from the candidate's own cuda source plus one appended `extern "C"` function and one unused define (`-DOKC_SMEMQ=1`, own module name; the service copy and its cached builds are untouched). The function returns `okc_smem_bytes()` (the module's own query, the value `okc_run` launches with), sets MaxDynamicSharedMemorySize on `moe_fused<false>` and `<true>` exactly as `okc_run` does, and reads `cudaFuncGetAttributes` back (maxDynamicSharedSizeBytes, static smem, regs, local bytes). Both builds (TINY2, MID) build in parallel.
2. `torch.profiler` (CUPTI) records the real `moe_fused` launch of the service copy at T 4 (TINY, info only), 5, 8 (TINY2), 9, 16 (MID), 17 (main, info only). Only `<false>` launches at T <= 16 (OKC_BIGM = 64), so measurement 1 is what covers `<true>`.

**Checks 1 + 2.** `skew10.py` loads one side at a time (stack10 O1-on `repro/s10_o1on.py`, O1-off `repro/s10_o1off.py`, default file; stack9 on / off `repro/s9_o1*.py`; stack8d default `cand_stack8d.py` and O1-off `repro/s8d_o1off.py`) and runs every case: K = 5 eager calls on fresh copies of the input; on the three stack10 sides also one CUDA-graph capture (the judge's replay mode) and 2 replays on fresh inputs.
Per call it keeps the outputs, the router's own top-k ids and **routing-weight bits** (the prepare-time hook `state["np_keep_route"]` -> `state["np_route_last"]` that the candidates already carry: the tensors the router kernel wrote), the path taken, and on the first eager call and the last graph replay the problem's own check (`prob.check` -> `reference.check_implementation`).
- stack8d is compared in matching O1 states: stack10 on / default vs the stack8d default file (O1 on after its own check; a state mismatch is a FAIL), stack10 off vs `s8d_o1off`.
- stack9 is an extra: V1z changes only the smem request, so stack10 vs stack9 must be bit-identical.

**Check 3.** `compute-sanitizer --tool memcheck --kernel-name kns=moe_fused` on `san_skew.py` with S9, S16, U16 (two calls each), default file. O1 is only used at T <= 8, so the state does not matter at T 9 / 16. Shared-memory out-of-bounds against the launched size is what memcheck reports for a V1z overrun.

## Pre-registered rules (decided before any run; PASS needs all)
Exit codes: smem mismatch 2; anything else not OK 1.

**Smem (STOP).** For TINY2 and MID, both instantiations:
- S1: `okc_smem_bytes()` = 147,328;
- S2: `maxDynamicSharedSizeBytes` = 147,328 after the set, set / get errors 0;
- S3: every launched `moe_fused` at T 5, 8, 9, 16 reports shared memory = 147,328 + the kernel's static smem (0 expected).

Any mismatch: `SMEM MISMATCH (STOP)`, exit 2 immediately, no other check runs. If the query copy or the profiler could not be made to work and nothing mismatched, exit 4: the job goes on but cannot end `ALL OK`.

**Cases** (per case and side; FAIL unless marked):
- R1 no CUDA error on any call, eager or graph. A trap is `FAIL TRAP`, the context is dead, the driver re-executes itself and carries on with the remaining pairs.
- R2 path: O1 used at T <= 8 on the on / default sides and never on the off sides; RR on at all T (`np_last_path`, `o1_last`, `np_rr_last`).
- R3 the problem's own check passes (eager call 0, last graph replay) on the stack10 sides and the stack8d sides.
- R4 the returned `topk_ids` equal the router's own ids.
- R5 routing weights, recomputed from the reference's scores at the candidate's own ids, are within 2e-3 of the candidate's (relative to the row maximum; 2e-3 is the bound the candidates' own O1 check uses). If stack8d also exceeds it, WARN only (comparator not apples to apples).
- R6 router rows. For each pairing (stack10 vs stack9 in the same O1 state, stack10 vs stack8d in the same state) and each stack10 call, eager and graph, each token's row (ids + weight bits) must be bit-equal to a row that the other side produced for that token in one of its 5 eager calls. A row that matches none but has the same expert set and per-expert weights within 1e-6 relative is WARN (drift). Anything else FAIL.
- R7 hidden / stream, relative max error against the other side's first call: stack10 vs stack9 <= max(10 x stack9's own call-to-call noise, 1e-6) (bitid10's rule); stack10 vs stack8d <= max(10 x stack8d's noise, 1e-6, 1.05 x the same measure for stack9 vs stack8d), i.e. V1z must not move the outputs further from the base than stack9 already is.
- R8 stress realised: the candidate's own routing must have exactly the case's peak (S: T, U9: 8, U16: 15) routes on the busiest local expert in every call of every stack10 side. Otherwise INCONCLUSIVE (not a pass: rerun with another seed base, change `SEED0` in `skewlib.py` and `MD5SUMS_skew`).
- `SKEW10 ALL OK` needs zero FAIL and zero INCONCLUSIVE. WARNs are listed.

**Memcheck.** `ERROR SUMMARY: 0 errors`, 6 `PASS rr=True` lines (3 cases x 2 calls, each also checking the peak routes), no `FAIL` / `ERROR` line, `SAN DONE`.

A FAIL does not decide by itself that stack10 is wrong (stack9 and stack8d are in the same table, so a failure shared with them is the harness or the base); it means no stack10 submit until KernelLab and Yannic have read `cases_compare.log`.

## Box-minute estimate (UNMEASURED; hold timeout 20 min)
| step | est. | notes |
|---|---|---|
| start, md5, ext_cache install | 0.3 | |
| smem | 2-4 | service prepare ~0.3; **two cold nvcc builds of the TU in parallel, 1-3** (the one unmeasured item); 6 profiled calls |
| cases | 8-11 | weights + 6 case builds ~1; 7 sides x (import + prepare 10-25 s) ~2; per case 5 eager + graph + checks, ~8 s on the stack10 sides, ~4 s on the others; the memo makes the reference front once per input |
| memcheck | 1-2 | prepare ~16 s as in earlier san runs, 6 filtered kernels |
| total | ~12-17 | inner timeouts 360 + 540 + 240 s fit the 20 min hold |

Cuts if it runs long (env, in the queue command): `SKEW_SIDES=s10on,s10off,s10def,s8d,s8doff` (drops the stack9 extras, about 1.5 min); `SKEW_K=3`; `SKEW_MEMO=0` is slower but leaves the reference untouched.
`SKEW_MEMO` (default 1) memoizes `reference.ref_front` per pristine input object inside this process, so check_implementation recomputes the attention front once per case rather than once per checked call; the checking logic is the problem's own and unchanged.
`SKEW_JUDGE_ROUTER=1` uses the judge-like router seed (slow: it builds every scored input); the default is the reference's default router, as `san_w4` / `local_check` use.

## Verified locally (CPU only, `.venv-judge`)
- `py_compile` of all four Python files, `bash -n` of the job.
- `skewlib.build_case` on CPU with the reference weights at ctx 600: all six cases are realised within 2 seeds, with the printed peaks, local routes per expert and MID job counts above.
- `skew10.py --selftest`: the compare rules on fabricated results: a clean set passes and each injected fault is caught (flipped router row, one routing-weight bit, a trap, a failed reference check, float drift, a wrong path).
- The appended `okc_smemq` function compiles with the judge's nvcc 13.0 for sm_90a (against a stub kernel with the same template shape) and is exported (`T okc_smemq`).
- `MD5SUMS` (stack10) still passes; `cand_stack10.py`, `s10_jobs.sh`, `bitid10.py` and everything pinned were not touched.

## NOT tested (needs the box)
- Everything on a GPU: no decode kernel runs on the local sm_120.
- The full-size TU compile of the query copy (only the appended function was compiled), `ctypes` loading of the module, and the CUPTI `shared memory` field (assumed static + dynamic; the rule accepts 147,328 with or without the static part).
- Whether the real attention kernels produce bit-identical rows for identical requests (if not, R8 reports INCONCLUSIVE with the realised peaks), the `np_keep_route` hook during CUDA-graph capture, `prob.check` on the modified inputs, the re-exec after a trap, the sanitizer driver, the memo, and the timing estimate.
- stack9 and stack8d sides are loaded with the candidates' own `prepare`; if one fails to prepare on the box, its pairings are NOT RUN failures.
