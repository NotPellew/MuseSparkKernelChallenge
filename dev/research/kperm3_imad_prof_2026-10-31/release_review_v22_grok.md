# KPIP v2.2 independent review (Grok)

Reviewed seal: `v2_2/MD5SUMS` digest `1df6388fc73c02525f726415300c5ca5`, 61/61 members, `md5sum --strict -c` clean at 2026-10-31T19:43:52Z after the CPU probes below. No reseal. This file and `release_review_v22_grok_scratch/` are outside that manifest. No peer v2.2 review was read. No H200, ncu, torch GPU, native compiler, SSH, queue, or okc call was made. World label for every execution: `FAKE_WORLD_CPU_ONLY`.

## Verdict

**(A) RUN-READY** for one reduced raw-counter attempt on this exact seal, with the root prerequisites in section 3. The pinned outer command plus the joint acceptance rule are enough for seal-before-Python, reduced-only entry, the 1800s cap, and terminal-artifact agreement. They do not, by themselves, contain `setsid` descendants after a hard kill, clear inherited frozen environment keys, or establish an absolute 1830/3201 MHz lock.

**(B) RUN-READY** as a reading limit. A jointly accepted `RAW_COLLECTED` is attributed raw collection plus the identity checks and official-reference checks the sealed driver and analyzer enforce. It is not speed, time, share, causal-stage, mechanism-absence, promotion, park, preference, portability, or serving evidence. Fixtures are not candidates or approved bases. No hardware result exists.

**HOLD blockers: none.**

Low residuals in section 6 are real and do not justify withholding this attempt or resealing it first. A first-contact mismatch is `INVALID`. Preserve the files. Do not widen metrics, schemas, kernel spellings, or mapping allowlists after seeing data, and do not retry this attempt.

`SEAL.json` (outside the 61) says `READY_FOR_INDEPENDENT_REVIEW_NOT_HARDWARE`, `gpu_runs: 0`, `sealed_at_utc: 2026-10-31T19:11:19.482746+00:00`, `manifest_md5` equal to the digest above. Sealed comments in `run_prof_v22.sh:2`, `kpip_supervisor.py:4`, and `ROOT_OWNERSHIP.md:11` still say `NOT RUN-READY`. Those strings are inside the seal. The operative contract is `PREREG_V22.md` plus this review. Do not edit them for this attempt.

## 1. What this attempt is

Three mandatory arms: `B_rnx4w_kperm3`, `B_L5wF`, `B_L6F`. Scored indices 3, 5, 11. `problems/decode_layer/local_check.py:40-42` builds `SCORED` as `v in (0,1)`, `b in (1,16,32)`, `layer in (sliding, full)`, ctx 80000, page 1, `q_len` 8 only when `v=1`. That is index 3 = batch 16 q_len 1 (T16), index 5 = batch 32 q_len 1 (T32), index 11 = batch 32 q_len 8 (T256). Driver and analyzer `SHAPE_T` match (`prof_drv_v2.py:51-52`, `prof_analyze_v2.py:73`). Three profiled launches per shape. Flush 512 MiB. Two warm calls per shape are role `warm`, unchecked, unprofiled.

Official numeric semantics stay `problems/decode_layer/reference.py`: `REL_L2_TOL = 0.15` (line 64), `CACHE_TOL = 8e-2` (line 67), `ROUTE_TOL = 5e-2` (line 72), applied by `check_implementation` (line 640). The analyzer does not recompute them. It requires the manifest flags the driver sets after calling that function. The CPU fakes prove the wiring. They do not qualify H200 numerics.

Internal budget, from supervisor import (`T0` at `kpip_supervisor.py:78`, alarm at line 293): `DEADLINE_S=1800`, `collect_end = 1800-30-120-20-2*15 = 1600` (line 350), arm cap 480, export caps 240/240/120 clamped to the remaining collection window (lines 46-47, 197), P4 20, analyzer 120, each SMI 15, final reserve 30. Caps fail-stop. The outer `timeout 1800s` starts before shell hashing, so it binds first. The queue backstop of 1860s is kill slack, not extra collection budget. Do not raise the inner deadline to 1860.

ncu is launched with `--clock-control none` and `--profile-from-start off` (`kpip_supervisor.py:444-446`). The package does not lock clocks.

## 2. v2.1 findings against the new boundaries

Prior lead only: `release_review_v21_grok.md` digest `2aa735917e994c89cdc0184ac9c47883`. Not a clearance of v2.2.

1. **Duration spread and relative ncu clock decided `RAW_COLLECTED`.** Fixed. `prof_analyze_v2.py:546-548` and `606-608` append `DIAGNOSTIC ONLY` notes. `valid = not W` at line 549 does not include those notes. Status at line 723 is `why` only. Probe, sealed v2 harness pointed at the v2.2 analyzer: +5% on one B_L6F duration cell, old v2 analyzer rc 3; v2.2 analyzer rc 0, last line `KPIP ANALYZE RAW_COLLECTED`, stdout contains `DIAGNOSTIC ONLY`, JSON `status=RAW_COLLECTED`, `why=[]`, no `terminal` key. +3% clocks on B_L5wF: rc 0. All moe clocks `1.4e9`: rc 0. Control that still rejects: blank ALU, blank FMA, ALU `-5`, NaN clock, NaN duration, zero duration, Inf issue percent, unit `furlong`, missing FMA column, missing units row, ragged row (legacy F3a–k, harness rc 0 meaning each expected rc held).

2. **Late downgrade left `verdict.json` at `RAW_COLLECTED`.** Fixed on the v2.2 supervisor. Finalization (`kpip_supervisor.py:574-610`) publishes `verdict.json` only after end stamp and post seal, sets `terminal=true`, overwrites `status` with the supervisor verdict, and keeps the analyzer status as `analysis_status`. Probe, fake tools, scratch sandbox deleted afterward (its rewritten `MD5SUMS` is not the production seal):
   - Unpatched v2 supervisor, end-stamp rc 9: outer rc 3, job `INVALID`, `verdict.json` still `RAW_COLLECTED`, `terminal` null, no `analysis.json`. This is the old split.
   - Patched v2.2, same end-stamp failure: outer rc 3, job, `verdict.json`, `VERDICT`, and last stdout all `INVALID`, `terminal=true`, `analysis.json` still `RAW_COLLECTED`.
   - Patched, post-seal drift of `prof_drv_v2.py`: outer rc 3, same terminal agreement, reason `post-run seal check: v2 package entries changed: ['prof_drv_v2.py']`, `analysis_status` still `RAW_COLLECTED`.
   - Patched control: outer rc 0, job = JSON = `VERDICT` = last line = `RAW_COLLECTED`, `terminal=true`, arm list the three mandatory arms.

3. **Reduced mode not enforced before Python.** Fixed on the sealed entry. `run_prof_v22.sh:5-21` refuses `KPIP_REDUCED!=1`, a non-32-hex seal, a digest mismatch, and a member mismatch, and only then `exec`s `python3 -I`. Probes (`bash -x`, sentinel `OUT` unset, never the real seal so the supervisor was not started): reduced `0` rc 3 `v22_requires_reduced`; seal `zz` rc 3 `v22_seal_required`; wrong 32-hex and unset-reduced-plus-zero digest rc 3 `v22_seal_mismatch`. Sentinel directory was not created. `started_python` false. Direct `kpip_supervisor.py` still creates `OUT` at lines 299-303 before the frozen-env and seal checks. The release path is the shell.

4. **Only the last profiled launch was checked.** Fixed in the sealed driver, and the CPU fake boundary was reproduced here. Each launch stores `meta_L` and `reference.collect(with_cache(meta_L, data[i]), out).clone()` (`prof_drv_v2.py:469-479`). After `cudaProfilerStop`, every retained snap calls `reference.check_implementation` (lines 496-509). `collect` (reference.py:575-587) copies that launch's three outputs and the new K/V rows. `check_implementation` compares those snapshotted bytes with a fresh reference forward; it does not read the live cache's current new-slot bytes back as the candidate. Static S5/S6 match that shape. Runtime, `.venv/bin/python -I` through `dev/gpurun`, `CUDA_VISIBLE_DEVICES` empty, results only under scratch: N1 first-launch wrong K rows rc 2, `failed==[(3,0)]`; N2 first-launch wrong output rc 2, `failed==[(3,0)]`; N3 last-launch K corruption rc 2, `failed==[(3,2)]`. G1 runs the same first-launch K corruption on the sealed v2 driver and gets rc 0 `done`. That is the v2.1 hole, still present in v2 and closed in v2.2. G2 last-launch on the v2 driver is rc 2.

5. **Child not `-I`; extension filter too narrow.** Children are `python -I` (`run_prof_v22.sh:21`, supervisor lines 383, 449, 529). `python_isolated` is `bool(sys.flags.isolated)` (`prof_drv_v2.py:309`). The analyzer requires `is True` (`prof_analyze_v2.py:299`). `loaded_exts` walks all of `sys.modules` (driver lines 142-152). Analyzer line 408 rejects `exts_pre != exts_post`. Binding mutation `nonisolated_child` rc 3. N7 dlopen of an unlisted `.so` during a profiled launch: rc 2, mid `fail` names that path. N8 dlopen during the post fresh check: rc 2, `receipt_diff` names it, and the nine profiled checks had already passed. G3 on the sealed v2 driver: the same post-load is rc 0. N9 unmapped main extension: rc 5 `binary_receipt_fail` before `profiler_start`.

6. **Zero ALU/FMA rejected, or claimed as proof of a positive count.** Fixed and matched to the prereg. `domain_ok` (`prof_analyze_v2.py:148-156`) requires duration, SM clock, total instructions, cycles, grid, and block `> 0`, percents in `[0, 100.5]`, and every other finite value `>= 0`. Zero ALU and zero FMA on B_L6F moe rows: rc 0, JSON cell values 0, `status=RAW_COLLECTED`. A blank cell stays missing (`num` returns None, line 98-106) and is rejected. There is no prose claim that ALU must be `> 0` on the acceptance path.

7. **Mapping receipt and phase schema were not consumed.** The analyzer function `validate_driver_v22` (lines 294-380) requires schema `kpip_drv_v22/1`, the exact event list, all nine `(shape, launch)` checks with numeric/meta/raw identity, counts `expected=retained=checked=passed=9`, `failed=[]`, `warm_checked=0`, warm role object, end metadata unchanged, `cache_history_rows_changed==0`, baseline and post hashed identities equal, mid `fail==[]`, main extension dev/inode/sha bound to the baseline file, and a nonempty `receipt_scope`. Borrowed mutations, real analyzer CLI, scratch outputs, same expectations as `root_tests/test_binding.py:26-45` (that script was not executed, because it writes `binding_results.json` beside itself): control rc 0 and these rc 3: missing schema, missing first launch, duplicate launch, first-launch `numeric_ok` false, first-launch metadata false, wrong marker, raw sha missing, raw bytes boolean, warm marked profiled, count `checked=8`, history rows 1, mid fail string, post sha change, unmapped main, wrong main hash, `python_isolated` false, `profiler_stop` removed, `receipt_scope` removed. One extra case the author list does not contain is in section 6.

Legacy harness: sealed `v2/tests/test_analyze_v2.py` `run()`, analyzer and fixtures swapped to v2.2, rc 0. That function has 36 `expect()` cases: C1–C6, F2a–f, F3a–k, F4a–i, F5a–c, R1. Those cases check rc and last line. The binding mutations are what show the new fields are read.

Driver suite, this reviewer, not the author's pinned `test_results_v22.json`: `dev/gpurun` with `OKC_NOLOCK=1 OKC_MEM=8G OKC_SKIP_STALE_LOCK_CLEANUP=1 MAX_JOBS=1`, `CUDA_VISIBLE_DEVICES` empty, private scratch `TMPDIR`. First interpreter was `python3` from `gpurun`'s PATH. `driver_checks/fx_drv.py:30` `import torch` raised `ModuleNotFoundError` before any runtime assertion. S1–S7 had passed; the 18 runtime names did not run. That log is an environment miss. Re-run with the interpreter named in `test_drv_v22.py:7`, `.venv/bin/python -I -B`, output JSON only at `release_review_v22_grok_scratch/probe_out/driver_venv_results.json`: **25/25 PASS, `failed: []`, exit 0, 60.18s.** Every runtime detail records `cuda_initialized: false`. Sealed driver md5 `c2c6a89d40f3f98b60b159a2db26c260` matches `v2_2/MD5SUMS` line for `prof_drv_v2.py`. R2's assertion checks the nine pairs, counts, sha presence, and warm role. It does not compare the nine sha values with each other. Identical raw bytes may share a hash.

## 3. Root prerequisites

Run inside okc_dev at the repo root. `OUT` must not already exist. Use this command and this digest:

```
timeout --signal=TERM --kill-after=5s 1800s env KPIP_V22_SEAL=1df6388fc73c02525f726415300c5ca5 OUT=h200/results/kpip_v22_attempt1 bash dev/research/kperm3_imad_prof_2026-10-31/v2_2/run_prof_v22.sh
```

Also required, because the command does not do these itself:

1. **Joint acceptance.** Authorize `RAW_COLLECTED` only when all of these hold: outer exit status 0; `verdict.json` `status=="RAW_COLLECTED"` and `terminal==true`; `job_status.json` `verdict=="RAW_COLLECTED"`; the `VERDICT` file equals the last stdout line; that line is exactly `KPIP VERDICT RAW_COLLECTED`. Any timeout, signal, or other nonzero outer status is `INVALID` even if a file contains the success string. Do not grep for the substring. `analysis.json` and `verdict.txt` are intermediate. The end-stamp and post-seal probes left `analysis.json` at `RAW_COLLECTED` while every terminal artifact was `INVALID`.

2. **Parent cgroup owns the whole tree, including `setsid` descendants.** `Runner.run` and the clock logger use `start_new_session=True` (`kpip_supervisor.py:211` and `441`). GNU timeout's process-group signal reaches the supervisor and does not reach those sessions. The supervisor's own `kill_tree` (lines 160-187) walks `/proc` ppids only while the supervisor is alive. `on_signal` (line 91) only records `ABORT`; the poll sleeps 0.1s and `kill_tree` then allows its own 5s grace. The outer `--kill-after=5s` can `SIGKILL` the supervisor before that cleanup finishes. `PREREG_V22.md:28` already assigns descendant containment to the parent cgroup. The queue 1860s backstop is the operational envelope for that kill. It is not a longer experiment.

3. **Inherited frozen keys are absent or equal.** `FROZEN_ENV` (`kpip_supervisor.py:41-42`) refuses a different `ARMS`, `LAUNCHES`, `DEADLINE_S`, `ARM_TIMEOUT`, `KPIP_FLUSH_MB`, or `KPIP_REDUCED`. The shell exports `KPIP_REDUCED=1`. The pinned `env` does not unset the others. A pre-set `ARMS` burns the attempt after `OUT` has been created. Start from an environment that does not define those five names. Do not invoke `kpip_supervisor.py` except through the shell. Do not point `PY` or `NCU` at a different tool than the one the machine is supposed to record.

4. **Clock readback is a machine precondition, and it is not an acceptance filter.** P4 (`p4_validity.py:70-77`, exit at line 106) checks that busy SM and memory samples are each constant and that slowdown bits are absent. It does not compare against 1830 or 3201. The supervisor accepts P4 rc 0, 1, and 2 (`kpip_supervisor.py:527-528`) and rejects only a timeout or any other rc. The analyzer accepts a uniform `1.4e9` Hz. `RAW_COLLECTED` does not mean the clocks were locked. Root supplies a machine where SM and memory clocks can be read, on an exclusive queue, at a fresh price under $2/GPU-hour, with at most one start per hour. If root wants a lock, root locks it outside this package and does not read the label as proof.

5. **Stop, fetch, and discard paid idle** after the reviewed queue drain, as `PREREG_V22.md:28` says. No second attempt on this seal after a mismatch.

## 4. Permitted reading of `RAW_COLLECTED`

Permitted:

- The three arms ran under the sealed sources, reduced mode, shapes 3/5/11, three profiled launches each, flush 512.
- Each retained launch has a raw sha and byte count, `numeric_ok`, metadata unchanged versus the pre-call snapshot, and the end-state history check in section 6.
- File-backed host mappings hashed at baseline (after marker JIT and both warms, before `cudaProfilerStart`) still match at the post rehash: dev, inode, identity, sha256, size. Mid receipt reports no new or removed hashed mapping. The main extension's realpath, dev, inode, and sha256 match the mapped file. `exts_pre == exts_post` with no name filter. `python_isolated` is true.
- Required counter cells are present, finite, and in the domains of section 2 item 6. ALU and FMA pipes may be real zeros. Optional metrics listed `UNAVAILABLE` stay unavailable. Missing source-PC attribution stays unavailable.

Not permitted, even though the JSON and stdout still carry the fields:

- `ncu_r`, `ncu_sep`, `dALU`, `dFMA`, `dALU_le_minus_2pct` (`prof_analyze_v2.py:658-665`). `MECH_ALU_DROP` only fills that flag. `PROMOTE_R`, `GUARD_R`, `PARK_R`, and `PARK_ANY_R` (lines 38-41) have no reader.
- Headroom tags `FEED`, `SYNC`, `MATH`, `HBM_ROOF`, `ISSUE` (lines 689-698) and PC class percents.
- Within-cell duration spread and SM-clock distance from the job median. Those notes are printed. They are not copied into `analysis.json` (`res` never stores `notes`). Absence of the sentence from the JSON does not mean the spread was small. Read `verdict.txt` / the analyzer section of stdout for the diagnostic, and do not treat it as a pass/fail.
- P4 `INVALID` or `INSUFFICIENT`. Either may sit beside `RAW_COLLECTED`. Neither is a performance claim, and neither is an absolute lock.
- GPU cubin/PTX that the CUDA driver loaded from memory. `RECEIPT_SCOPE` (`prof_drv_v2.py:64-70`) covers file-backed host mappings. A mapped `.so` hash covers cubins only as bytes inside that file. The marker cubin is hashed when Triton exposes `asm["cubin"]` (lines 422-424). The analyzer does not require that hash.
- Any conclusion that the sampled path or the numeric checks qualify a kernel for serving, or that a fixture is an approved base.

## 5. First-contact uncertainties

These are unknown on this host because nothing here has run ncu or a real arm. Each one fails closed. A failure burns the single attempt.

| Uncertainty | What the sealed code will do | Cheapest evidence already in hand |
|---|---|---|
| ncu `--query-metrics-mode suffix` column layout. The supervisor keeps a row when token 0 contains `__` and there are at least 3 fields, and stores field 3 as the unit (`kpip_supervisor.py:397-411`). A required name missing from that map stops before collection. | `Stop` / `INVALID` before arms. Required names include `gpu__time_duration.sum`, `sm__cycles_elapsed.avg.per_second`, `smsp__inst_executed.sum`, `smsp__inst_executed_pipe_alu.sum`, `smsp__inst_executed_pipe_fma.sum`, the issue-active percent, two stall ratios, and `dram__throughput.avg.pct_of_peak_sustained_elapsed` (lines 63-69). | Not observed for this ncu. An older local export `h200/results/round2b_opus1/ncu_idx3.csv` has a units row whose first cell is empty, `gpu__time_duration.sum` unit `ns` and value `50,720` (parser strips commas), and `launch__grid_size` value `132`. That file's header does not contain the clock, ALU, or FMA names this job requires. It does not prove those names exist. |
| Demangled kernel spelling. `RX_MOE` is a full match (`prof_analyze_v2.py:76`): optional `void `, optional `okc::`, template argument `0`, `1`, `true`, `false`, or `(bool)` plus one of those, then `(Params)` or `(okc::Params)`. | Any other spelling drops the row and the population check fails. | Current arm source launches `okc::moe_fused<true>` or `<false>` (`arms/B_L6F.py:9210-9234`). The old CSV kernel is `void moe_fused<0>(Params)`, which the regex accepts. A spelling such as `bool=false` or an extra template argument would be `INVALID`. |
| `launch__grid_size` must parse with `num()`. A parenthesized tuple becomes `None` (`prof_analyze_v2.py:98-106`). The marker grid is then missing. | Probe `tuple_metric_grid` with `"(301, 1, 1)"`: analyzer rc 3. | The old CSV stores the scalar `132` in `launch__grid_size` and the tuple only in the display column `Grid Size`. If this ncu puts the tuple in the metric column, the attempt is `INVALID`. |
| ncu / CUPTI mapping time. Baseline is after marker JIT and both warms, and before `cudaProfilerStart` (`prof_drv_v2.py:442-466`). A new hashed file after that fails mid or post (`receipt_diff`, lines 155-172). | No after-the-fact allowlist. Prereg already says this is fatal. | N7 is the control: an `.so` mapped during the profiled window is rc 2 and the mid receipt names it. Libraries mapped at process start are inside the baseline and are fine if they stay byte-identical. Libraries mapped when the profiler actually starts are an unmeasured burn. |
| Main extension path. Lookup uses `os.path.realpath` against the maps path (`prof_drv_v2.py:447-455`). | Maps entry that is only a symlink to that realpath: exit 5 `binary_receipt_fail` before profiling. | N9 is the control for a file that is not mapped. The symlink case was not executed. |
| Address-space rehash. Baseline and post sha256 every executable or `.so`/`.cubin`/`.fatbin` mapping. Mid reuses prior hashes and still notices a new path. | A multi-minute rehash can exhaust the arm cap or the outer 1800s. That outcome is `INVALID`. | This CPU process, not the profiled one: 14 executable files, 19,115,896 bytes, 0.013s, 0 stat problems. The N7 fake world had `n_files` 49. Neither number bounds ncu+torch. |
| Cold prepare and the extra reference checks. Prepare over 300s is a NOTE (`prof_drv_v2.py:322-323`, analyzer lines 410-411), not an `INVALID` by itself. v2.2 checks all nine launches, so it does more reference work than the last-only v2 driver, including two heavy T256 checks per extra launch on the live path. | The outer 1800s still applies, hashing included. A job that does not finish is `INVALID`, not a partial success. | Not timed on H200. |
| GPU memory. Arithmetic only, from ctx 80000, agentic longest `ceil(80000*1.075)=86000`, FP8, HKV 2, HEAD_DIM 64, page 1: live KV for the three shapes plus `cache0` clones plus the 512 MiB flush = 4,059,586,560 bytes (3.781 GiB). | Not a new gate. | Excludes weights, activations, reference temporaries, and ncu. Unmeasured. |

## 6. Low residuals (do not HOLD, do not reseal for this attempt)

1. **Analyzer does not bind the disclosure sentence.** `prof_analyze_v2.py:378` accepts any nonempty `receipt_scope`. Scenario: manifest otherwise valid, `receipt_scope="x"`. Reproduction: the scratch binding probe `scope_text_only_x`, real analyzer CLI, rc 0, last line `KPIP ANALYZE RAW_COLLECTED`. Valid control: removing the key (`absent_receipt_scope`) is rc 3. The sealed driver always writes the constant `RECEIPT_SCOPE` (`prof_drv_v2.py:64-70` and `310`), and the seal covers that file. On this attempt the field will be that constant if this driver runs. The analyzer will not notice a different sentence. Fix on a future seal: compare equal to the sealed constant. Evidence scope: schema strictness only. Do not read analyzer acceptance as a second reading of the cubin/PTX exclusion. The exclusion is the driver constant, quoted in section 4.

2. **History integrity is end-state, applied to every launch.** `prof_drv_v2.py:491-512` computes `cache_history_changed` once per shape against `cache0` outside `slots0`, then copies that result into each launch's `ok`. Per-launch snapshots are metadata and the collected raw (outputs plus new K/V), not a clone of the historic cache. Scenario that would slip through: a history row is changed and restored before the post-stop check, and no profiled output depended on it. Scenario that does not slip through: N5 leaves one history row changed and all three shape-3 launches fail (`cache_history_rows_changed` 1, rc 2). N4 advances `seq_lens` during profiling and fails all three shape-3 launches on metadata, with history rows outside the original slots also counted. No arm path that writes history and restores it was shown; the arms' loads of `seq_lens` are not that path. Fix on a future seal, only if that window matters: clone the historic rows inside each snap. Not a raw-counter acceptance hole for a stayed smash.

3. **Stale `NOT RUN-READY` comments** cited in the verdict. Fixing them changes the seal. Leave them. Follow the prereg and this review.

4. **Analyzer default JSON path.** `prof_analyze_v2.py:736` writes `OUT/verdict.json` when `--json` is omitted, and that object has no `terminal` key. The supervisor always passes `--json OUT/analysis.json` (line 529). A hand run of the analyzer can create a `verdict.json` that the joint rule rejects because `terminal` is missing. Use only the supervisor's file.

## 7. Evidence boundary

| Check | Where | Result |
|---|---|---|
| Production seal before probes and again at 19:43:52Z | `v2_2/MD5SUMS` | digest `1df6388fc73c02525f726415300c5ca5`, 61 ok, 0 bad |
| Shell refusals | scratch `probe_out/probe_results.json` `shell` | 4/4 rc 3, no Python, no sentinel OUT |
| Legacy 36 plus spread/clock/zero/tuple | same file `analyzer` | harness rc 0; focused expects true, including old-analyzer spread rc 3 versus new rc 0 |
| Schema mutations | same file `binding` | 19 author-list expectations held; extra `scope_text_only_x` rc 0 |
| Supervisor chains | same file `chains` | old end-fail splits; new end-fail, post-seal drift, and control agree as in section 2 |
| Driver 25 | `probe_out/driver_venv_results.json` | 25 pass, 0 fail, CUDA uninitialized; sealed md5s match |
| Pinned `root_tests/test_binding.py` and `test_small_repairs.py` | not executed | they write logs next to themselves. Logic was borrowed into scratch or inspected |
| Sandbox supervisor seals | deleted with the temp dir | not the production seal |
| Hardware | none | `gpu_runs` remains 0 |

Cache arithmetic and the 0.013s map-hash sample are in `probe_results.json` under `cache_estimate` and `map_hash_sample`. The hash sample is this CPU process.

This review does not add a timing gate, an A/A prerequisite, an nsys prerequisite, or a full J2 prerequisite to the raw-counter job.
