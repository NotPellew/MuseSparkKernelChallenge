# KPIP v2.1 independent release review (Grok, 2026-10-31)

Reviewer: a new session, not the KernelLab author session. No package file was edited. The source was not resealed. This review makes no hardware claim and did not initialize CUDA, run `ncu` or `nvcc`, or touch an H200, SSH, a VM, or the OKC queue.

## Verdict

Exact source under review: `dev/research/kperm3_imad_prof_2026-10-31/v2_1/MD5SUMS` md5 `919d0984acb7b91d158c203a270a137d` (21/21 entries).

Imported unchanged: v2 seal `8bbc30f131103ec40ab011d086a99000` (21/21), v1 seal `21a9ce51b80c0d70943d5ba1be244fe1` (16/16). v1 `release_review_sol.md` md5 `e0cb97084c9455cc39fe23c5d4bc669f`. Parallel `v2_raw_collector/` was not reviewed.

**(A) HOLD.** One exact 1800 s reduced counter-only first attempt is not RUN-READY for data validity. With `KPIP_REDUCED=1`, fresh `OUT`, and the two seal variables set, the collector can still refuse a complete, attributed counter bundle because eager-replay durations spread by more than 3% inside a shape cell, or because one arm's ncu SM-clock samples sit more than 2% off the job median. Those are timing qualifications on counter collection. The same attempt can also leave `verdict.json` at `RAW_COLLECTED` after the terminal line has been downgraded to `INVALID`.

**(B) No mechanism inference is permitted.** `RAW_COLLECTED` would mean only that this collector accepted a bounded, attributed counter bundle under its own rules. It does not support a speed, latency, or share claim from ncu durations, `ncu_r`, or `sep`. It does not support promotion, parking, preference, mechanism closure, mechanism absence, IMAD or pipe movement, or stage attribution. The printed `dALU`, `dFMA`, `whole-kernel-ALU-drop>=2%`, and `FEED` / `SYNC` / `MATH` / `HBM_ROOF` / `ISSUE` tags stay descriptive text. F7 and F8 labels stay prohibited. `m1_loops.py` was not run.

The shipped launcher does not force the reduced scope. `bash v2_1/run_prof_v21.sh` with the seals and a fresh `OUT`, and without `KPIP_REDUCED=1`, is a four-arm job. That job is outside the prospective reduced attempt.

## Scope checked

Prospective root run, reduced only: mandatory arms `B_rnx4w_kperm3`, `B_L5wF`, `B_L6F`; scored indices 3, 5, 11 (T16, T32, T256); 3 launches; fresh output; collection end +1600 s; finalization 200 s; whole attempt 1800 s. The three arm files are diagnostic fixtures. A result in that scope is `RAW_COLLECTED` or `INVALID`. A/A, nsys, and full J2 are not required for this collection. Warm and post-profile output, KV, path, and binary checks, and a bounded collection, are required.

`local_check.py` builds `SCORED` as `v in (0, 1)`, `b in (1, 16, 32)`, `layer in (sliding, full)` (`problems/decode_layer/local_check.py:40-42`). Index 3 is batch 16, q_len 1. Index 5 is batch 32, q_len 1. Index 11 is batch 32, q_len 8. The driver rejects a shape whose `batch * q_len` disagrees (`v2/prof_drv_v2.py:202-206`).

## Method

Read: `AGENTS.md`, `TASK.md`, `dev/research/problem_owners_2026-10-31/OWNER_AUTONOMY_20261031.md`, v1 `release_review_sol.md`, v2 `CHANGES_V2.md` and `PREREG_ADDENDUM_V2.md`, v2.1 `CHANGES_V21.md`, `v2_1/kpip_v21.py`, `v2_1/run_prof_v21.sh`, `v2/kpip_supervisor.py`, `v2/prof_drv_v2.py`, `v2/prof_analyze_v2.py`, `p4_validity.py`, and the driver/analyzer dependencies those modules call. The author receipt `dev/research/GROKBOT_answer_2026-10-31_1846_batch0771_0772_receipts_kpip_v21.md` was treated as a claim, not as evidence.

CPU runs, one `dev/gpurun` scope, no GPU lock, no global cleanup:

`OKC_NOLOCK=1 OKC_MEM=8G OKC_SKIP_STALE_LOCK_CLEANUP=1 MAX_JOBS=1`, `CUDA_VISIBLE_DEVICES` empty, `PYTHONDONTWRITEBYTECODE=1`, `PYTHONNOUSERSITE=1`, private `TMPDIR` / `TORCH_EXTENSIONS_DIR` / `CUDA_CACHE_PATH` under `release_review_v21_grok_scratch/tmp/` (gitignored, disk-backed).

| Run | UTC start | Result |
| --- | --- | --- |
| `v2/tests/test_analyze_v2.py` | 2026-10-31T18:26:34Z | `ALL 36 PASS`, rc 0 |
| `v2/tests/test_supervisor_v2.py` | 2026-10-31T18:26:35Z | `ALL 23 PASS`, rc 0 (about 115 s) |
| `v2_1/tests/test_v21.py` | 2026-10-31T18:28:30Z | `ALL 10 PASS`, rc 0 |
| `release_review_v21_grok_scratch/probes.py` | 2026-10-31T18:28:37Z | rc 0 |

`probes.py` is torch-free. It loads the sealed analyzer and supervisor, walks the real v2.1 manifest, runs `kill_tree` against one setsid double-fork sleeper that ignores `SIGTERM`, and replays the sealed analyzer on mutated fixtures. The publication probe reuses the author sandbox fakes with the end `nvidia-smi` query forced to rc 9. Raw JSON: `release_review_v21_grok_scratch/probe_results.json`.

## Findings

### 1. Blocker. Duration spread and relative ncu clock still decide `RAW_COLLECTED`

`v2/prof_analyze_v2.py:34-35` keeps `SPREAD_MAX = 0.03` and `CLOCK_TOL = 0.02`. Per shape, the three launch durations are the summed `gpu__time_duration.sum` of that call's `moe_fused` rows. If `max/min - 1 > 0.03`, the arm's `why` gains `within-cell spread` and `valid` becomes false (`:450-458`). After all arms load, any moe SM clock more than 2% from the job median clears that arm too (`:514-518`). Any invalid loaded arm sets the job to `INVALID` (`:626-633`).

`v2/PREREG_ADDENDUM_V2.md:17-23` says those durations are profiler diagnostics and that `RAW_COLLECTED` means bounded, attributed raw counters exist, with no speed claim. `:30-32` says P4 does not gate `RAW_COLLECTED`. The supervisor matches that P4 rule: rc 0, 1, or 2 is stored and does not stop the job (`v2/kpip_supervisor.py:517-524`). The analyzer then applies a stricter clock rule of its own, on ncu's `sm__cycles_elapsed.avg.per_second`, and a duration-spread rule. `v2_1/CHANGES_V21.md:33` says the imported analysis is counter-only, with no timing labels. The gate is still in the imported analyzer. v2.1 does not override it.

Scenario and proof, sealed `prof_analyze_v2.py` on `fixtures_v2.write_arm` rows (shape order 3, 5, 11, three launches, one moe row each):

| Probe | Mutation | Result |
| --- | --- | --- |
| `control_reduced` | none | rc 0, `KPIP ANALYZE RAW_COLLECTED` |
| `duration_spread_5pct_T32` | B_L6F shape-index-5 moe durations scaled by 1, 1, 1.05 | rc 3, `KPIP ANALYZE INVALID B_L6F INVALID [idx 5: within-cell spread 5.42% > 3%]` |
| `clock_plus_3pct_one_arm` | every B_L5wF moe clock × 1.03 | rc 3, `KPIP ANALYZE INVALID B_L5wF INVALID [9 results with SM clock off the job median by > 2%]` |
| `all_clocks_1_4GHz` | every moe clock set to 1.4e9 | rc 0, `RAW_COLLECTED` |

The uniform 1.4 GHz control shows the analyzer does not enforce an absolute 1830 MHz lock. The 3% split is enough to withhold the counters. Author fixtures use a 0.2% per-launch duration factor and identical clocks (`v2/tests/fixtures_v2.py:53-54`), so `test_analyze_v2.py` does not exercise either gate.

Operational impact: a single 1800 s attempt whose counters, path gate, and post-check are otherwise acceptable can end `INVALID` and cannot be retried under the root rule of one attempt. Scientific impact: duration jitter and a relative ncu clock split are treated as counter invalidity. Fix: keep printing spread and the clock min/median/max in the diagnostic section; stop appending them to `why` and stop clearing `valid`. Leave the absolute 1830/3201 readback as a root precondition outside this package.

### 2. High. A late downgrade leaves `verdict.json` at `RAW_COLLECTED`

The analyzer writes `verdict.json` inside `run()` before it returns (`v2/prof_analyze_v2.py:633-637`). The supervisor then runs the end nvidia-smi stamp (`v2/kpip_supervisor.py:537-538`). A stamp failure raises `Stop`, and `finalize` sets the terminal verdict to `INVALID` (`:542-543`, `:575-581`). Nothing rewrites `verdict.json`. The same split exists when analysis and the end stamp both succeed and the post-run seal check later downgrades the verdict (`:561-567`).

Proof: author sandbox, `KPIP_REDUCED=1`, fake ncu that completes, fake `nvidia-smi` that answers the start `name,driver_version` query and exits 9 on the end clock query. Supervisor rc 3. Last line and `VERDICT` and `job_status.json` `verdict` are `KPIP VERDICT INVALID nvidia-smi end stamp rc=9 timed_out=False`. `verdict.json` `status` is `RAW_COLLECTED`. Stdout also contains `KPIP ANALYZE RAW_COLLECTED` because `finalize` reprints `verdict.txt` (`:579-580`) before the terminal line.

Operational impact: the contract's last stdout line fails closed. A reader of `verdict.json`, or a scan that treats any `RAW_COLLECTED` line as success, will accept an attempt the supervisor rejected. Scientific impact: the counter bundle and the job verdict disagree. Fix: on every path that sets the terminal verdict to `INVALID`, rewrite `verdict.json` to that status and reason before the last log line, or publish `verdict.json` only from `finalize`.

### 3. High for this dispatch. Reduced mode is not enforced

`v2_1/run_prof_v21.sh:10` execs `python3 -I -B kpip_v21.py` and does not set `KPIP_REDUCED`. The wrapper never writes that variable. The supervisor defaults it to `"0"` and then selects `ARMS_FULL` (`v2/kpip_supervisor.py:292-294`, `:354`). `FROZEN_ENV["ARMS"]` is the four-arm string (`:37-38`). Setting `ARMS` to the three mandatory names is refused. Setting `KPIP_REDUCED=1` is allowed, because that name is not frozen. Author case C0 shows the flagged path returns `RAW_COLLECTED` on fakes and records the three mandatory arms. Case C1 shows the unflagged path includes `A_rnx4w`.

Operational impact: the exact reduced attempt happens only when the operator exports `KPIP_REDUCED=1`. The script as shipped starts a four-arm job, which adds the optional context arm and can spend the +1600 s collection window on work outside the authorized scope. A mandatory arm that then misses `MIN_ARM_S` (60 s) stops the attempt as `INVALID` (`:425-428`). Fix for this dispatch: `kpip_v21.py` or `run_prof_v21.sh` sets `KPIP_REDUCED=1`, and any other value is a v2.1 refusal before `OUT` is created.

### 4. Medium. Only the last profiled launch is numerically checked

`v2/prof_drv_v2.py:199-249` keeps one `data[i]` object per shape. That object is used for the timed pre-check, then two unchecked warm calls (`:237-239`), then three profiled `kernel_fn` calls. `kept[i] = clone_out(...)` overwrites the retained output on every launch (`:249`). The post-profile check uses that last clone, then one fresh input (`:257-266`). `reference.collect` packs the three outputs plus the new K and V rows at `new_slots(data)`, which are derived from `data["seq_lens"]` (`problems/decode_layer/reference.py:347-353`, `:575-587`). `check_implementation` compares routing, residual, attention input, and dequantized new K/V (`:640-672`).

If a call advances `seq_lens`, later calls write other cache rows and the checker never sees launches 0 and 1. If a call does not advance `seq_lens`, later calls overwrite the same rows and only the last write remains. The analyzer does not recompute any of this. It trusts `post_checks[*].profiled_ok` (`v2/prof_analyze_v2.py:321-327`). The sealed driver sets those flags only after the last-launch check and the fresh check return true, and it prints `KPIP_PROF_DONE` only after that (`prof_drv_v2.py:274-281`). The supervisor also requires that done line (`kpip_supervisor.py:456-465`).

Operational impact: a failed last check or a failed fresh check exits 2 with no done line, so the arm fails closed. Scientific impact: counters from the first two profiled launches are in the report without their own output/KV comparison. This review did not execute the checker. Fix: retain and check each profiled launch on its own input, or record that the bundle's numeric receipt covers the last launch and the fresh call only, and have the analyzer say so in `why` when that is not the intended population.

`PREPARE_LIMIT_S = 300` is a printed note (`prof_drv_v2.py:147-148`). The analyzer records the same fact as a note and does not clear `valid` (`prof_analyze_v2.py:319-320`). The supervisor's per-arm budget and the attempt alarm are the outer bound.

### 5. Medium. Profiled interpreter and loaded-binary receipt are narrower than the seal

The supervisor process is `python3 -I -B` (`v2_1/run_prof_v21.sh:10`). The profiled child is `py -u -B prof_drv_v2.py` with no `-I` (`v2/kpip_supervisor.py:445-448`). Its environment is the parent environment plus `KPIP_FLUSH_MB` and `PYTHONDONTWRITEBYTECODE`. A user site or `sitecustomize` can run inside the process that imports the arms and torch.

`loaded_exts()` records `.so` modules whose path contains `torch_extensions` or `np2rrw`, or whose basename contains `okc` (`prof_drv_v2.py:56-62`). `exts_pre` is taken after prepare and before the marker JIT (`:175`, `:236`). A Triton cache file under a path that misses that filter is absent from both receipts, so `exts_post != exts_pre` does not see it. The analyzer requires a non-empty receipt and equality (`prof_analyze_v2.py:317-318`). It does not pin `ext_main` sha256 to a preimage. The sealed object is the arm source (`PINS` at `prof_drv_v2.py:43-44` and the manifest md5 check at `:309-310`). The built `.so` is a product of that source on the machine that runs prepare.

Operational impact: an injected import or an unlisted `.so` can change the profiled process while the source seals still match. Extra kernels whose demangled names miss `moe_fused` and `klprof_mark` are rejected as foreign (`prof_analyze_v2.py:361-364`). Fix: launch the child with `-I`, and include every newly loaded `.so` in the receipt, including the marker cache file.

### 6. Medium. A required ALU or FMA count of zero is accepted

`v2/CHANGES_V2.md` F3 says duration, clock, and instruction counts must be `> 0`. `domain_ok` requires `> 0` for duration, `sm__cycles_elapsed.avg.per_second`, `smsp__inst_executed.sum`, `sm__cycles_elapsed.avg`, grid, and block (`prof_analyze_v2.py:147-155`). ALU and FMA are required (`kpip_supervisor.py:59-64`) and then fall through to `v >= 0`. Blank ALU/FMA still fails. Proof: `zero_alu` set every B_L6F moe `smsp__inst_executed_pipe_alu.sum` to `0` and the sealed analyzer returned `KPIP ANALYZE RAW_COLLECTED`.

Operational impact: a dropped counter printed as `0` passes the domain gate. Scientific impact: the changelog overstates the check. A true zero ALU-pipe count remains a legal measurement, so the fix is to make the code and the changelog name the same set. This review does not ask for a new timing gate.

### 7. Low residuals, reproduced as closed or as too small to burn the attempt

Containment of the specified escapee. `kill_tree` walks `/proc` from the subreaper, sends `SIGTERM`, waits 5 s, then up to 20 `SIGKILL` rounds (`kpip_supervisor.py:156-183`). It returns the killed pid list without a last assertion that `descendants()` is empty. Independent probe: `set_subreaper()` true; one setsid double-fork child ignored `SIGTERM` and slept; `kill_tree` took 5.124 s, killed that pid, `alive_after` false, no live descendants left. Author `F1j` also passed. An uninterruptible (D-state) descendant is not covered by this CPU sleeper. The addendum already says a cgroup around the supervisor is the outer bound if the supervisor itself is killed (`PREREG_ADDENDUM_V2.md:39-41`).

Deadline origin. `T0 = time.monotonic()` is line 74, at import of `kpip_supervisor.py`. `signal.alarm(int(DEADLINE_S))` is line 289, the first act of `main`. v2.1 imports the module, hashes its manifest, checks `V2_EXPECT`, assigns `DEADLINE_S = 1800` and `FROZEN_ENV["DEADLINE_S"] = "1800"`, then calls `main` (`v2_1/kpip_v21.py:72-93`). Probe: no drift against `V2_EXPECT` before that assignment; collection end `1800 - 30 - 120 - 20 - 2*15 = 1600`; finalization 200 s; `main` has no local `DEADLINE_S` assignment; alarm calls are lines 289 and 550. The real 21-entry manifest hashed in 0.004 s. `finalize` sets `FINALIZING`, ignores TERM/INT/HUP, and calls `alarm(0)` (`kpip_supervisor.py:547-550`) before the post-run hash. That hash is the same size as the 0.004 s walk. `CHANGES_V21.md:10` attributes the alarm to import time. The monotonic budget starts at import. The alarm starts at `main`. The gap measured here is the pre-main hash.

`OUT` is created at `kpip_supervisor.py:299`, before the frozen-env, subreaper, and seal checks inside `main`. v2.1 refusals (bad or missing seals, constant drift) return before `k.main()` and do not create `OUT` (`kpip_v21.py:38-41`, `:75-86`). A missing `ncu` or `nvidia-smi`, or a frozen override, still consumes the fresh directory and returns `INVALID`.

Author `F1k` patches `DEADLINE_S` downward so the arm budget is under 70 s. It does not arm an 1800 s `SIGALRM`. The v2.1 constant probe above is the check that the wrapper's 1800 s value is what `main` reads.

## Former F1–F8

| ID | State in this package | Evidence |
| --- | --- | --- |
| F1 cap and descendants | Closed for the specified CPU escapee and for the 1800/1600 split. Low residual: no empty-tree assert after the KILL rounds; finalize disarms the alarm; D-state not tested. | Probe containment; `kpip_supervisor.py:156-230`, `:289`, `:346`, `:547-553`; seal hash 0.004 s |
| F2 child failure to the terminal line | Closed. rc, timeout, `==ERROR==`, done line, report file, and export bytes are gated. Analyzer rc and last line must agree. | `kpip_supervisor.py:337-344`, `:456-500`, `:531-540`; author F1a–F1i and F2a passed. Open side is finding 2: `verdict.json` can stay `RAW_COLLECTED` |
| F3 units and domains | Closed on synthetic rows for unknown units, NaN, blanks, ragged rows, and non-numeric marker grids (fail closed). Open: ALU/FMA zero (finding 6). Live `ncu --page raw` schema was not executed. | Author F3a–F3k and R1 passed. Probes `ids_1_based` and `marker_grid_tuple` return `INVALID` (`IDs not contiguous 0..n-1`; marker grid `None`). `num()` is `prof_analyze_v2.py:97-105` |
| F4 foreign and duplicate rows | Closed in the sealed analyzer. Duplicate IDs and non-contiguous IDs raise. A non-canonical kernel name is a `why` entry. Source blocks that are not 1:1 with raw rows drop PC attribution and leave counters eligible. | `prof_analyze_v2.py:183-186`, `:361-364`, `:404-414`. Author F4 cases passed inside the 36. Details export is presence-only (`kpip_supervisor.py:468-484`); the analyzer does not read it |
| F5 profiled output / KV / path | Path gate is fail-closed before profiling for the three non-A arms (`prof_drv_v2.py:178-197`). Post-check exists and is required by the analyzer. It covers the last profiled output and one fresh call (finding 4). Not executed on the real arms in this review | Driver exits 5 / 2 without `KPIP_PROF_DONE` |
| F6 seals | Closed for the sealed file bytes, before import and after this review's CPU work. v2.1 hashes every manifest entry before `k.main()`. The supervisor rechecks v1 and v2 after collection and at finalize. Open: child is not `-I`; the built `.so` has no preimage pin (finding 5) | Finding pins below. Author F6a–F6f and v2.1 C2–C9 passed on fakes. C9's sandbox manifest is four lines, not the canonical 21-line file |
| F7 duration as latency | Labels `PROMOTE_TO_TIMED_AB`, `PARK`, `UNRESOLVED` are absent from the probe outputs (`has_promote` false) and from the control text. The spread and relative-clock gates are an F7 residue and are finding 1. `ncu_r` and `sep` are still printed (`prof_analyze_v2.py:529-575`) | Blocker |
| F8 mechanism closure | `MECHANISM_ABSENT` and `preferred` are absent from the probe outputs. `dALU_le_minus_2pct` and headroom tags are still printed (`:561-620`). They are not a permitted conclusion. Missing metrics are not zero-filled (`kpip_supervisor.py:400-407`, analyzer `:345-347`) | Prohibited |

P4 remains a recorded diagnostic. Absolute SM clock level is not an analyzer gate (probe `all_clocks_1_4GHz`). The root 1830/3201 readback is outside this package.

## Author CPU fakes versus this proof

`test_analyze_v2.py`, `test_supervisor_v2.py`, and `test_v21.py` drive fake `ncu`, fake `nvidia-smi`, and fake `python`. They do not import torch, do not call `prof_drv_v2.main`, and do not run the 1800 s alarm. Passing them shows the stubbed control flow the author wrote. It does not show a live gh100 raw page, a real suffix-query line, or a real prepare/check.

`test_v21.sandbox()` writes a four-entry `v2_1/MD5SUMS` (`kpip_v21.py`, `run_prof_v21.sh`, `../v2/MD5SUMS`, `../MD5SUMS`). Case C5 in this run reported that sandbox manifest md5 as `af61a0231a79d67d9be4d5ad1bf8fa8d`. That is not `919d0984acb7b91d158c203a270a137d`. The canonical walk in `probes.py` hashed all 21 v2.1 entries against the sealed manifest.

The fake metric query prints `name Counter ns|inst fake`. The parser accepts any line with at least three fields and `__` in the first (`kpip_supervisor.py:394-397`). That stub does not prove `ncu --query-metrics-mode suffix --chip gh100`.

## Pins

Recomputed after the suites and probes, 2026-10-31T18:32:41Z. No mismatches. Source manifests were not rewritten.

| Object | md5 |
| --- | --- |
| `v2_1/MD5SUMS` (source seal) | `919d0984acb7b91d158c203a270a137d` |
| `v2/MD5SUMS` | `8bbc30f131103ec40ab011d086a99000` |
| `MD5SUMS` (v1) | `21a9ce51b80c0d70943d5ba1be244fe1` |
| `release_review_sol.md` | `e0cb97084c9455cc39fe23c5d4bc669f` |
| `v2_1/kpip_v21.py` | `cab8b7579f82f15bb7d02a927f0f3db8` |
| `v2/kpip_supervisor.py` | `b4ea7dc10aebf22e3f334155854f7a4c` |
| `v2/prof_analyze_v2.py` | `9579401b040f9b23ea4a85333d4c3035` |
| `v2/prof_drv_v2.py` | `3b8a45699e3d4fe565d86677a8e59486` |

v2.1's 21 entries include the four v2.1 files, the v2 supervisor/driver/analyzer/launcher/addendum, v2's own `MD5SUMS`, the v1 manifest, PREREG, `p4_validity.py`, the four arms, and `problems/decode_layer/{local_check,reference,checks,nvfp4}.py`. v2's manifest additionally pins `CHANGES_V2.md`, the v2 tests, `fixtures_v2.py`, and `m1_loops.py`. Those were matched by walking `v2/MD5SUMS` (21/21). A tampered `m1_loops.py` fails the supervisor's v2 walk after `OUT` exists; the wrapper's direct list does not name that file.

## Coverage limits

No GPU, no `ncu`, no torch import, no arm execution, no numeric proof of the three fixtures. Live raw ID origin, live `launch__grid_size` shape, and live suffix-query text are unproven; the synthetic 1-based ID file and the synthetic `"(301, 1, 1)"` metric both fail closed. Details-page contents are unchecked beyond non-empty size. D-state descendants and a respawning child were not constructed. This review did not rerun a long fuzz. Author sandbox copies of the arm sources stayed under the private `TMPDIR` and were removed by those tests.

## Verdict, repeated

Source seal `919d0984acb7b91d158c203a270a137d`. **(A) HOLD.** **(B) No mechanism inference is permitted.** No hardware claim.
