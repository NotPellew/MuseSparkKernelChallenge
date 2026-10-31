# Review: K=30 v4 rerun harness (window D), 2026-10-31

Scope (read-only): `dev/research/skew_ratetest_prereg_2026-10-31_v4.md`, `dev/research/kl_skew_ratetest_v4.py`,
`dev/research/windowC_results_2026-10-31/k30v4_harness.diff`, `h200/spec/windowC/skew10_rr.py`,
`h200/spec/windowC/test_skew10_rr_run.py`, `h200/spec/windowC/s10skew_k30v4_job.sh` (vs `s10skew_k30_job.sh`),
`h200/batches/windowD_k30v4_DATE.spec`, the `#HOLD wd-s10-skew-k30v4` queue line, `h200/replica_core.py`,
`problems/decode_layer/stack/stack10/skew10.py`, and window C's `h200/results/s10_skew_k30/{run,compare,scorer}.log` + `pt/`.

md5 checked on disk: prereg `0ec461cf`, scorer v4 `4b3b46ec`, `v_aa_s9on.py` `dcc59e65`, `cand_stack10.py`
`1c7a451e` — all four job pins match; `h200/spec/windowC/MD5SUMS`, `stack10/MD5SUMS`, `stack10/MD5SUMS_skew` all
verify (rc 0). The v4 scorer differs from v3 (`cf72aa22`) exactly as the prereg says: docstring, `import re`, the
G1/G2 helpers, the two required-arg options (one line), two call sites — the T1/T2/T4 code is byte-identical.

**No BLOCKER was found: I could not construct a scenario in which this job emits a wrong PASS or a wrong FAIL.**
Everything below is either an operational defect that can cost the one run's *diagnostics*, or a test/reporting gap.

---

## SHOULD-FIX

### S1. The driver's default timeout (45 min) equals the whole queue budget, so a hang yields no verdict at all

`h200/spec/windowC/s10skew_k30v4_job.sh:64`
`timeout ${S10K30_TIMEOUT:-2700} python3 -u $DR ...`
vs the queue line `#HOLD wd-s10-skew-k30v4|45m|x|...` and `h200/next_window_flush.sh:32` (`--timeout "$tmo"`
covers the entire `bash -lc`, i.e. setup + `warm_build` + driver + compare + scorer).

Failure scenario: the scored phase stalls (a side's prepare or a case hanging). The worker kills the job at 45 min
*before* the script reaches its own `run TIMEOUT` branch (line 67) and the verdict line (line 81). The run is spent
with no `S10SKEWK30V4 VERDICT` line, no compare.log and no scorer.log — strictly worse than INVALID, which at least
is the pre-registered outcome.

Fix: default to `S10K30_TIMEOUT=1800` (the warm-up is capped at 1200 s inside the driver, so 1800 still covers it),
or put `S10K30_TIMEOUT=1800` in the queue line's COMMAND prefix. This leaves ≥10 min of the 45 for setup/compare/
scorer and lets the script print the verdict and keep the logs.

### S2. The driver's `SCORER` still points at v3, so `--selftest` and the stub test never exercise the v4 gates

`h200/spec/windowC/skew10_rr.py:57` (`SCORER = REPO / "dev/research/kl_skew_ratetest_v3.py"`), used at
`skew10_rr.py:495` (the selftest's `scorer()`) and `test_skew10_rr_run.py:102`.

Failure scenario: this is the same class of mistake that spoiled window C — a check that exists but does not check
what it claims. The selftest block "window C's case (s10on on the no-RR path): compare INVALID (3) by the path gate"
(`skew10_rr.py:546-556`) computes `rcs, line = scorer(o)` but asserts only on `line2` (the *compare* verdict); the v3
scorer it actually runs says `RATETEST PASS` on that no-RR data. So no in-file CPU test ever runs the v4 scorer; the
selftest's G2 check is only a static regex over this file's own print templates (`:616-622`), not the scorer's parser.
Only the job script's `S10K30_TEST` path exercises v4 (and it does work — see "verified" below). A future edit that
breaks the scorer call wiring would not be caught by `--selftest`. Second-order: pointing `SCORER` at v4 without
adding `--runlog`/`--warmup-log` makes both tests fail on argparse (`--runlog`/`--warmup-log` are `required=True`).

Fix: set `SCORER` to `dev/research/kl_skew_ratetest_v4.py`; have `fake_run` also write `out/run.log` with the same
`[skewrr] <side>: loaded` lines it already prints when `quiet=False` (`skew10_rr.py:435-438`) — it already writes
`warmup.log`; pass `--runlog`/`--warmup-log` in `selftest.scorer` and in `test_skew10_rr_run.py:102`; and assert
`rcs == 3` for the no-RR case so the v4 G1 path is actually exercised.

### S3. The warm-up's effectiveness across processes is assumed, not checked, before the scored process runs

`h200/spec/windowC/skew10_rr.py:181-229` (`warm_up`/`warm_only`), call site `:244`; job step at `s10skew_k30v4_job.sh:62-64`.

Failure scenario: the cost that sank window C (209 s moe-vs-Marlin check + 21 s Marlin bank load on the cold box)
is not persisted across processes, e.g. it is GPU-side autotune/JIT rather than a disk cache in
`TORCH_EXTENSIONS_DIR`/`~/.triton`. The warm-up child then succeeds, prints 8 `[warmup] OK` lines (G3 clean), and the
*scored* s10on prepare again exceeds 150 s → G2 INVALID → the single GO'd run is spent with no verdict. The failure
mode is safe (INVALID, never a wrong verdict), which is exactly what G2 is for; the problem is only that it is
discovered after the scored process.

Evidence it will work (so: low residual risk, not a defect): window B was a *different process* on a box whose cache
had been warmed by unrelated earlier jobs, and its s10on prepared in 8.0 s with the correct path
(`h200/results/s10_skew/cases_run.log:8-42`), against 231.8 s and the wrong path cold in window C
(`h200/results/s10_skew_k30/run.log:8-35`). That makes the 200 s cost a box/cache-level cost, not a per-process one.
Also, the skipped RR/O1 checks are not the expensive part: the warm-up child executes builds, pr check and moe check
before the deadlines bite, and sides 2-8 in the same child run the RR/O1 checks, so those kernels are warmed too.

Fix (job-level, does not touch the scored process, the statistics or the prereg): run the warm-up child a second
time into the same log (or `warmup2.log`) and abort with a clear message if the second child still reports a side
prepare ≥ ~120 s. Warm: costs ~10 s. Cold: saves the run and tells Yannic why. Simpler alternative: grep the
`prepare N s` value out of `warmup.log` and echo it next to the verdict line in the job log.

---

## NIT

### N1. G2 attribution can name a healthy side when a side fails to load

`dev/research/kl_skew_ratetest_v4.py:57-64` attributes every pending deadline line to the *next* side that prints
`[skewrr] <side>: loaded`. `h200/spec/windowC/skew10_rr.py:280` prints `LOAD/PREPARE FAILED` (no `: loaded`) for a
side whose prepare raised. If side k prints a deadline line and then raises, the line is attributed to side k+1, and
the report reads "k+1: prepare degraded" next to "k: no loaded line". Verdict is still INVALID (correct), but the
post-mortem blames the wrong side.

Fix: attribute to the nearest following `[skewrr] <side>:` line of any kind (change the regex to
`^\[skewrr\] (\S+):` and treat `loaded` as the success marker), or have the harness print
`[skewrr] <side>: failed` on a load failure.

### N2. Compare gates eager calls only; the scorer also gates graph calls

`h200/spec/windowC/skew10_rr.py:361-365` checks `d["eager"]` only; `dev/research/kl_skew_ratetest_v4.py:45` also
folds in graph records that carry `o1`/`rr`. If a graph record ever went off-path, compare would print
`SKEWRR COMPARE OK` while the scorer prints `RATETEST INVALID`; the job's verdict is still INVALID (rc 3 wins), but
the two logs disagree and the compare line is the one a human reads first.

Verified there is no such divergence in the existing data: in window C's `pt/` the graph records of s10on/s10off/
s10def have exactly the same `(o1, rr)` as their eager calls (2 graph calls vs 30 eager, same tuple), so this cannot
fire on a healthy rerun. Fix: apply the same predicate to `d["graph"]` so compare and scorer agree.

### N3. The fail-fast path check is the prepare-time predicate only

`h200/spec/windowC/skew10_rr.py:71-81` (and the call at `:282`) uses `mod._np_o1_static(st, T)`, while the recorded
`o1` is the per-call `_np_o1_use`, which additionally requires no FA3 gate, glue v1, and an fp32 contiguous stream
(`problems/decode_layer/stack/repro/s10_o1on.py:15203-15209`). A side can therefore pass the fail-fast and still be
off-path in the data; compare/scorer then catch it as INVALID. Cost: a wasted run, never a wrong verdict. The `rr`
side is authoritative (`state["np_rr_last"]` is the runtime branch result,
`s10_o1on.py:15440-15484`), and the O1/O1-extras mismatch raises rather than silently falling back
(`s10_o1on.py:15453-15455`), so the recorded path cannot be spoofed by a stale state flag. Empirically the case-level
path is stable (window C: `o1=True` in all 30 S8 calls for s10def/s9on/s8d/s9onB, `False` at T=9/16 for all of them).

### N4. `load_path_problems` is called outside the try in `phase_run`

`h200/spec/windowC/skew10_rr.py:282` — the warm-up child wraps the same call inside its try (`:219-227`), the scored
process does not. A module without `_np_o1_static` (or a predicate that raises) kills the driver with a traceback
(rc 1 → `[ $rr -ne 0 ]` → INVALID) instead of recording a per-side load failure and writing the error stubs, so
compare.log then shows a plain INVALID with no per-side reason. Fail-safe, worse diagnostics. Fix: move the call
inside the existing try.

### N5. G2 is really "first prepare < 150 s"; a 150-170 s prepare is flagged though its path is fine

`dev/research/kl_skew_ratetest_v4.py:41`; the RR and O1 self-checks are skipped only after `NP_CHECK_S = 170 s`
(`s10_o1on.py:14749-14755`), but `[np2] v18 skipped at` prints at `NP2_V18_S = 150 s`
(`s10_o1on.py:13578-13579`, called with the prepare start at `:14771`). A first prepare landing in 150-170 s
therefore invalidates a side whose RR/O1 checks *did* run, under the message "prepare degraded". This is the
pre-registered rule (conservative, INVALID not FAIL), so nothing to change now — but a reader of the report should
read that message as "prepare > 150 s", not necessarily "off the designed path".

Coverage is otherwise complete: every skip of the RR/O1 checks implies elapsed > 170 s > 150 s, so the v18 line is
always printed when the path *can* be wrong (`[np1b] bf16_proj skipped at` also prints only past `NP_BFP_S`, and
`moe check stopped at ... (prepare deadline)` past `NP_CHECK_END_S = 235 s`). One degradation prints no token at all
— the Marlin bank is not built when `_np_left(NP_BANK_S) <= 0` (`s10_o1on.py:14714`), which silently skips the moe
check without a deadline line — but it does not change the RR/O1 path, so G1 remains authoritative for that.

### N6. The driver's own header still describes prereg v3 / scorer v3

`h200/spec/windowC/skew10_rr.py:2-5` ("Pre-registration v3 ... Scorer v3 ... cf72aa22") and `:27`. The job pins and
the queue-line provenance print are correct, but the file a human opens after the run claims it took v3 data. Fix:
update the docstring (or print a `[skewrr] prereg v4 scorer v4` line at start, which would also land in run.log).

### N7. The warm-up's shortfall is not fatal in the driver

`h200/spec/windowC/skew10_rr.py:198-203`: if the child exits 0 with fewer than `len(args.sides)` `OK` lines, the
driver only prints a summary and proceeds to measure; the scorer's G3 then turns it into INVALID after the GPU time
is spent. Impossible with today's child (`warm_only` returns 0 only when `fails == 0`), so hardening only:
`return 0 if n_ok == len(args.sides) else 3`.

---

## Verified (ran or read)

Ran on CPU (no GPU):
- `.venv-judge/bin/python -I h200/spec/windowC/skew10_rr.py --selftest` → `SELFTEST OK` (all 30 assertions), including
  the window-C no-RR reproduction via compare and the warm-up stub-runner cases (rc 0, rc 3, timeout).
- The full job chain: `S10K30_TEST=1 S10K30_FAKE=0.05,0.05 S10K30_OUT=/tmp/... bash h200/spec/windowC/s10skew_k30v4_job.sh 20261031`
  → `S10SKEWK30V4 VERDICT PASS`, rc 0; the v4 scorer really is invoked with `--runlog/--warmup-log`; G3 accepted the
  fake `warmup.log`; G2 accepted the fake run.log; exit-code mapping (0/1/3/9) behaved.
- v4 scorer against the **real window C data** (`h200/results/s10_skew_k30/pt` + `run.log`, warm-up log faked all-OK):
  `RATETEST INVALID (7 problems)` = s10on G2 (`[np2] v18 skipped at 232s (deadline 150s)`) + s10on G1 in all 6 cases
  (`n_fast=0 n_fallback=32`), and **no other side flagged**. This reproduces the prereg's smoke-test claim and proves
  the G2 attribution and G1 parsing work on the real log/record formats, with no false positives from the healthy
  sides' `[np1b]`, `[path]`, `[gld]` lines.
- Regex audit on the real run log: exactly 8 `^\[skewrr\] (\S+): loaded` matches (one per side) and exactly 1 deadline
  line; the driver's other messages (`all sides loaded:`, `S8   : 30 rounds`, the new `warm-up done`/`WARM-UP FAILED`
  lines, and the fail-fast `WRONG PATH after prepare` text) do **not** match either regex.
- `warm_only()` executed on CPU under a stub `replica_core`: 8 `[warmup] OK <side>` lines and rc 0; a side that raises
  → `[warmup] FAILED` + rc 3; a module without `_np_o1_static` → rc 3 (so a broken side cannot slip through the child).
- The realised schedule is **byte-identical to window C's** (`schedule.json` rounds equal for seed 20261031, same 8
  sides in the same order) — the rerun really is the same interleaved schedule.
- `bash h200/release_batch.sh h200/batches/windowD_k30v4_DATE.spec --check` → `spec OK: 1 jobs in 1 group(s)`.
- All md5 pins + the three `MD5SUMS` files verify.

Read and reasoned (no GPU):
- GPU memory: window C's scored process held 8 resident sides at 51.0 GiB allocated / 85.3 GiB free
  (`run.log:271`). The warm-up child and the parent never overlap: `phase_run` calls `warm_up` before `import torch`
  (`skew10_rr.py:244-246`), `skew10.py` imports no torch at module level, and `subprocess.run` waits for the child to
  exit, so peak residency is one set of 8 sides at a time — comfortably inside 139.8 GiB.
- The path expectations in G1 match what healthy data actually recorded: at S8, `o1=True` for s10def/s9on/s8d/s9onB
  and `False` for s10off/s9off/s8doff; at S9/U9/S16/U16/S16F `o1=False` everywhere; `rr=True` for all sides except the
  broken window-C s10on. Graph records mirror eager for the three graph sides. So a healthy rerun should clear G1.
- Housekeeping: the empty-`$OUT` guard, the `run_rc/compare_rc/scorer_rc` mapping (3/9 dominate 1/0, so a crash can
  never read as FAIL), the `^SKEWRR COMPARE`/`^RATETEST` result-line guards, and the `md5sum` provenance line are all
  correct; `warm_build` failure is a setup failure before any data, and it leaves `$OUT` empty so a retry with the same
  `S10K30_OUT` is allowed.

## UNVERIFIED

- Anything on the H200: the real post-warm-up prepare times (S3), the warm-up child's wall clock/GPU footprint on the
  day, and `warm_only` on the real side files. My `warm_only` CPU test uses a stub.
- `h200/spec/windowC/test_skew10_rr_run.py` — needs a CUDA device, so per the instructions I did not run it. Read
  only: its new `no_warm`/`warm_only` namespace fields and `BAD_RR` fail-fast block are consistent with the driver.
- Whether `warm_build.py` fits inside its `timeout 900` on the day (no local record of its duration), and the actual
  wall clock of the box's setup block (ext_cache installs). My budget estimate (≈15-25 min of the 45) is arithmetic
  from window C's log, not a measurement.
- The box's `python3` being the interpreter with torch 2.14.1+cu130 — inferred, not re-checked: window C ran the same
  `python3 $DR/$SC` commands successfully (`h200/results/s10_skew_k30/scorer.log`). Note the prereg spells the scorer
  invocation as `.venv-judge/bin/python`; the job uses `python3`. That mismatch is pre-existing and worked in window C,
  but if the box image changes, the scorer exits non-zero and the job reads it as INVALID (rc 9), not FAIL.
- That `h200/results/s10_skew/cases/pt` still exists on the box for `--ref-info` (it did in window C); the comparison is
  descriptive only.

VERDICT: NEEDS FIX
