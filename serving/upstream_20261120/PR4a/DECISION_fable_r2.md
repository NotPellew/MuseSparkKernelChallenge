# PR 4a · Design call after review round 2 (Fable 5.2)

Written 2026-11-20T11:50Z (UTC), under the round cap: two FIX FIRST rounds on the H200 packet (seals
`7c9aae34…` / `e1988918…`). Read-only: I changed nothing but this file and ran no GPU, VM, `okc` or git-write
command.

Short paths (`h200/…`, `box/…`, `PR_BODY_draft.md`) are relative to `serving/upstream_20261120/PR4a/`. Paths
from the repository root start with `<repo>/`.

## Decisions

1. **T8 fix: take the reviewer's fix.** Two calls per graph at T8, so the graph reads 16 distinct experts
   (7.2 × L2). Reason: it reuses the T1 mechanism both reviews accepted and makes the row colder, where the
   alternative loosens the pre-registered 4 × L2 rule; every dependent count already follows the setting
   (MEASURED, §5).
2. **Review before the start: one narrow diff check, no full review.** Reason: the fix edits three sealed files
   by hand and none of the cost, stop, VM or secret paths, so the round-2 verdicts on all other bytes carry over
   once the diff is shown to be exactly that.
3. **Low-byte NOTE: change the wording in the PR body; no new test now.** Reason: a Hopper test can only be
   proven on the H200, where a miscalibrated bound would stop the one approved run in its first phase, and the
   decode code leaves little room for a fault confined to low bytes.
4. **The owner does not need to look.** Reason: the SGLang commit, the 120 GPU-minute cap, the price rule and
   the stop path stay as approved, and both the failure and the fix are reproduced by measurement.

## 1. The T8 fix, exactly

**Edit by hand (three sealed files):**

| File | Change |
|---|---|
| `h200/score.py:38-39` | `calls_per_graph` returns 10 for case `"1"`, 2 for case `"8"`, 1 otherwise. The keys are the case strings, not integers. |
| `h200/PREREG.md:45-50, 54-55` | Add: at T8 each graph contains two calls routed to sixteen distinct experts. Change "The T1 rotation" to "The T1 and T8 rotations". Change the replay sentence to: T1 uses 20 graph replays (ten calls each), T8 uses 100 (two calls each), T32 through T256 use 200. The "at least four times L2" rule stays as written. |
| `box/local_score_check.py` (next to line 142) | Add `assert table["8"]["calls_per_graph"] == 2`, and a static check over the eight main-grid cases: `min(t * score.calls_per_graph(case), 32) * score.EXPERT_BYTES >= 4 * 62_914_560`. |

The static check is the local proof that was missing in fix round 1: it fails on the sealed scorer at case 8
and passes on the fixed one, while the existing local checks pass on both (MEASURED, §5).

**Regenerate:** `h200/MD5SUMS`, then `box/make_seal.sh` for `box/SEALED.md5` and `box/queue.txt`, then the
documented local check run (`box/README.md:161`) for `box/local_checks.log`.

**Leave byte-identical:** `h200/bench.py`, `h200/parity.py`, `h200/run.sh`, `h200/pins.sh`; every other box
file, `box/config.sh` included; the capsule and the wheels; SGLang commit `17b7bda39c`. The
`pr4a_20261120_r1_*` result paths stay: none of them exists under `<repo>/h200/results/`, and no PR 4a row is in
`<repo>/h200/next_window/queue.txt` (MEASURED today).

**Why not the alternatives:**
- *Lower the guard to 3 × L2.* The same size of change, but it loosens the rule that answered round 1's
  WRONG-EVIDENCE finding and leaves T8 only 20 % above it.
- *More than two calls.* With the existing rotation, 3 and 4 calls give 22 and 27 distinct experts, which the
  scorer's `min(tokens × calls, 32)` equality rejects. 5 passes but adds nothing over 7.2 × L2 (MEASURED).
- *Turn the assertion into a per-shape exclusion.* Sound, but it adds a scorer state and fixtures to guard a
  hardware constant. Not for this version.

**What the T8 row means afterwards.** Still one 8-token call that reads 8 cold experts: both calls have the same
shape, time is divided by calls, and every arm replays the same two batches. An expert is re-read after 15
others (425 MB, 6.75 × L2) where it was 7 others (198 MB, 3.15 × L2). So the sealed row was probably cold
already (CLAIMED, capacity argument) and missed a deliberately conservative threshold by 10 %. One thing does
change: a T8 call now carries half a graph launch, as a T1 call carries a tenth. That is closer to serving,
where one graph holds the whole decode step. State the calls per graph for T1 and T8 in the PR's timing table.

## 2. The narrow diff check

**Who:** one agent that did not build the fix, from another vendor than the builder (the builder is GPT, so
Opus or Sonnet at high effort; the round-2 reviewer already holds the context). It checks a fixed list, about
15 minutes (CLAIMED). It is not a review round.

**Baseline:** commit `317a80537` holds the reviewed seals (MEASURED: its `box/SEALED.md5` hashes to
`e1988918…`, its `h200/MD5SUMS` to `7c9aae34…`).

**The checker reports PASS or FAIL per line, plus the two new seal md5s:**

1. `git diff 317a80537 -- serving/upstream_20261120/PR4a/h200 serving/upstream_20261120/PR4a/box` shows only
   `h200/score.py` (only `calls_per_graph`), `h200/PREREG.md` (only the T8 statements),
   `box/local_score_check.py` (only added assertions), `h200/MD5SUMS`, `box/SEALED.md5`, `box/queue.txt`,
   `box/local_checks.log`, and the already committed `box/REVIEW_harness_opus_r2.md`.
2. Against the old manifests, exactly 4 of the 36 `SEALED.md5` members differ (`box/local_score_check.py`,
   `h200/MD5SUMS`, `h200/PREREG.md`, `h200/score.py`) and exactly 2 of the 6 `MD5SUMS` members (`PREREG.md`,
   `score.py`). `md5sum -c` passes for both. `box/queue.txt` equals `box/queue.template` with the new seal.
3. In the packet's `h200/` directory,
   `python3 -B -c "import score; print({c: score.calls_per_graph(c) for c in score.CASES})"` prints 10 for
   `'1'`, 2 for `'8'` and 1 for the other seven cases.
4. A fresh `python3 -B serving/upstream_20261120/PR4a/box/local_checks.py` from the repository root exits 0
   with the two new assertions present. It includes `host_entry.sh <new seal> --check`.

**Rules for the check:**
- Anything noticed outside this list is a note for the run report, unless it meets one of the owner's four
  blocking criteria (a false or wrong-evidence verdict, the cost cap, a VM left running, a secret).
- If a line fails, the builder corrects that line and the same list runs again. That is not a third review round.

**After a pass:** T3 appends the queue row and runs `box/release.py --check <new seal>` itself (the round-2
reviewer could not: the row was not in the queue), then starts under the existing approval with its price and
spacing rules.

**Why not more, why not less:**
- *Not a full review.* Round 2 covered the whole packet and box and found one blocker. The 32 unchanged members
  were cleared in round 2.
- *Not local checks alone.* They prove the fix works, not that nothing else changed, and the round-2 verdicts
  carry over only if nothing else changed.

**Risk accepted.** With the fix, the harness reviewer estimates VALID about 55–65 %, lost to a spot stop about
20 %, INVALID about 15–25 % (CLAIMED, `box/REVIEW_harness_opus_r2.md:119-121`). What is left is the first Hopper
execution of the new tests, parity, Humming and the Nsight counts. Two desk rounds have been spent on it; only
the run resolves the rest.

## 3. The low-byte NOTE

The finding stands (MEASURED by the reviewer on CPU, `REVIEW_opus_r2.md:103-113`): decoding bytes below 0x20 as
zero stays under the bounds (max |bias| 0.021 against 0.130, max excess 1.31e-3 against 2.70e-3). So "cover
every finite nonnegative scale byte" at `PR_BODY_draft.md:30` over-claims.

**Wording (T3 edits the draft; it is not sealed).** Replace the sentence at `PR_BODY_draft.md:30-33` with:

> Hopper fixtures include every finite nonnegative scale byte of each configuration (LUT 0x00–0x7E, PRMT
> 0x08–0x7E, SC6 0x40–0x7E), and the layout inverse recovers every code and scale byte from the packed banks.
> Agreement with the FP64 oracle is an aggregate bound in which the larger scales dominate. The tests also
> cover nonuniform expert scales and norm gains, empty routes, decode widths, split jobs, chunk boundaries and
> graph replay.

At `PR_BODY_draft.md:52-53`, add T8: "The T1 graph cycles ten experts and the T8 graph sixteen over two calls,
so each graph's weights are at least four times the device L2."

**Why no test now:**
- *It cannot be proven before the run.* The kernel is sm_90a only, so a new Hopper test first executes in the
  run's tests phase, and a failure there ends the run before parity and timing (`h200/run.sh:113-126`).
- *It reopens what round 2 closed.* It changes the SGLang commit, its pins and the 169-test gate
  (`h200/run.sh:124`, `h200/PREREG.md:23`).
- *The decode code leaves little room for this fault (CLAIMED, from the source in the SGLang worktree).*
  - PRMT and SC6 decode every byte with one integer map, `byte × 16 + 0x5C00` read as a BF16 bit pattern
    (`wgs_pipeline.cuh:921-935, 970`). An error there cannot be confined to low bytes.
  - What depends on the lowest byte is the format choice. The fixtures put each format's lowest byte into every
    expert and assert the format (`muse_spark_wgs.py:353`, `test_muse_spark_wgs.py:67`).
  - The only branch specific to low bytes is the LUT line for subnormals 0x01–0x07 (`wgs_kernel.cuh:34`,
    `mt × 2^-9`), which matches the E4M3 definition.
- *A band-limited case is not a small addition (CLAIMED, from the fixture's scale arithmetic).* With only bytes
  below 0x20 in the gate/up bank, the block scales are roughly 1,700 times smaller in RMS. Gate preactivations
  fall to about 3e-4, far below SiLU's nonlinear range, and the down-projection output falls under the RMSNorm
  epsilon. The case needs its own global scales and its own bound calibration.

**If the test is wanted later:** add it together with an H200 run that executes it. The PR 4b qualification run
is the natural place. Do not add a Hopper test to the PR after this run without running it on Hopper. The commit
changes after the run anyway (`est_time` from `tests.log`, the comment notes N3 and N4): keep those changes out
of the kernel and the test logic, and name the measured commit in the PR body.

## 4. When the owner does need to look

Not now. This decision changes nothing he approved: the same SGLang commit, the same 7,200 s cap and fuse
(`box/config.sh`, `box/release.py`, `box/host_entry.sh`, `box/external_stop.sh` and `box/queue_guard.sh`
untouched), the same price rule and the same start spacing.

He needs to look if:
- the fix turns out to need sealed bytes outside §1, or a new SGLang commit before the run;
- the narrow check fails twice on the same line;
- any approval condition would change.

**Not decided here:** whether his approval covers another start if this one is consumed without a VALID result
(INVALID, or lost to a spot stop). Read that from his wording, and ask him if it does not say.

## 5. Evidence

| Claim | Status | Basis |
|---|---|---|
| H200 L2 is 62,914,560 B (60 MiB) | MEASURED | `l2_bytes` in `<repo>/h200/results/i4_control_path_v3_20261101T0720Z_jobs/bf16-i4-graph-v3_packet/07-clean-2-B/worker.json`; driver query at `<repo>/dev/research/problem_owners_2026-10-31/bf16/i4_graph_timing_v1/worker.py:222-224`; all 23 `worker.json` records in that job directory hold this one value |
| Sealed T8: 8 distinct experts, 226,492,416 B = 3.60 × L2, guard fails; the other seven main-grid cases pass | MEASURED | pure-Python replay of `h200/bench.py:68-85, 174-186`; log A |
| Fixed T8: 16 distinct experts (0, 3, 5, 10, 15, 20, 25, 30 and 1, 4, 6, 11, 16, 21, 26, 31), 452,984,832 B = 7.20 × L2; guard and scorer counts pass for all eight main-grid cases | MEASURED | log A |
| T8 with 3, 4, 5 calls gives 22, 27, 32 distinct experts; the scorer needs 24, 32, 32 | MEASURED | log A |
| The scorer follows the setting end to end | MEASURED | `box/local_score_check.py` exits 0 on a scratch copy with only the fix applied, with the same five result lines as the sealed copy; log B |
| The existing local checks cannot see the T8 failure; the static check in §1 can | MEASURED | log B: the sealed copy passes `box/local_score_check.py` and fails the static check at case 8 |
| The guard's torch calls exist in the pinned image | MEASURED | `lmsysorg/sglang@sha256:f832b5c3…`, torch 2.14.1+cu130: `get_device_properties(device=None)`, field `L2_cache_size`, dtype `float8_e4m3fn`; imported without a GPU; log C |
| `L2_cache_size` returns 62,914,560 on the box | CLAIMED | the same CUDA device property as the driver attribute; the first read by this torch build happens in the run |
| T1 keeps passing | CLAIMED | 4.50 × L2; it would fail only above a 67.5 MiB L2 (log A) |
| T128-random passes the guard | CLAIMED | it needs 9 of 32 local experts from 128 tokens × top-8 of 256, about 31 expected; the ids come from the CUDA generator, which I did not run |
| Timed calls per window at T8 are unchanged | CLAIMED | `h200/bench.py:293, 299`: 100 replays × 2 calls, was 200 × 1 |
| Outputs of two calls in one graph do not alias | CLAIMED | `runner.py:94` in the SGLang worktree allocates the output per call; T1 already relies on it with ten calls |
| As sealed, the run stops at the first warm arm | CLAIMED | `h200/run.sh:3, 132-134` with `h200/bench.py:186`; the tests and parity would finish first |

Logs, each `artifacts/output.log` under `/home/yannic/.local/state/dev-job/jobs/`:
- A: `20261120T114844-pr4a-fable-r2-routing-emulation-25c520baa236`
- B: `20261120T114209-pr4a-fable-r2-fix-dryrun-508cdd55755f`
- C: `20261120T113537-pr4a-fable-r2-torch-api-a633df5dc533`

**What I ran:** three light `dev-job` runs on CPU 6 (a torch import in the pinned image without a GPU, a scorer
dry-run on scratch copies, and the routing replay). The scratch is removed. The sealed packet is untouched:
`h200/MD5SUMS` still hashes to `7c9aae34…` and `box/SEALED.md5` to `e1988918…`.
