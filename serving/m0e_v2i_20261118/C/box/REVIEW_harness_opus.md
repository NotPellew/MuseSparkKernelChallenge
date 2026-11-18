# Pre-start harness review: m0ec1 (patch C vs frozen B), one H200

**Verdict: CLEAR TO START.** No finding in class (a) false verdict, (b) cap, (c) VM left running or (d) secret. Notes N1-N6 below do not block.

Reviewer: Opus 5.5 (Anthropic); packet author Astra (OpenAI). Read-only review, 2026-11-18 ~07:55-08:05 UTC. Rule basis: AGENTS.md team section, "Box" and "Review gates (Yannic 2026-11-13)".

## Operator values (from README.md / run.sh)

| Item | Value |
|---|---|
| SEAL | `2526663aec38e1aa33adec16b5a351a5` (md5 of `SEALED.md5`, MEASURED) |
| Absolute deadline | `deadline=$(( $(date +%s) + 3900 ))`, computed immediately before `release_batch.sh` (start attempt + 65 min). `run.sh:16` rejects any deadline more than 3900 s ahead. |
| Host body cap | `left = deadline - now - 300`, clamped to 3120 s (52 min) (`run.sh:23-24`); outer `timeout --kill-after=45s` on host.sh; container `sleep $left` |
| Stop fuse | Independent timer as in m0eb2, armed and read back before release, firing at **deadline - 300 s (pre-release epoch + 60 min)**, stop/status service bounded to **180 s** → stop attempt and STOPPED confirmation by +63 min, under 65. |
| Queue line | the single `#HOLD m0ec1-rank-prefill|58m|...` line in `queue.txt`, appended once |
| Result dirs that must be absent | `h200/results/m0ec1_20261118_batch`, `_gate`, `_measure`: **all absent** (MEASURED, `ls h200/results/m0ec1*` → none) |
| Fetch after run | `h200/results/m0ec1_20261118_measure`, then confirm STOPPED on every exit |

T3 still has to do the pre-release checks itself: a fresh eu-north1 spot quote strictly under $3/GPU-h; at least 60 min since the last start attempt (the last start in `vmctl.log` was 2026-11-18T01:42:09Z, so this holds now); and the aggregate allowance (N5).

## Identity checks (all MEASURED)

- `C/patch.diff` md5 `de5ccfdec6a0973de8ca3d1446e112b6`, `B/patch.diff` md5 `8f97133774f5acf97cd6e2a034392291`. Both match the brief and both are listed in SEALED.md5.
- `md5sum SEALED.md5` = `2526663aec38e1aa33adec16b5a351a5`. `md5sum -c --quiet SEALED.md5` from the repo root: all 32 files OK.
- `bash serving/m0e_v2i_20261118/C/box/run.sh 2526663aec38e1aa33adec16b5a351a5 --check`: rc 0, `SEALED.md5: OK`, `SLICES 11 914373632`. I read it first: it is local only and runs the md5 checks, `bash -n`, compiles the .py files, checks the patch identity and inventory and prints the slice plan, with no network and no GPU.
- Full fixture suite `local_checks.py` (dev-job, pinned to CPUs 6,7,14,15): rc 0, `FULL_FIXTURE_OK`. The planted cases give the expected results: ADVANCE baseline; KEEP_B for the +1501 B peak and for a slow candidate; INVALID for fallback, wrong leaf, wrong reference, sw_power_cap clock bits, missing ABI pointer, D2H and wrong launch order; the soak catches the planted replay.
- `release_check.py` (private queue copy): `spec OK: 1 jobs in 1 group(s): m0ec1-rank-prefill`, results directories as above.
- `queue.txt` is not in SEALED.md5. It cannot be, because it carries the seal (same as B). Its content is `seal.py`'s output, and every path in it is in SEALED.md5.

## What changed vs the B packet (diffed file by file)

Unchanged: `release_check.py`, `setup.py`, `slice_plan.py`. Name-only changes (m0eb2 → m0ec1, MOEB → MOEC, KEEP_A → KEEP_B): `host.sh`, `host_entry.sh`, `queue_guard.sh`, `request.spec`, `run.sh`. The substantive changes:

1. **Arm mapping** (`spec.py:8-10`, `:26-28`, `:54`). Raw A and C use `B/patch.diff` with BASELINE = 8f971337, and raw B uses `C/patch.diff`. `setup.py:29-36` builds every tree through `spec.patch_for` and calls `check_identity`, which `probe.py:124-125` and `score.py:37,101` repeat. The control arms are therefore frozen B in fresh trees, and the comparison is like for like.
2. **Path checks** (`spec.py:87-88`, `soak.py:48-52`, `score.py:124-125`). Now that the control is also grouped, all three arms must show the grouped path with no legacy rows and the expected padded owners. A fallback on either side gives INVALID.
3. **ABI discrimination** (`timeline.py`, signature check). The profile requires the projection names to end in `(muse_wgs::Params, const int *, const int *, float *, int)` for A and in the same list without `float *` for B. I checked this against the patches: B's kernel takes `float* partials` (`B/patch.diff:1155`) and C's does not (`C/patch.diff:1155`). The real names in the m0eb2 trace (`trace-B-16384-ops.csv`) are `void muse_wgs::grouped_projection<(bool)0|1>(muse_wgs::Params, const int *, const int *, float *, int)`, so the `endswith` match works on real nsys output. A swapped tree gives INVALID.
4. **Thresholds** (`score.py:207-209`). The code matches PREREG: the median at both R sizes is ≥ 1.05, every R block is > 1.01, every cell median is ≥ 0.97, and `peak_delta <= 0`. The A/A gate stays at log(1.03), and the numerical gates are unchanged. `decision.json` now records both patch md5s and the raw arm roles.
5. **Floors** (`timeline.py`). The floors now use the measured `sm_count`, which `score.py:36,151` requires to be 132, and the locked clock from `clock.json`. They are labelled per leaf and operation. These floors only feed the report, not the verdict.
6. **Budget**. The deadline drops from 90 to 65 min, the body cap from 70 to 52 min, the queue hold from 78 to 58 min and the guard loop from 2180 to 1620 iterations (180 s + 3240 s ≈ 57 min < 58 min). Every loop is bounded, and nothing retries or starts a second time: `host_entry.sh` uses a `set -C` started-file and `run.sh` uses `mkdir` on a fresh directory.

## Classes (a)-(d)

- **(a) Verdict.** The arms are like for like: the same image digest, fresh processes, six balanced permutations and the same stock and FP64 references. Clock gating (`check_clock`) and P4 are inherited unchanged from the B run that passed. Path and fallback checks cover both sides and both patch ABIs. The reference is frozen B, which is the right one for "advance C over B". Nothing found.
- **(b) Cap.** The fuse at +60 min plus a 180 s bounded stop ends under 65. Expected body time: m0eb2 took 01:50:02 → 02:22:13 Z, about 32 min of body for the same workload (MEASURED, `vmctl.log`). Host entry comes about 8 min after start (the `up` step), so `left` is about 51 min. That leaves about 19 min of margin. Nothing found.
- **(c) VM left running.** The stop comes from the same batch_watch auto-stop that re-arms HOLD_START, and independently from the fuse; `host.sh` cleanup runs on EXIT/TERM. The README requires STOPPED to be confirmed on every exit. Nothing found, provided T3 uses the m0eb2 procedure as the README says.
- **(d) Secrets.** The fetch is the public, unauthenticated range fetcher, and the container runs with `--network none`. The packet references no tokens. Nothing found.

## Non-blocking notes (next version)

- **N1** `timeline.py` signature check: every arm other than "A" gets C's ABI, so raw arm C (frozen B) would fail if it were ever profiled. host.sh profiles only A and B (`host.sh:111`), so this is harmless now. It would be better to key the check on `spec.patch_for(arm)`.
- **N2** `peak_delta <= 0` (`score.py:207`) is strict. If allocator noise left C equal plus a few bytes, the result would be KEEP_B. That error is conservative, and the condition is pre-registered.
- **N3** If the body hits its timeout, cleanup can reach about end-205 s, because of the 45 s kill-after plus the docker rm, rgc and rm steps. That is after the +60 min fuse, so partial results may not be fetched before the stop. It costs nothing against the cap, and the run would be INVALID anyway.
- **N4** I did not check locally that C's patch applies to 297e54fd. `setup.py:34` runs `git apply --check` early on the box, so a failure gives INVALID early and costs a few minutes, not a false verdict. (Stage 1 should already have covered it.)
- **N5** Allowance: PREREG's 13.3 min of headroom uses B's 41.68 GPU-min start-to-provider-stop figure. On B's conservative persisted-STOPPED bound (43.84), 120 - 43.84 - 65 leaves 11.2 min. 65 still fits either way. T3 should record which figure the ledger uses.
- **N6** `host.sh` still names its scratch `m0eb.*` and its container `m0eb-*`. This is cosmetic.

CLEAR TO START
