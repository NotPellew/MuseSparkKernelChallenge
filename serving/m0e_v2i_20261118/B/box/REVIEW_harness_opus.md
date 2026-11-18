# Harness review: v2i B one-H200 measurement batch (Opus 5.5)

**Verdict: CLEAR TO START**, if T3 meets the operator preconditions in section 1. These are already in the README; they are not packet defects.

- Reviewer: Opus 5.5 (Anthropic). Builder: Astra (OpenAI), so the reviewer is from a different vendor.
- Written 2026-11-18T01:29Z. This was a read-only review: no VM, ssh, okc or git commands were run.
- Rule applied: AGENTS.md "Review gates" (Yannic 2026-11-13). A finding blocks only for (a) a false verdict, (b) the cost cap, (c) a VM left running, or (d) a secret.
- Blocking findings: **none**.

## 0. Identity checks (MEASURED, this session)

| Item | Expected | Observed |
|---|---|---|
| `md5sum B/box/SEALED.md5` | bbfa2a9accfe7af5776f0ead19497d2c | bbfa2a9accfe7af5776f0ead19497d2c |
| `B/patch.diff` | 8f97133774f5acf97cd6e2a034392291 | 8f97133774f5acf97cd6e2a034392291 |
| `patch.diff` (A, `spec.BASELINE`) | fcaab758fcb8a0f8a6a2bd56aabc2bee | fcaab758fcb8a0f8a6a2bd56aabc2bee |
| Seal digest in the queue.txt HOLD line | bbfa2a9a… | `queue_guard.sh bbfa2a9accfe7af5776f0ead19497d2c` |
| `bash run.sh bbfa2a9a… --check` | rc 0 | rc 0. All 32 manifest entries OK; `SLICES 11 914373632` (matches the README byte count) |
| Full CPU fixture `local_checks.py` (dev-job, CPUs 6,7,14,15, nice 19, ionice idle) | FULL_FIXTURE_OK | rc 0, FULL_FIXTURE_OK. All 16 planted outcomes match `local_checks.log` (ADVANCE; INVALID for path, leaf, ref, timing, peak, nonfinite, soak count, clock, D2H and launch order; KEEP_A for FP64 pooled, FP64 row, speed and the soak replay plant) |
| Stale result dirs `h200/results/m0eb2_20261118*` locally | absent | absent |
| Box dir after the fixture | 24 files, no debris | 24 files |

`run.sh --check` is local-only. It runs md5sum, `bash -n`, `compile()`, the patch inventory and `slice_plan.py -`, which reads a local JSON (run.sh:6-14, local_checks.py:245-254). It touches no VM, network or GPU.

## 1. Operator preconditions (T3; required, not packet defects)

1. **Arm the external stop fuse before `release_batch.sh`, at the computed `deadline` or earlier.** The packet bounds its own body (see 2b), but it ships no fuse. The only VM stop inside the flow is `batch_watch.sh`, and that runs only after the job ends and the fetch finishes. Its rsync can take up to 3 × 600 s per dir on a bad network (batch_watch.sh:86-106). Two other paths also exit without a stop: `release_batch.sh:136` ("no #QUEUED id … stop the VM yourself") and a killed watcher. The fuse is the only thing that holds 90 GPU-min on those paths. Suggestion: fire it at about T0+88 min so the stop itself completes before 90.
2. Compute `deadline` immediately before `release_batch.sh`, as the README shows. The check in run.sh:16 accepts any deadline up to now+5400 s, so a deadline computed late would push the body past the start-relative cap.
3. Price strictly under $3/GPU-h, at least one hour since the last start attempt, Yannic's GO for this start, and the remaining aggregate budget. These gates are not checked here.

## 2. Gate-by-gate

### (a) False decision verdict: no blocker
- **Like for like.** Every arm runs as a fresh process on its own tree and extension cache (host.sh:80, 98-102). The six blocks are a balanced Latin order (spec.py:15), and the scorer requires exactly that order (score.py:160-162). The decisive time is the median replay wall time (score.py:89). The ratio is the geometric mean of A and C over B (score.py:184). The A/A gate is median |log A/C| ≤ log 1.03 on every cell (score.py:208-209). The R blocks must exceed 1.03, the medians must reach 1.20 / 1.10, and every cell must be at least 0.97 (score.py:212-214). All of this matches PREREG §Gate.
- **Clocks.** The target is the highest step ≤ 1320 MHz at the top memory step, chosen from the enumerated list (host.sh:37-50), and the scorer re-derives it (score.py:150-153). Every timed and profiled cell has its own 100 ms CSV. The scorer re-reads each raw CSV with `p4_validity.verdict`: at least 10 busy samples, SM and memory clocks constant (min == max), no slowdown bits. It also requires `sm_min, mem_min == locked` and that the probe's self-report matches the raw file (score.py:72-79, probe.py:239-244, 222-230).
- **Path and fallback.** B must show `grouped_rows == [T]*leaf_count`, no legacy rows, and owner tiles only on leaf 0, matching the 64-padded expert order (spec.py:69-92). A and C must show exactly the 384-row legacy chunks. The trace processes re-derive the kernel inventory from the nsys SQLite: gather/up/down/finalize × leaves, two projection variants, no D2H for B, and D2H present for A (timeline.py:56-79). The soak checks the B capture path and the synced paths of all three arms (score.py:117-131, soak.py:50, 166).
- **References.** The inputs, the stock output, the FP64 oracle and the warm-A reference are pinned by md5 per cell. Every report must match the stock fingerprints and warm-A's ref and denominators (score.py:42-65). The FP64 oracle is the independent `m0_box.ref_reference` (stock-first scale, BF16 output, m0_box.py:783), run on 128 sampled routed rows. Its per-row sums are reconciled with the pooled totals at 1e-12 (score.py:51-56).
- **Numerics.** The bounds in score.py:190-203 match PREREG: B ≤ 1.25× the worse of A and C on pooled stock error, ≤ 1.5× on max row error, B−warm-A ≤ 2.5× the larger of A/C's stock error and the A/A floor, and FP64 pooled ≤ 1.25× A. Per row, 1.25² is applied to squared norms. A zero FP64 denominator requires a zero numerator. Nonfinite outputs and non-zero rows where the reference is zero are INVALID (score.py:28, 67). Soak misses force KEEP_A; incomplete counters force INVALID (score.py:118-144).
- **Fail-closed.** Every probe and soak runs under `set -e` (host.sh:3), so any crash gives no decision.json and INVALID (run.sh:27-31). The scorer's exceptions also map to INVALID with exit 3 (score.py:223-229).

### (b) Cost cap: no blocker in the packet (fuse precondition in §1)
- Body: `left = deadline − now − 300`, clipped to 4200 s (70 min). `timeout --signal=TERM --kill-after=45s` covers the whole host.sh process group (run.sh:22-26). Every inner step is bounded: fetch 360 s, docker pull 420 s, soak 180/180/480 s, and the container itself is `sleep $budget` (host.sh:54-69, 106-109).
- Queue guard: 180 s for `started`, then 4360 s for `done`, about 75.7 min in total. The HOLD timeout is 78 min. There are no retries.
- Host entry: 180 s for `ready`. A `set -C` guard prevents a second launch (host_entry.sh:10-12).
- Start: `release_batch.sh` makes one `devbox_ensure` attempt and re-arms HOLD_START on failure (release_batch.sh:84-95). The packet adds no second start.

### (c) VM left running: no blocker in the packet
- host.sh's EXIT trap removes the container, resets the clocks (`-rgc`) and deletes the scratch dir on every exit. TERM and INT map to exit 3, which then runs the EXIT trap (host.sh:17-32). Every failed gate (guard absent, no host launch, host timeout, nonzero exit) ends the queue job, so `batch_watch` fetches, re-arms HOLD_START and stops the VM (batch_watch.sh:112-114). The VM stop itself is T3's job (§1.1).

### (d) Secrets: no blocker
- `hfrange.py` sends no token ("No token is ever sent", hfrange.py:2, 150). The image is pulled publicly by digest and checked by Id (host.sh:59-63). The judge container runs with `--network none` and only explicit `-e` variables, so no host env reaches it or the nsys reports (host.sh:65-69). The scripts print only md5 manifests and verdict lines. ssh uses BatchMode and passes no key material.

## 3. Non-blocking notes (fix in the next version)

1. **Foreground ssh.** host_entry runs in the foreground of T3's ssh session (README:15-16). If the client disconnects, run.sh can die on SIGPIPE at its final echo before `done` is written. The guard then times out at about 76 min and the verdict is INVALID: a wasted start, though within the cap. Next version: `setsid nohup … > log` on the VM.
2. **kill-after 45 s against a 50 s cleanup.** The worst-case cleanup (docker rm 20 s + rgc 10 s + rm 20 s) is 50 s, longer than the 45 s kill-after. A KILL can leave the container and `/var/tmp/m0eb.*` (public checkpoint bytes) on the VM disk. The VM still stops. Raise kill-after to about 60 s, or shorten the cleanup timeouts.
3. **Path witness in timed processes.** In the timed processes, the path witness covers the eager call before capture, not the 768 timed replays. The replays re-run the same eager MoE node with static host shapes, and B's plan is device-only, so the host cannot take a hidden data-dependent fallback. The nsys passes confirm the kernels on graph replays. So this is not a false-verdict path, but per-replay evidence comes only from the trace processes.
4. **Body runtime not measured.** The body runs 29 fresh model-loading processes plus the extension JIT. Its fit within 70 min is CLAIMED, not MEASURED. An overrun ends INVALID at the clip, within the cap, so it wastes the start rather than the budget. The per-process `hook_s` in the logs will show the margin.
5. **Fuse timing.** A fuse at exactly `deadline` (T0+90) only requests the stop at 90 min, so billing can run a little past. Prefer T0+88 (§1.1).

VERDICT: CLEAR TO START (no (a)-(d) blockers; operator preconditions §1: external stop fuse at ≤ deadline before release, deadline computed immediately before release_batch, price/hour/GO gates)
