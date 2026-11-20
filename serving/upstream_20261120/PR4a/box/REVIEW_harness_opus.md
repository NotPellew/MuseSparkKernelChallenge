# Harness review: PR 4a one-H200 box packet (Opus 5.5)

**Verdict: CLEAR TO START.** No blocking items under rules (a)-(d).

- Reviewer: Opus 5.5 (Anthropic). The builder was a GPT model, so this review is from a different vendor.
- Written 2026-11-20T10:55Z. Read-only review. I ran no VM, ssh, okc, git-write, release or host command apart from the local reads listed in section 0. My only output is this file.
- Rule applied: AGENTS.md "Review gates" (Yannic 2026-11-13). A finding blocks only if it can (a) give a false verdict or wrong evidence, (b) break the cost cap or the stop paths, (c) leave a VM running, or (d) touch a secret.
- Operator preconditions (these are not packet defects): Yannic's GO for this exact seal; run `release.py --release` **detached** (see note 1); keep the keeper disabled.

## 0. Identity and local checks (MEASURED, this session)

| Item | Expected | Observed |
|---|---|---|
| `md5sum box/SEALED.md5` | 36972632d193bc36cc1f4864e2670ac6 | 36972632d193bc36cc1f4864e2670ac6 |
| `md5sum -c --quiet SEALED.md5`, 35 members | all OK | all OK (also rechecked at 10:54Z) |
| `h200/MD5SUMS` (6 packet files) | OK | OK |
| Seal in `queue.txt` and `queue.template` with `@SEAL@` substituted | equal | equal (`queue.txt:1`) |
| `local_checks.log` was made with this seal | SEAL 3697… | `local_checks.log:49`. It shows rc 0 for bash -n, host `--check`, unpack + `run.sh --check`, archive byte equality, `release.py --check` plus the real `release_batch.sh --check`, bare release refused (rc 1, HOLD kept), host/guard valid=0/0, setup_failure=3/3, interrupted=3/3, duplicate entry=3, and the price fixture |
| Humming delta: regenerated md5, then `git apply --check` on the BASE archive | fe34d327…, applies | fe34d327…, `HUMMING_APPLY_OK` (in /tmp, throttled, then deleted) |
| G patch `--include=…/muse_spark_wgs/*` into an empty dir | applies | `G_APPLY_OK`, 14 files, self-contained imports |
| Kernel names in score.py's Nsight gates | match the sources | WGS `fused_moe_kernel(Params)` (WGS `wgs_kernel.cuh:13`); Marlin MoE `Marlin<…>` (BASE `jit/csrc/gemm/marlin_moe/marlin_template.h:63`); Humming `humming<…>` (wheel `kernel/humming.cuh:32`). Humming calls `forward_layer` twice (w13, w2), so 6 GEMMs for 3 replays fits |
| `systemctl --user --timestamp=unix show … NextElapseUSecRealtime` format | `@epoch` | `@1795172400` on an existing calendar timer; systemd 259; `Linger=yes` |
| Result paths `h200/results/pr4a_20261120_*`, `WANT_BOX` | absent | absent. `HOLD_START` is present. The queue row is not appended yet (T3 does that in the README step) |

## 1. Gate by gate

### (a) False verdict or wrong evidence: no blocker
- **VALID only after the whole chain passes.** `run.sh --execute` runs under `set -Eeuo pipefail`. These steps all end the run, so any failure gives a nonzero exit: the 164-test junit count with zero skips, errors and failures (`run.sh:194-201`); `parity.py` (`parity.py:15-16`); `--check-warm`; both P4 summaries (`p4_validity.py` exits 1 or 2 when a phase is not VALID); and `score.py` (`require`). `finished-utc.txt` is written only after the scorer (`run.sh:233-234`). container.sh gets 0 only if run.sh returned 0 (`container.sh:52-67`). The host gets 0 only if that holds and `finished-utc.txt` is present (`host_entry.sh:103`) and the final checkpoint worked (`host_entry.sh:59-60`). The guard prints VALID only for host rc 0 plus the three copied files (`queue_guard.sh:31-35`).
- **Arms and timing.** Every arm runs as a fresh process with its own source archive and JIT cache (`run.sh:135-146`). WGS A/A uses a second archive of the same commit. The four orders are balanced, as in PREREG. The scorer reads each `time-<block>-<arm>` file, checks the arm, path, width set and input digests against warm (`score.py:37-47, 108-118`), and requires paired A/A within 2 % / 3 % at every width (`score.py:126-129`). The three verdict labels and the "all four blocks" rule match PREREG (`score.py:138-150`).
- **Path.** The `[path]` text is fixed (`bench.py:300`), but three things back it up. WGS asserts its dispatch module (`bench.py:190`). The profile processes must show exactly `3 × ceil(T/384)` WGS kernels, or 6 expert GEMMs for Marlin and Humming, in every NVTX shape range (`score.py:261-270`). And the regexes match the real kernel names (section 0). A mismatch fails closed.
- **Parity.** The original G loop and the port are compared bitwise, eager and on a graph replay, for all three formats at every timing width plus T384/T385. Dense routing is used at T8/384/385/1024. The packed banks are checked for byte equality (`parity.py:36-77`).
- **Fresh evidence.** run.sh, the host and the guard all use `mkdir` without `-p` on fresh directories (`run.sh:151`, `host_entry.sh:67-70`, `queue_guard.sh:13`), and `release.py:190-192` refuses existing paths.

### (b) Cost cap and stop paths: no blocker
- **Envelope from T0.** T0 is taken after the price quote and before the fuse is armed and the start is requested, so every deadline is conservative relative to the start request (`release.py:205-231`). Setup must finish by T0+1080 s (`host_entry.sh:20`, `container.sh:37-40`). The measurement is capped at T0+6700 s with a 20 s kill grace (`container.sh:46-54`). `docker run` is capped at T0+6720 s, and the EXIT trap does `docker rm -f` (`host_entry.sh:52-54, 97-102`). The guard expires at T0+6900 s (`queue_guard.sh:25-28`). The independent fuse fires at T0+6960 s with a 180 s runtime limit, i.e. ≤ T0+7140 s, before the 7200 s cap (`release.py:222-228`, `external_stop.sh:11-18`).
- **The fuse is independent and verified.** It is a systemd-user timer, read back as active with the exact `@epoch` target before the start is requested (`release.py:128-141`). The production `release_batch.sh` re-checks this in `--admission`, before it lifts HOLD_START (`request.spec:8-10`, `release.py:144-161`). The fuse is disarmed only after STOPPED is confirmed (`release.py:264-271`). On the fuse path, `vmctl.sh` calls the CLI by absolute path (`$HOME/.nebius/bin/nebius`, `vmctl.sh:13`), and lingering is enabled, so it can run without a login session.
- **Error paths.** A failed or timed-out `release_batch.sh` after the request restores HOLD_START, removes WANT_BOX and stops the VM unless it is already STOPPED (`release.py:257-262`). `release_batch.sh` itself stops the VM on a failed start, a missing clock group or a queue edit (`release_batch.sh:89-95, 123`). The normal path ends with batch_watch: fetch, re-arm, stop (`batch_watch.sh:112-114`).
- **Price.** The quote is strictly under 3, finite, in USD per "GPU hour", from exactly one eu-north1 gpu-h200-sxm row (`release.py:55-73`). It must be at most 20 s old at the request (monotonic clock, `release.py:229`) and at most 25 s old at admission (`release.py:156`). The local fixture shows 2.99 passes and 3, 3.01 and NaN are refused.
- **One start per hour.** `release.py:195-197` and `vmctl.sh:64-67` both check `.last_start_attempt`. devbox_ensure makes one attempt.

### (c) VM left running: no blocker
Every exit path has a stop: watcher, release-error stop, release_batch's own stops, and the fuse. If none of them confirms STOPPED, the fuse writes `STOP_NOT_CONFIRMED`. release.py then exits nonzero and prints that the fuse owns the stop (`release.py:265-266, 276`). A spot preemption leaves the VM STOPPED: the recovery policy is FAIL (B `RUN_REPORT.md`, final provider state).

### (d) Secrets: no blocker
The judge container runs with `--network none`, gets no `-e` variables and mounts the repo read-only (`host_entry.sh:93-102`). The raw spot-price output is not saved; only the whitelisted quote fields are (`release.py:64-73`). ssh uses BatchMode and passes no key material. The scripts print md5 manifests, verdict lines and vmctl state lines only.

## 2. Non-blocking notes (for the next version)

1. **Run `release.py --release` detached** (`setsid nohup … &` or a background task). Its watch loop lasts up to about 120 min (`release.py:252-256`), much longer than a 10-min foreground tool limit. If it is killed while `release_batch.sh` runs, a started VM can stay up with no watcher until the fuse fires at T0+116 min. That is within the cap, but the whole budget is wasted. The README does not say this.
2. **The soak checks only the last replay.** `parity.py:74-77` queues 2,000 replays of one fixed input and compares only the final output. That catches persistent or per-replay-deterministic corruption, but not a rare race that hits replay k < 2000 and is then overwritten. This matches PREREG's wording. In reports, cite it as "2,000 queued replays, final output bitwise equal", not as race-free. Next version: rotate inputs or accumulate a per-replay checksum.
3. **P4 at the box's unlocked 1830 MHz.** One SW power-cap or thermal bit in any busy sample of the 16 timing processes makes the whole clean phase INVALID (`p4_validity.py:63-76`). The prefill widths (T8192/16384) are the likely trigger. B avoided this with a lock at ≤1320 MHz. PREREG deliberately sets no clocks, so this is a risk, not a defect.
4. **The flush ignores sync failures.** `next_window_flush.sh:30` drops the rc of `remote_dev.sh sync`, and `host_entry.sh:10` checks the seal before it waits for the guard. A failed 83 MB stage sync would therefore end as an early INVALID (seal mismatch), which loses the start but stays within cost. Note that `sync` copies git-ignored `stage/` (plain `rsync -azR`, `remote_dev.sh:1137-1141`), so this is fine in the normal case.
5. **First GPU execution of parity.py, the G `_ext` build, the Humming NVRTC path and the Nsight gates.** None of these could run locally (sm_90a). Every mismatch fails closed, but each one is a way for the run to end INVALID.
6. **The body runtime is unmeasured (CLAIMED).** In at most 93.7 min (`container.sh:47-49`) the body must fit the 164 tests and the JIT compiles of WGS ×3 formats, G ×3, WGS-AA, Marlin MoE and Humming with `MAX_JOBS=1`, plus 24 fresh processes. I estimate 45-70 min. An overrun ends INVALID at the clip, within the cap.
7. **The fuse firing path has not been exercised in production.** B's fuse never fired. The environment preconditions check out (section 0), but its stop itself is untested.
8. Minor: `checkpoint` kills only the loop subshell. A running rsync child can hold the flock for up to 25 s before the final pass (`host_entry.sh:45-58`). This is harmless, because the final pass waits for it.

## 3. Prediction

The most likely outcome is **VALID**. I'd put it at about 50-60 %, CLAIMED (judgement, not measured). The reasons:
- B ran on this VM with the same host-container and queue-guard pattern and finished in 42 GPU-min. Start to queued took 3-9 min in B, C and C2 (`vmctl.log:599-613`), which leaves at least 9 min of the 18 min setup window.
- The release, admission, guard and host plumbing is exercised end to end with stubs, and the source and patch preparation is verified on CPU.
- **Main risk 1: lost (~20-25 %).** Both C batches on 2026-11-18 ended in orderly guest power-offs: systemd `poweroff.target` in the serial log (C `box/RUN_REPORT.md:144-176`), one of them at about 4.5 min uptime. The okc-idle timer cannot fire that early (`OnBootSec=10min`, `h100_cloud_init.yaml:52`). So a provider-initiated spot shutdown is the plausible cause. Off-VM checkpoints would keep the partial evidence.
- **Main risk 2: INVALID (~20-25 %).** The likeliest causes are a P4 slowdown bit at 1830 MHz on the prefill widths (note 3), an A/A spread above 2 % at small T, or a first-run failure in parity, the G build, Humming or an Nsight count (note 5).
- Cost overrun or a VM left running: unlikely, given the independent fuse at T0+116 min.

VERDICT: CLEAR TO START
