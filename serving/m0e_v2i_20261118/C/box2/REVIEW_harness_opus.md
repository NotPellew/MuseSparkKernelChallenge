# Review: C/box2 retry harness (pre-start diff check)

**Verdict: CLEAR TO START.** Nothing blocks under the 2026-11-13 review-gate rule: no false decision verdict (a), 55 GPU-min cap holds (b), nothing leaves a VM running (c), no secrets touched (d). Three non-blocking notes below.

Reviewer: Opus 5.5 (Anthropic), read-only. Written 2026-11-18 ~08:40 UTC. Seal reviewed: `61a55cdb9114f27d45552afe243db4d4`.

## Seal and md5s (MEASURED, run from the repo root)

- `md5sum SEALED.md5` = `61a55cdb9114f27d45552afe243db4d4`. `md5sum -c --quiet SEALED.md5` passes on all 33 entries.
- `B/patch.diff` = `8f97133774f5acf97cd6e2a034392291`, `C/patch.diff` = `de5ccfdec6a0973de8ca3d1446e112b6`. Both match the manifest and the box seal, so the patch bytes are unchanged.
- I ran `bash run.sh 61a55cdb9114f27d45552afe243db4d4 --check` and it exited 0. That path is light: md5 checks, `bash -n`, `compile()` and the slice plan to stdout. It printed `SLICES 11 914373632`, and its output matches `checks/seal.log` apart from the header and footer lines.
- `ls -d h200/results/m0ec2*` finds nothing, so the batch, gate and measure paths are all still fresh. The m0ec1 directories are preserved.

## What changed vs box (MEASURED)

`diff -rq box box2`: 8 files differ, and `window_checks.py` and `checks/` are new. A path-normalised comparison of the two manifests shows that only these 8 changed:

host_entry.sh, host.sh, queue_guard.sh, run.sh, seal.py, request.spec, README.md, PREREG.md.

probe.py, score.py, spec.py, soak.py, setup.py, slice_plan.py, timeline.py, local_checks.py, stub_gpu.py, release_check.py and all external pinned files are byte-identical. So the measurement, scoring and gate code is unchanged. `spec.BOX` is `Path(__file__).parent`, so the shared code resolves to box2. No `m0ec1` or `C/box/` path remains in any executable file. The only mentions are PREREG prose links to the old RUN_REPORT and a `sed` rewrite in `checks/run-local.sh`.

Changes, by file:
- **host.sh:** box → box2, and the `/var/tmp/m0ec2.*` workdir plus container name. The cleanup regex matches the new prefix.
- **host_entry.sh / run.sh:** these now take `release` and `deadline`. run.sh refuses (exit 3, `INVALID`) if it gets ≠3 args, a non-10-digit epoch, `release > now`, `end > release+3300` or `end <= now+420`. The body is `left = end − now − 420`, capped at 2520 s (42 min). TERM comes at `now+left ≤ end−420` and KILL at `≤ end−375`. `window.txt` is written after `mkdir` of a fresh out dir, so a stale dir is refused.
- **queue_guard.sh / request.spec / seal.py:** the paths are renamed to m0ec2. The done-wait loop goes from 1620 to 1305 iterations (2610 s), and the queue hold from 58 to 47 min.
- **README / PREREG:** the new window arithmetic and the NO_IDLE_SHUTDOWN operator step.

## Gate checks

**(a) False verdict: none.** Every new failure path ends in `INVALID`. ADVANCE or KEEP_B still comes only from `decision.json`, written by the unchanged score.py and asserted in both run.sh and queue_guard.sh. The guard's timeout covers 180 s (wait for `started`) + 2610 s. That exceeds the body's maximum of 2520 + 45 s plus the md5 preamble, so the guard cannot time out with a spurious INVALID while a valid run finishes. Even if it did, the result would be INVALID, not a false decision. All 8 cases in `checks/window.log` pass, including the full end-to-end guard path and refusal of a stale output dir.

**(b) Cap: holds.** The README's epochs are right: 1794992351 = 08:59:11, fuse 1794995351 = 09:49:11, deadline 1794995651 = 09:54:11 UTC (checked with `date -u -d @…`). The fuse at release+3000 plus its 180 s bounded stop service ends by release+3180, which is 53.0 min and under 55. In m0ec1 the provider stop took 8 s. The release epoch is taken before the VM start, so billed time starts later than the count. The body cannot outlive TERM/KILL, the Docker `sleep "$budget"` dies at the same bound, and the queue hold (47 min = 2820 s) is larger than the guard's maximum of 2790 s. The window is 1.70 GPU-min short of the 56.70 conservative balance (PREREG; CLAIMED, ledger not re-derived here).

**(c) VM left running: no.** No sealed byte creates, refreshes or relies on `NO_IDLE_SHUTDOWN`. The VM is stopped by the operator-side fuse, armed and read back before the start, and by T3's stop-on-every-exit, never by the guest idle check. The flag procedure is bounded in two ways:
1. The installed idle check honours the flag only while its mtime is under 90 min (`FLAG_MAX_MIN=90`, `h200/results/m0e_ops_20261116T090449Z/vm_idle_check.sh:2`). In m0ec1's RUN_REPORT, all 12 retained copies are byte-identical. A forgotten flag therefore expires by itself.
2. The fuse stops the VM at release+3000 whatever the flag says.

The README requires removal at cleanup and STOPPED before the fuse is disarmed.

**(d) Secrets: none touched.** The changes rename paths and add window arithmetic. The ssh line uses the existing `okc-h200p` alias. No tokens, keys or env dumps were added.

## Non-blocking notes (fix in the next version)

1. **The flag expiry isn't stated.** README says "removal bounded by this run's absolute window" without naming how. Spell it out: one touch with no refresher, or, if a refresher is used, one on the operator side that ends at `$fuse`. Also read back `FLAG_MAX_MIN` from the installed `vm_idle_check.sh` before release. Then the 90-min expiry is measured on this VM, not taken from the retained copies.
2. **A stale flag can survive a lost VM.** If the guest powers off again before cleanup, the flag stays on the persistent disk, still fresh for up to about 90 min after its touch. A start within that time would boot with idle shutdown disabled, though the fuse would still bound it. The next start procedure should check for this flag and remove it.
3. **Clock skew.** run.sh compares the operator-side release epoch with the VM's `date +%s`. If the VM clock runs behind, the body gets that much extra time. The operator-side fuse still bounds billing, and the worst outcome is INVALID from the kill, so this doesn't affect the cap. Logging `date +%s` from both sides at host entry would make it visible.

The cause of the m0ec1 poweroff is still unknown (RUN_REPORT). The flag guards only against the documented idle policy, so a second interruption remains possible. That is an accepted run risk, not a harness defect.

CLEAR TO START
