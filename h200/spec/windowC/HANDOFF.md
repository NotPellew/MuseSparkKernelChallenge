# HANDOFF: window C (power study) release package

Built 2026-10-31 (~00:5x CET) by the window-C builder (Sonnet 5.5). Read `README.md` first (variants, order, decision table, price, release commands).
Status: **prepared, NOT approved, NOT run on any box.** Desk work only (no VM, no `okc`, no git writes, no compile).

## Tested at the desk (MEASURED = command output seen)
- `bash h200/release_batch.sh h200/batches/windowC_{S,F}_DATE.spec --check` -> spec OK (S: 1 job; F: 4 jobs; also with `WC_M1=1 WC_J5=1`: 6 jobs). release_batch's 0b order/'+' check passes.
- `bash h200/release_locked.sh <spec> --check` -> OK for both; negative cases rejected: a '+' that differs from queue.txt, labels out of order, a copy of the script that calls `up` (self-check).
- `test_lockvalid.py`: 17/17 (synthetic valid/invalid probe and pair incl. 1 off-lock sample, one 701 W sample, 0x4 only in the profiled turn, a failed run; the REAL window-A rehearsal under lock 1400 and 1830 reads INVALID = negative control).
- `test_release_locked.sh S|F`: all scenarios PASS against FAKE ssh/remote_dev/flush/vmctl/batch_watch: valid probe, invalid probe (step-down + re-gate), loaded gate fails (trap restores, probe stays #HOLD), preflight failed (no box command at all), TERM during a locked job (trap restores, cancels queued locked jobs, starts the final watcher, no pending queue line left), dirty restore readback, old-watcher takeover (kills a process with the exact command line). **This proves control flow, not the box.**
- `q1_rule.py --selftest` + the local sm_120 waitbench JSON; `pc_preflight.sh` negative path (rc 1 off the box); `bash -n` of every shell file; queue.txt prefix byte-identical before/after my append.

## NOT testable without the box (decisions for the reviewer)
1. The real `sudo -n nvidia-smi -lgc 1400,1400` holding, and `clock_gate.sh --tol 0 --samples 20` reading exactly 1400/3201 under load (history: `-lgc 1980` printed success, the box ran 1830). If the gate FAILs at 1400, release_locked aborts and restores (nothing runs under the lock) - a result, not a bug.
2. The D2 probe itself and `pc_probe.sh` on the image (it reuses (c)'s overlay/rehearse lines with `--rungs 32 --turns 4`, no `--profile-rungs`, so the probe does NOT check profiler-turn power; the pair does).
3. The takeover of `release_batch.sh`'s detached watcher by `pgrep -f '^bash h200/batch_watch.sh h200/results/<NAME>[, ]'` + group TERM, and the final watcher's behaviour with ids that are already done. Window B did this by hand once (KB infra 2026-10-31).
4. `wc-b-energy-cap` (arms stock,c1b,c1b_aa,bw2 at bs128/256 via `box_energy.py --energy` with `BE_TAG=cap`), `wc-b-energy-lock1300`, `wc-m1-app` on the real ncu, all timings.

## Deviations from the sources (each one is a question for the reviewer)
- **b's `--env BE_SHAPES=128,256` cannot work through `box_jobs.sh energy-cap`**: the case body sets `BE_SHAPES=8,128,256` as a command-prefix assignment, which overrides an inherited env (reading b_work/box_jobs.sh; MEASURED by reading, not run). So J3 at two shapes is an INLINE line (same python call as the script, `BE_TAG=cap`, `BE_ARMS` without the two WGS-forced arms, which exist only at bs <= 16). Timeout 35m (covers a cold bw2 build). The full J3 (3 shapes) would be `bash .../box_jobs.sh energy-cap`.
- `box_jobs.sh energy-lock` hard-codes `BE_TAG=lock1400`; the 1300 twin is inline with `BE_TAG=lock1300` (same body as energy-lock with `PCB_LOCKED=1`). J4 at 1400 is `PCB_LOCKED=1 bash box_jobs.sh energy-lock` (host lock; the in-container `-lgc` and its EXIT restore are skipped).
- **`wc-preflight` is new**: `release_batch.sh` refuses an empty GRP, and variant S has no other unlocked job. It also guards the 6-9 min probe (shard62 missing => the falsifier cannot run). `release_locked.sh` requires its rc 0 (`LOCK_REQUIRE`).
- **D2 probe cost**: the merge said "~2 min"; the probe is a server start (MEASURED startup 259 / 429 s + prewarm 37-308 s on 10-30) + ~75 s of c32, so 6-9 min. A cheaper variant (CLAIMED, not built): run the pair's ourswgs arm directly and judge validity from it (INVALID => 8-12 min lost instead of 6-9). Kept the pre-registered probe.
- J6 + J7 run **unconditionally** in F (merge 5.1 step 3 says "only if J2/J3 positive", but J3's result does not exist at release time). Dropping them: delete the two labels from F's GRP and the two `#HOLD` lines' position is irrelevant (order is preserved by the others).
- J5 (nsys) is off by default (`WC_J5=1`): it explains a J3/J4 disagreement, known only after the window.
- J0 warm / J1 smoke are NOT re-queued (they ran at window B's tail, queue 0732/0734); a precondition in the README. If B's J1 was not clean, add a `+` smoke before J3.
- `release_locked.sh` kills release_batch's watcher and starts ONE final watcher (all ids, all dirs): precedent = window B part 2. The race: run both commands on one line.
- Probe uses 4 turns (3 turns of c32 give ~120 busy samples, close to c's >= 100 floor).
- Memory clock != 3201 is a WARN in `lockvalid.py` (c's table has no such row); the gate already demands 3201 exactly.
- `nvidia-smi -pm 1` is in the lock body because c 2.2 has it. `clock_gate.sh` overwrites `~/okc_dev/clock_gate` with each call's verdict (the 1400/1300 target, then the 1980 target); informational only.
- Restore check: the gate with the `up` target (1980, tol 15). On this box (flat 1830) it prints FAIL with a clean "loaded: ... sm 1830-1830" line; `release_locked.sh` accepts loaded min >= 1800, max <= 1980 and no `reasons=` on that line (AFTER_GRP, if a spec lists any, runs only then). A clean 1830 is the expected reading (KB 10-29).

## Files
`h200/release_locked.sh`; `h200/batches/windowC_{S,F}_DATE.spec`; `h200/next_window/queue.txt` (13 `#HOLD` lines + comments appended); in `h200/spec/windowC/`: README.md, HANDOFF.md, MD5SUMS, lockvalid.py, test_lockvalid.py, pc_probe.sh, pc_preflight.sh, m1_app.sh, post_proj_swap.sh, q1_rule.py, test_release_locked.sh.

### `m1_app.sh` vs `h200/spec/m1/m1.sh` (the whole diff; m1.sh md5 227826381328e1ea45a33a85c1c29c3d is unchanged)
header comment (+4 lines); `OUT` default `h200/results/m1_moe_ncu_app`; `ncu_run $bs --replay-mode application "${SEC[@]}"`; the `--set full` retry also gets `--replay-mode application`. Queue line: `NCU_TIMEOUT=420` and a 45m timeout are a CLAIMED guess (application replay reruns the driver per pass).

## Rejection standard (dev/kb/README.md Rule 5)
Nothing is closed here. The only "close" is b's own pre-registered one (Q1 negative => the hint idea is closed for energy) and it fires only on a MEASUREMENT (J2), never on this builder's prediction.
