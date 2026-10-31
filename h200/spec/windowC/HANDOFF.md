# HANDOFF: window C (power study) release package

Built 2026-10-31 (~00:5x CET) by the window-C builder (Sonnet 5.5). Read `README.md` first (variants, order, decision table, price, release commands). **Second builder pass 2026-10-31 ~01:30 CET: see the section "Update 2026-10-31 (D5 fixes + two optional groups)" at the end.**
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


## Update 2026-10-31 (D5 fixes + two optional groups) ~01:30 CET, window-C builder (Sonnet 5.5)
Brief: KernelLab's D5 review (`dev/research/GROKBOT_answer_2026-10-31m_d5_windowC_review.md`) fixes 1 and 2, then the K=30 skew rate test (`GROKBOT_answer_2026-10-31n_b13_k30_prereg.md`) and a balanced d32-sliding-only A/B as OPTIONAL unlocked groups. Desk only (no box, no `okc`, no git write, no compile); window B was running: no file of its jobs touched; `queue.txt` changed only as listed below.

### What changed
1. **Fix 1** `lockvalid.py`: ourswgs `n_fast >= 1 and n_fallback == 0` now applies in probe mode too (the stock `n_fast == 0` check stays pair-only). `test_lockvalid.py`: +3 tests (probe with `n_fallback` 1, `n_fast` 0, `n_fast` missing) -> 20/20 (MEASURED).
2. **Fix 2** `queue.txt` line of `wc-b-energy-cap` (J3): `md5sum $B/box_energy.py $B/nvml_energy.py $B/c1b_bw2.py problems/moe_w4a16/unitready/cand_push_c1b.py | cut -c1-8` right after the first `date -u` (as `box_jobs.sh` does); a marker added to its trailing comment. Only that line was edited (file rewritten atomically after checking size+mtime; every other pre-existing line byte-identical, MEASURED by a line diff against a copy). **Not done (outside my brief): `wc-b-energy-lock1300` has no md5 line either; consider the same one-line edit.**
3. **K=30 skew rate test** (`wc-s10-skew-k30`): `skew10_rr.py` (driver), `s10skew_k30_job.sh`, `test_skew10_rr_run.py`. Design decisions you may want to veto:
   - All 7 sides stay **resident** at once (interleaving needs it). Window B loaded them one at a time and deleted each; whether 7 prepared sides fit and coexist on the H200 is UNMEASURED (weights ~2-3 GB each, CLAIMED from the reference shapes; `clone_weights=False`, so the input weights are shared). A load failure or CUDA error = INVALID by design (no re-exec, no salvage, as the pre-registration says).
   - The shuffle: per case, K rounds, each round a Fisher-Yates permutation of the 7 sides from `random.Random(f"{seed}/{case}").random()`; the realised order is dumped to `schedule.json`. Cases run one after the other (sides interleave WITHIN a case; the pre-registration says "round-robin over sides", not over cases).
   - Reference check (T3) on **every** eager call of every side including the stack9 sides (window B checked the first call of five sides only). Cost per call is small (MEASURED in window B: 0.0-0.1 s for 5 calls + check + 2 graph replays per side-case).
   - Graph replays (stack10 sides, 2 per case, descriptive) run AFTER all eager rounds so a capture never perturbs the interleaved data.
   - Validity exactly as pre-registered (42 files, no error/trap, exactly 30 eager calls). Path (O1/RR) and `ids == rids` checks and the "same inputs as window B" comparison are printed as NOTE lines only (not part of the verdict).
   - Verdict = PASS only if the scorer returns 0 AND T3 is clean; a Python crash (exit 1 without the tool's own result line) maps to INVALID, never to FAIL (found and fixed in the end-to-end test).
4. **Balanced d32-sliding A/B** (`wc-s10v-d32s-bal`): `ab_block_d32s.py` (wrapper), `s10v_d32s_jobs.sh`, `s10v_d32s_analyze.py`, `s10v_d32s_README.md` (pre-registration). Decisions: 12 blocks per arm (6 AB + 6 BA), 100 reps; arm-first alternates every second pair; the correctness gate is the per-block reference check; a clean-A/A clause in S_STACK10 (added after the simulation showed the 38 % MIXED mis-read). **My pre-registration is mine, not KernelLab's: it needs their review before release.**
5. **release_locked.sh**: one validator rule dropped (normal labels need not sit above the probe in queue.txt), 4 lines + a comment. Needed because the new groups can only be appended below the locked lines. `test_release_locked.sh S|F` still PASS (also with the new switches); the OLD script fails `--check` with the new groups enabled ("probe ... is not below wc-s10-skew-k30"), MEASURED.
6. Specs: `WC_SKEW=1`, `WC_S10V=1` add the groups to GRP (after J7 in F) and their dirs to RDIRS, both specs.

### Tested at the desk (MEASURED = command output seen)
- `bash h200/release_batch.sh <S|F spec> --check` and `bash h200/release_locked.sh <spec> --check`: OK with no switch, with `WC_SKEW=1`, `WC_S10V=1`, both, and with `WC_M1=1 WC_J5=1` on top (outputs in the final report).
- `skew10_rr.py --selftest` (CPU, `CUDA_VISIBLE_DEVICES=`): 12/12 - schedule deterministic / differs per case and seed / a permutation per round / positions mixed; the REAL scorer reads the fabricated files (same rates -> PASS; NEW 60 % vs OLD 5 % alternate rows -> FAIL; a missing file -> INVALID; K=29 -> INVALID); compare phase OK / INVALID / T3FAIL; an erroring side is recorded without stopping the others.
- `s10skew_k30_job.sh` with `S10K30_TEST=1 S10K30_FAKE=...`: PASS (5 %/5 %), FAIL (60 %/5 %), INVALID (timeout -> missing files; exit 3).
- `test_skew10_rr_run.py` through `dev/gpurun` on the local card: `phase_run` with a stub `replica_core` and stub sides: 42 + 6 files, 30 eager per side-case, graph records on the three stack10 sides only, a rerun into a non-empty dir refused (rc 2), compare OK, scorer PASS.
- `s10v_d32s_analyze.py --selftest`: 8/8 + the SIMULATED table in the README. Run on window B's REAL block files it reads INVALID (3 blocks per order < 4), and with the minimum lowered to 3 (descriptive) UNRESOLVED.
- `s10v_d32s_jobs.sh` with `S10V_TEST=1` and a fake driver: STACK10 (+0.5 % both orders), POSITION (AB +0.6 % in ab and aa), NO_EFFECT (null), setup refusal (BLOCKS=6), a failing block (INVALID, exit 3); merge_ab.py + abstat.py v2.1 accept a one-shape file. `ab_block_d32s.py` dry-run with the real `ab_block` import: prints shape and seed 4246.

### NOT testable without the box
- 7 sides resident at once on the H200 (memory, interactions); `skew10_rr.phase_run` against the real `replica_core`/`skewlib.build_case` (the local card is sm_120, the sides are sm_90a); whether the K=30 inputs are bit-identical to window B's (the compare phase reports it when window B's `info__*.pt` exist on the box).
- `ab_block.main()` with the monkeypatched `SCORED`/`parse_case` and the real candidates (the patch is checked by an assert on `SCORED[4]` and the seed); the real block sd at 100 reps; the real time of both groups; the queue-line parsing by the flush daemon (the two cmd fields pass `bash -n`; they use the same `bash -lc '...'` form and `|` inside the cmd as the existing kimi lines).
- Everything listed in README section 8 for the base package.

### Open questions for the reviewer
- Is dropping "normal labels above the probe" in `release_locked.sh` acceptable? (My argument: normal jobs are enqueued before any locked line is unheld; the flush only enqueues pending lines in file order.) The alternative is to insert the new lines above the probe line after window B is over (the queue is append-only now).
- d32 pre-registration: is the S_STACK10 clean-A/A clause what you want? Is 12 blocks x 100 reps enough, or should the group get more? Minimum cost per block is dominated by process start, so more blocks are cheap (~15-25 s each, CLAIMED).
- K=30: the seed `20261031` is arbitrary. The K=30 group must come with Yannic's GO via T3 (KernelLab says they did not ask).
- Unexplained: my per-block d32 ratios from window B's block files differ from the KB row (D-WINDOWB-S10V) quoted per block (+0.96/+0.71/+0.47 vs my +0.88/+0.48/+0.56 for AB). The pre-registration relies on my own recomputation from the files.

### Files added/changed (md5s in `MD5SUMS` / `MD5SUMS.repo`)
Changed: `lockvalid.py`, `test_lockvalid.py`, `h200/release_locked.sh`, `h200/batches/windowC_{S,F}_DATE.spec`, `h200/next_window/queue.txt` (line `wc-b-energy-cap`; +2 `#HOLD` lines and 2 comment lines at the end), `README.md`, `HANDOFF.md`. New: `skew10_rr.py`, `s10skew_k30_job.sh`, `test_skew10_rr_run.py`, `ab_block_d32s.py`, `s10v_d32s_jobs.sh`, `s10v_d32s_analyze.py`, `s10v_d32s_README.md`.

## Update 2026-10-31 ~01:55 CET: K=30 skew test amended to PRE-REGISTRATION v2 (A/A side s9onB), window-C builder (Sonnet 5.5)
Brief: KernelLab amended the pre-registration BEFORE any K=30 data (`dev/research/skew_ratetest_prereg_2026-10-31_v2.md` md5 5007ab3d, scorer `dev/research/kl_skew_ratetest_v2.py` md5 b24a0463, `GROKBOT_answer_2026-10-31q_s10_numerics_aa_amend.md`). Desk only (no box, no `okc`, git read-only); only the `wc-s10-skew-k30` `#HOLD` line of `queue.txt` was rewritten (atomic; every other line byte-identical, MEASURED by `diff`; no non-comment line). Details in README section 2c.

### Scorer v1 -> v2 review (read and run, not edited; KernelLab's file)
- MEASURED: the diff is exactly the A/A side + the T2 change; the logic matches prereg v2 (phi over the 5 OLD-type instances with the pooled-p Pearson chi2 and df = instances - 1, floor 1; z test with variance x phi on the NEW/OLD pooled rate; FAIL = p_phi < 0.01 AND |NEW-OLD| > |s9onB-OLD|; s9onB is outside OLD for T1/T4 and for the modal row). v2 on the 10-30 K=5 data with `s9on` copied as `s9onB` reproduces KernelLab's numbers (S8 phi 6.25, only U9 T1 would trip). My re-simulation of the T2 rule (my own code, 4000 runs per cell, 3 NEW + 4 OLD + 1 A/A instances of 30 calls, modal row taken from OLD as the scorer does) gives 0.5-0.9 % false alarms without instance spread and 1.9-3.7 % at logit sd 0.5 (4.7-5.6 % at sd 1.0): same as the prereg table, so choosing the modal row from OLD is not a material bias.
- No bug found. Unclear or weak points, for KernelLab: (1) T2 is two-sided: a NEW alternate-row rate far BELOW OLD's also FAILs; intended? (T4 is one-sided.) (2) No multiplicity across the 6 cases x T1/T2/T4: with a per-case false alarm of 2-5 % under instance spread the verdict-level false-alarm rate is higher (CLAIMED from arithmetic, not simulated); the prereg says any case FAIL = FAIL. (3) The A/A gap clause uses ONE 30-call instance; its gap is itself noisy (sd about 0.09 at 50 %), so a chance-large gap hides a real NEW shift (power loss, accepted by v2) and a chance-zero gap makes the clause vacuous. (4) The normal approximation of the z test at low rates (a few alternate rows per pool) is rough; the prereg simulated the rule itself, so this is covered, but the printed p_phi at small counts is only indicative. (5) Cosmetic: the scorer docstring's usage line still names `kl_skew_ratetest.py`. (6) A case with zero alternate rows anywhere gives p_phi = 1 (fine), and a missing/extra file or K != 30 is INVALID as pre-registered (tested).

### What changed
1. `problems/decode_layer/stack/repro/make_aa_s9on.py` + `v_aa_s9on.py` (dcc59e65): the A/A copy, 4 extension names `aas9onb_`; `v_aa_s9on.preflight.json`. Staged builds: `repro/ext_cache/aas9onb_*` (6 dirs, 58 MB with rw8x, git-ignored).
2. `skew10_rr.py`: `SIDE_FILES` = window B's `SIDES` + `s9onB`; `SIDES` has 8 entries (`s9onB` last); scorer path -> v2; the compare phase notes (descriptive) if `s9onB` took another path than `s9on`; selftest 17/17 (8-side schedule, s9onB-vs-s9on order balance at the queue seed (before s9on in 14-18 of 30 rounds in all six cases), a missing s9onB file = INVALID, the path note). The shuffle seed 20261031 is unchanged; the schedule of course differs from the 7-side one.
3. `s10skew_k30_job.sh`: pins prereg 5007ab3d, scorer b24a0463 and the copy dcc59e65; runs the v2 scorer; step 0 (box only) warms/verifies the copy's builds with `warm_build.py` and requires 6 `aas9onb_` dirs; install loop also reads `stack/repro/ext_cache`.
4. `test_skew10_rr_run.py`: 48 + 6 files; asserts `s9onB` is loaded from `v_aa_s9on.py` and `s9on` from `s9_o1on.py`.
5. Specs: only the comment on the `wc-s10-skew-k30` GRP line. Queue line: sync list (+`v_aa_s9on.py`, `make_aa_s9on.py`, `repro/ext_cache`, `warm_build.py`, v2 files; v1 files dropped), prints the md5 of prereg v2 / scorer v2 / `skew10_rr.py` / the copy and the seed, comment says prereg v2.
6. Memcheck: there is no memcheck invocation in this package to change (README 2c); the v2 gate wording is recorded there.

### Tested at the desk (MEASURED = command output seen)
- `skew10_rr.py --selftest` 17/17 OK; `test_skew10_rr_run.py` (local sm_120 card via `dev/gpurun`, stub `replica_core`): OK with 8 sides; `S10K30_TEST=1 S10K30_FAKE=0.05,0.05` -> `S10SKEWK30 VERDICT PASS`, `0.6,0.05` -> `VERDICT FAIL`; `bash -n` of the job; `test_release_locked.sh` all scenarios PASS; `test_lockvalid.py` ALL TESTS PASSED.
- `release_batch.sh <S|F spec> --check` and `release_locked.sh <S|F spec> --check`: spec OK / self-check OK with no switch, `WC_SKEW=1`, and `WC_SKEW=1 WC_S10V=1 WC_M1=1 WC_J5=1` (outputs in the final report of this pass).
- preflight PASS, device code IDENTICAL (94 kernels) for the copy vs `s9_o1on.py`; localwarm build (NOPUSH) OK in 132 s.

### NOT testable without the box
- Eight sides resident at once on the H200 (GPU memory, window B ran its sides one at a time); the copy's `aas9onb_` extensions loading next to `s9on`'s in one process; that torch accepts the staged build dirs on the box (same mechanism as `aas8d_`, verified in earlier windows by localwarm's SASS check, not for these six); the `aas9onb_gld_cublaslt_f32_v1` compile inside the copy's prepare; whether the copy takes the same path/O1/RR as `s9on` (the compare phase prints a NOTE if not); the step-0 `warm_build.py` on the box with a cache hit; the real run time.
- Not renamed (A/A precedent): the v18 sub-modules; if KernelLab wants every extension renamed, those four need builds that are cold-compiled inside prepare under the v18 deadline (150 s) - say so and I extend the generator.

### Rejection standard (dev/kb/README.md Rule 5)
Nothing is closed here. The two new groups are tests with pre-registered readings; "NO_EFFECT" / "POSITION" are readings of a measurement at the stated power, not proofs, and neither clears the pre-registered v2.1 gate B1.1 by itself (Yannic decides).
