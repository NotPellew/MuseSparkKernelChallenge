# Window C (power study): ready-to-release package, NOT approved

Built 2026-10-31 by the window-C builder (Sonnet 5.5); **updated 2026-10-31 ~01:30 CET** for KernelLab's D5 review (`dev/research/GROKBOT_answer_2026-10-31m_d5_windowC_review.md`: fix 1 `lockvalid.py` probe mode, fix 2 J3 md5 line) and with TWO OPTIONAL unlocked groups (K=30 skew rate test, section 2b; balanced d32-sliding A/B, section 2b). **Nothing here has run on the H200.** Every `#HOLD`, nothing released, no box, no `okc`.
Sources: `dev/research/power_cap_2026-10-30/{power_merge.md (rev 2), c_falsifier.md, b_energy_waste.md, b_work/box_jobs.sh}`,
`h200/{release_batch.sh, batch_watch.sh, clock_gate.sh}`, `dev/kb/infra.md` (2026-10-31 entry).
Labels: **MEASURED** = a file/number in the repo, **CLAIMED** = a source's claim or my estimate, **FAKE** = a mock-box test (control flow only).

## 1. Which variant? (decided by window B's J2 = `b-pcap-waitbench`, the pre-registered Q1 rule)

```bash
python3 -I h200/spec/windowC/q1_rule.py h200/results/power_cap_b/waitbench_h200.json     # after window B's fetch
```

| J2 result (5 rounds x 10 s, 132 SMs x 16 waiting warps; `summary` keys W_med / W_min / W_max) | Hopper's hint-less `try_wait` | variant | spec |
|---|---|---|---|
| ALL THREE: (1) `trywait - none >= 3 x (trywait_h - none)`, (2) `trywait - none >= 2 W` total, (3) **trywait's lowest round W > none's highest round W** (KernelLab 31e, added before any H200 data) | spins hot (as on sm_120, MEASURED local 9.9 mW / warp) | **F** (falsifier + energy arms, ~75-100 min) | `h200/batches/windowC_F_DATE.spec` |
| any of the three fails (incl. "trywait W_min <= none W_max") | already suspends / no clear spin (D1 negative; per b's pre-registration the energy-by-hint idea is closed on this MEASUREMENT, it stays a free hygiene change only if J6/J7 are clean) | **S** (falsifier only, ~30-45 min) | `h200/batches/windowC_S_DATE.spec` |
| J2 missing / unreadable / the run was invalid | unknown | **neither**: ask. (S is still the cheaper question, but the Q1 rule has no reading) | |

`q1_rule.py` is decision support, not a gate: it prints the three conditions and the verdict (`--selftest` = 4 synthetic cases; run on the local
sm_120 `waitbench_out.json` it reads POSITIVE: 11.10 W vs 0.29 W, min 39.96 > max 29.45). A human decides; Yannic approves the window and its price.

## 2. What is in the package

| file | what | status |
|---|---|---|
| `h200/release_locked.sh` | the host-lock release helper (runs AFTER `release_batch.sh`; never calls `up`; trap restores clocks) | `--check` OK; mock-box test OK (FAKE); box path UNTESTED |
| `h200/batches/windowC_S_DATE.spec`, `windowC_F_DATE.spec` | the two specs (`WC_DATE=<date>` names the result dir; `WC_M1=1`, `WC_J5=1` toggles) | both `--check` OK for release_batch AND release_locked |
| `h200/next_window/queue.txt` (appended after the window-B block, from the "Window C" comment on) | all `#HOLD`: wc-preflight, wc-m1-app, wc-b-energy-cap, wc-b-nsys, wc-b-timing, wc-b-ab-bw2, kimi-pc1400-probe, wc-b-energy-lock, kimi-pc1400-wgs, +kimi-pc1400-stock, wc-b-energy-lock1300, kimi-pc1300-wgs, +kimi-pc1300-stock; **new 2026-10-31 (appended at the very end): wc-s10-skew-k30, wc-s10v-d32s-bal** | window B's lines unchanged; the ONLY edited existing line is `wc-b-energy-cap` (J3: md5 provenance added, KernelLab fix 2); `kimi-pc1400-*` byte-identical to c_falsifier.md 2.4. The J4-1300 inline line (`wc-b-energy-lock1300`) has no md5 line either (not edited: my brief said J3 only) |
| `lockvalid.py` (+ `test_lockvalid.py`) | (c) 2.3 validity rule as code: `probe` (D2) and `pair` modes; **probe mode now also requires ourswgs `n_fast >= 1` and `n_fallback == 0`** (KernelLab fix 1) | 20/20 tests (3 new: probe with a fallback layer, with n_fast 0, with n_fast missing) incl. the real 1830 rehearsal as a negative control |
| `pc_probe.sh` | the D2 probe job: ourswgs, c32, 4 turns, no profiler, then `lockvalid.py probe` -> `verdict.json` | syntax only; needs the box |
| `pc_preflight.sh` | unlocked first job: md5s, shard62 DONE (62 layers), GPU idle; `release_locked.sh` requires its rc 0 | negative path run locally (rc 1) |
| `m1_app.sh` | window B's M1 fallback = `h200/spec/m1/m1.sh` + `--replay-mode application` (sed-derived, 3 changed lines, diff in HANDOFF) | syntax only |
| `post_proj_swap.sh` | local analysis: `lockvalid.py pair` + (c)'s `post_proj_read.py` with only its result root swapped | not run (no data) |
| `q1_rule.py` | the Q1 rule on window B's J2 output | tested |
| `test_release_locked.sh` | mock-box control-flow test of release_locked.sh (valid / invalid probe / gate fail / preflight fail / TERM / dirty restore / watcher takeover) | PASS for S and F, also with `WC_SKEW=1 WC_S10V=1` (FAKE) |
| `skew10_rr.py`, `s10skew_k30_job.sh`, `test_skew10_rr_run.py` | **K=30 skew rate test** (KernelLab's pre-registration): interleaved driver, job, GPU-path stub test | CPU selftest 12/12 incl. the REAL scorer on fabricated files; job end-to-end on fabricated sides (PASS / FAIL / INVALID paths); `phase_run` through a stub `replica_core` on the local card; real sides UNTESTED (sm_90a) |
| `ab_block_d32s.py`, `s10v_d32s_jobs.sh`, `s10v_d32s_analyze.py`, `s10v_d32s_README.md` | **balanced d32-sliding A/B** and its pre-registered reading | analyzer selftest 8/8 + SIMULATED power table; job end-to-end with a fake driver (STACK10 / POSITION / NO_EFFECT / INVALID / setup refusal); wrapper dry-run; real candidates UNTESTED |

## 2b. Optional unlocked groups (new 2026-10-31; spec switches `WC_SKEW=1`, `WC_S10V=1`, on BOTH scripts of a release line; they run at the box's flat clock BEFORE the lock, after J7 in F / after preflight in S)
| group (queue label) | what | pre-registration | verdict line | est. | result dir |
|---|---|---|---|---|---|
| `wc-s10-skew-k30` | stack10 vs old router-row skew, 7 sides x 6 cases x **K=30 eager** calls, **all sides resident, interleaved** (per-round shuffled order, seed `20261031` written in the queue line and in `schedule.json`), the harness reference check on **every** call, then KernelLab's unchanged scorer | `dev/research/skew_ratetest_prereg_2026-10-31.md` (md5 7bb412f6), scorer `dev/research/kl_skew_ratetest.py` (md5 a44c94a2): both pinned in the job (a different md5 = setup failure) | `S10SKEWK30 VERDICT PASS\|FAIL\|INVALID` (T1/T2/T4 from the scorer + T3 from `skew10_rr.py --phase compare`) | ~5-10 min (ESTIMATE: window B's 5-call run took seconds per side; 7 sides stay resident, memory per side UNMEASURED) | `h200/results/s10_skew_k30/` |
| `wc-s10v-d32s-bal` | **balanced d32-sliding-only** A/B stack10 (1c7a451e) vs board file v2bw4 (7e60888d): 12 blocks per arm = 6 AB + 6 BA, 100 reps, renamed-copy A/A in the same pattern, `ab_block.py`'s own timing code via the wrapper `ab_block_d32s.py`, abstat v2.1 + the pre-registered reading | `h200/spec/windowC/s10v_d32s_README.md` (falsifier: position-dependent state -> the order effect also shows in the A/A in balanced blocks; stack10 itself -> d32-sliding ratio > 1 in both orders with a clean A/A) | `S10VD32S VERDICT STACK10\|POSITION\|MIXED\|NO_EFFECT\|UNRESOLVED\|WIN\|INVALID` | ~8-12 min (ESTIMATE) | `h200/results/s10v_d32s_bal/` |
Notes. (1) `ab_block.py` cannot restrict shapes (MEASURED by reading), so the wrapper replaces its `SCORED` by the one shape and keeps the window-B case seed 4246; its `main()` runs unmodified. (2) `skew10.py` (window B's file) is untouched; `skew10_rr.py` imports its `SIDES/snap/CUDA_ERR` and `skewlib.build_case` (same inputs; the job also compares the new `info__*.pt` with window B's if they are on the box). (3) Window B's gates/soaks logs are not on the window-C box (results are not synced): the d32 job's correctness gate is the per-block reference check (`BAD` fails the block); the job prints window B's gate lines if the file exists. (4) Both groups are INDEPENDENT groups in the spec (a failure in one does not stop the others or the lock part). (5) The K=30 job needs the three NEW sides' ext_cache builds on the box (the job installs them as `s10skew_jobs.sh` did); a cold build of `s9on` took 56 s in window B. (6) **release_locked.sh changed (one rule):** the validator no longer demands that the normal (release_batch) labels sit ABOVE the probe in queue.txt. The new groups can only be appended at the end of the append-only queue (below the locked lines); the rule was never functionally needed (normal jobs are enqueued before any locked line is unheld) and `release_batch --check` still enforces the order of the normal labels among themselves. This needs KernelLab's re-read.

## 3. Order of work and the gates (power_merge 5.1 / 5.2)

1. `wc-preflight` (both variants). [`wc-m1-app` only if window B's M1 said "NO tensor-core loop found".]
2. **Variant F only, all at the box's flat clock, BEFORE any lock:** J3 `wc-b-energy-cap` (bs128/256, the Q2 reading under the cap) -> [J5 `wc-b-nsys`, off by default] -> J6 `wc-b-timing` -> J7 `wc-b-ab-bw2`. **S and F: then the optional `wc-s10-skew-k30`, `wc-s10v-d32s-bal` (section 2b) if enabled.**
   The 1400/1300 lock never touches an 1830 gate. No cpu-lane job is in the package (the cpu lane starts at once, not in file order, KB infra 2026-10-31); precondition: window B's J0 warm and J1 smoke were clean.
3. `release_locked.sh`: wait for the normal part -> `flock -x run.lock` -> `sudo -n nvidia-smi -lgc 1400,1400 -lmc 3201,3201` -> `clock_gate.sh --sm 1400 --mem 3201 --tol 0 --samples 20` (loaded, EXACT) ->
   **D2 probe** `kimi-pc1400-probe` (alone; (c)'s rules; ~75 s busy) -> `verdict.json`:
   VALID -> F: `wc-b-energy-lock` (J4), then `kimi-pc1400-wgs` -> `+kimi-pc1400-stock`; S: only the pair.
   INVALID -> `-lgc 1300,1300`, re-gate (exact), F: `wc-b-energy-lock1300`, then `kimi-pc1300-wgs` -> `+kimi-pc1300-stock`; **every result is "same-clock at 1300"**.
4. Restore `-lgc 1980,1980 -lmc 3201,3201`, loaded readback (the gate with the `up` target; a FAIL verdict with a clean loaded line at 1800-1980 and no power/thermal bit is the expected one, flat 1830 MEASURED 10-29), fetch, stop.

### Gates before ANY adoption (merge 5.2; none is decided in this window)
1. Kernel track: J7 no REAL LOSS (abstat, A/A, 6 blocks). 2. J6 c1 / bs1 / bs8 paired upper bound <= 1.005. 3. Serving c1 step latency + TTFT `fix / current` upper bound <= 1.00 (c 5.2).
4. A serving rehearsal bw2 vs ours: higher c16 / c32 busy clock at equal or better step time. 5. No kernel-track submit unless J7 is a REAL WIN.
b's Q2 (pre-registered): positive if bw2's mJ/call is below c1b's in >= 4 of 5 paired rounds at bs128 AND bs256 in J4, by more than the |c1b_aa - c1b| spread; and in J3 bw2's median SM clock >= c1b's with us/call <= c1b's.

## 4. Validity of the pair/probe (c 2.3, implemented unchanged in `lockvalid.py`)
busy = turn interval of c16/c32 (probe: c32) and `utilization.gpu >= 50`; every condition on BOTH arms or the whole pair is **INVALID** (no salvage, no widening):
SM == lock in every busy sample (pooled and per rung); every busy sample strictly < 700 W; 0x4 in <= 1 % per rung and pooled, **zero** in the profiled turns; no 0x8/0x20/0x40/0x80;
>= 100 pooled busy samples per arm and >= 10 per profiled arm/rung; result `ok` + ourswgs n_fast >= 1, n_fallback 0, stock n_fast 0. Memory clock != 3201 is a WARN only (not in c's table).
Trace populations (n=1488 / 1488 / 120 / 120 per arm and rung) are read from `post_proj_read.py`'s output, NOT checked by `lockvalid.py`.

## 5. Decision table (c 3, verbatim logic; eight ratios R(c, g) = median duration ours / stock, c in {16, 32}, four groups incl. `post_expert_proj`)

| Validity and observed eight ratios | Verdict | Action |
|---|---|---|
| Any arm fails a lock, power, cap, sample, serving, or trace requirement | **INVALID** | No causal interpretation. Restore clocks; use the consistency fallback (c 4: zero box minutes). |
| Valid, and **all eight** `R <= 1.02` | **GO: cap/clock explanation survives as the whole measured explanation** | Arm-wide non-MoE gap explained by unequal capped clocks. Prioritise measured J/step energy work, subject to the gates. |
| Valid, and **any** `R > 1.03` | **NO-GO for "cap is the whole cause"** | A same-clock residual exists. Localise by group/rung; no energy-only fix as a complete explanation. |
| Valid, no `R > 1.03`, but at least one `1.02 < R <= 1.03` | **INCONCLUSIVE** | No promotion. Optionally ONE reverse-order (stock -> ours) pair with identical rules; disagreement stays inconclusive. |

"GO" concerns the cause of the non-MoE slowdown, not whether to keep the MoE port (already 23-39 % faster end to end, RESULT.md). At 1300 the same table applies, labelled "same-clock at 1300".

## 6. Price (ESTIMATE; fresh price at the GO)

`price = (T_start + T_unlocked + T_lock + T_probe + T_locked + T_restore + T_stop) / 60  x  P`, with `P` = the Nebius spot price per GPU-hour at the GO
(`power_merge` used $3.89 on 10-31; check the console / `h200/capacity_ok.py` for availability; the standing cap in the rental plan applies).

| item (min) | S | F | source |
|---|---|---|---|
| VM start + container up (`devbox_ensure`) + stop | not itemised here (CLAIMED ~5-10; read vmctl.log of window B) | same | window logs |
| wc-preflight | 1-2 | 1-2 | CLAIMED |
| J3 (bs128/256, 4 arms) | - | ~13 | CLAIMED, scaled from b's 19 (3 shapes x 6 arms) |
| J6 + J7 | - | 4 + 15 | b §6 |
| optional `wc-s10-skew-k30` (WC_SKEW=1) | +5-10 | +5-10 | ESTIMATE (section 2b) |
| optional `wc-s10v-d32s-bal` (WC_S10V=1) | +8-12 | +8-12 | ESTIMATE (section 2b) |
| host lock + 20-sample loaded gate | 2-3 | 2-3 | c §6 |
| **D2 probe** (server start + 4 c32 turns) | **6-9** | 6-9 | MEASURED startup_s 259 (ourswgs) / 429 (stock) + prewarm 37-308 s on 10-30; **not "2 min"** |
| J4 (or its 1300 twin) | - | 13 | b §6 |
| pair: ourswgs 8-12, stock 12-17 | 20-29 | 20-29 | c §6 |
| 1300 step-down (probe INVALID): re-gate | +2 | +2 | CLAIMED |
| restore + loaded readback | 1-2 | 1-2 | CLAIMED |
| **total (without VM start/stop)** | **~30-45** | **~75-100** | merge said 30-45 / 55-100 |

Examples at $3.89 / GPU-h: S 30-45 min = $1.95-2.90; F 75-100 min = $4.90-6.50 (plus start/stop). Dropping J6 + J7 from F (see HANDOFF) saves ~19 min = ~$1.2. Both optional groups together add ~13-22 min = ~$0.85-1.45 (ESTIMATE).

## 7. Release (one command line per variant; the second script takes over the VM stop from the first one's watcher)

```bash
# 0. checks (no side effects), each variant
bash h200/release_batch.sh  h200/batches/windowC_S_DATE.spec --check && bash h200/release_locked.sh h200/batches/windowC_S_DATE.spec --check
bash h200/release_batch.sh  h200/batches/windowC_F_DATE.spec --check && bash h200/release_locked.sh h200/batches/windowC_F_DATE.spec --check
# 1a. VARIANT S (Q1 NOT positive)
D=2026-11-0X; WC_DATE=$D bash h200/release_batch.sh h200/batches/windowC_S_DATE.spec && WC_DATE=$D bash h200/release_locked.sh h200/batches/windowC_S_DATE.spec
# 1b. VARIANT F (Q1 positive)
D=2026-11-0X; WC_DATE=$D bash h200/release_batch.sh h200/batches/windowC_F_DATE.spec && WC_DATE=$D bash h200/release_locked.sh h200/batches/windowC_F_DATE.spec
# optional toggles on both scripts of one line: WC_M1=1 (M1 fallback) ; WC_J5=1 (F only: nsys) ; WC_SKEW=1 (K=30 skew rate test) ; WC_S10V=1 (balanced d32-sliding A/B)
#   e.g. D=2026-11-0X; WC_SKEW=1 WC_S10V=1 WC_DATE=$D bash h200/release_batch.sh <spec> && WC_SKEW=1 WC_S10V=1 WC_DATE=$D bash h200/release_locked.sh <spec>
# 2. after the fetch (local)
bash h200/spec/windowC/post_proj_swap.sh 1400     # or 1300, the root release_locked.sh labelled (h200/results/windowC_*/lock_label.txt)
```
Preconditions before 1a/1b: Yannic's GO with a fresh price; KernelLab's review of `release_locked.sh` (D5 review done; **re-read the one-rule change, section 2b note 6**), `lockvalid.py` (fix 1 applied), `pc_probe.sh` and the J3 inline line (fix 2 applied); for the optional groups: KernelLab's review of `s10v_d32s_README.md` (my pre-registration), `skew10_rr.py` and the two job scripts, and Yannic's GO for the extra minutes; window B's fetch done and the VM stopped;
window B's J1 smoke clean (else add it); shard62 in `/okc_cache/rh` (the preflight job checks); the box's `/var/tmp` etc. unchanged. Do not run the two commands apart with a long gap: the first watcher stops the VM when the normal part ends.

## 8. What cannot be tested without the box (see HANDOFF.md)
The real ssh/flock/sudo/`nvidia-smi -lgc` path, `clock_gate.sh` at 1400/1300 (exact on 20 loaded samples), whether the lock holds at all (the 1980 history: "success" printed, 1830 actual), the probe outcome itself,
`pc_probe.sh` / the (c) lines on the real image, `wc-b-energy-cap`'s arm list, `wc-m1-app`'s ncu application replay, the watcher takeover against the real `batch_watch.sh`, and every timing in section 6. **Optional groups:** the real 7-side resident run (GPU memory of 7 prepared sides at once on the H200, ext-module/state interactions between resident sides, a CUDA trap inside the interleaved loop = INVALID by design), `skew10_rr.phase_run` against the real `replica_core` (stub-tested only), `ab_block_d32s.py` through the real `ab_block.main()` with the real candidates, the real block-to-block sd of the d32 shape at 100 reps, and every runtime in section 2b.
