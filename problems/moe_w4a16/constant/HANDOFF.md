# MoE per-launch constant lane

Owner: implementation sub-agent, 2026-10-28. Five-hour window. No submit or withdraw; git read-only; at most two MoE `okc check` runs.

## Base and provenance

- Rebased immediately onto `rebase/cand_vj_hard5.py`, not hard3.
- `cand_const_base.py` is an exact hard5 copy: md5 `b5569bc70a0da5ef1d3fef82457d7996` (MEASURED, local `md5sum`). It preserves the Apache header, all global/shared fences, the verbatim `NP_READ_PROXY_FENCE` macro, cooperative launch, and four-way parallel compilation.
- `hard3_to_hard5.diff` records the local rebase delta.
- Phase 0 uses `phase_lab.py`: the existing hard5 `%globaltimer` stamps with `OKC_DEBUG=1`, graph-replay timing, and cold-L2 flushes. This is instrumentation, not a candidate.

## Evidence status

The fitted 8.6 us constant and the +6.7% / +11.6% score projections remain CLAIMED from `dev/research/ROOFLINE_moe_attn_2026-10-28.md`; this lane's instrumented phases do not re-fit an uninstrumented constant. FAST1=3 and route1 have measured REJECT verdicts below. No candidate is frozen or ready for `okc check`.

## Phase 0 breakdown — MEASURED, H200 job `0285-kimi-moec-phased`

Method: hard5 plus lab-only `%globaltimer` stamps, five cold-L2 CUDA-graph replays per scored shape, reference pass after replay. Values below are medians of per-CTA durations in microseconds. Subphase medians are computed independently, so rows need not sum exactly. Debug timestamps/stores add substantial overhead (several microseconds at some shapes); use these numbers to locate exposed phases, **not** as an additive decomposition of the CLAIMED 8.6 us. Raw JSON is `constant/results/phase_detail.json` on the H200; the complete log is job 0285.

Routing-table rebuild and first weight activity:

| M | build | route total | route eid/load | count + job plan | positions | entry → first weight issue | first weight wait |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | TINY | **2.560** | 1.280 | 0.768 | 0.256 | 0.768 | 0.128 |
| 8 | TINY2 | **2.560** | 1.280 | 0.768 | 0.256 | 0.768 | 0.000 |
| 16 | MID | **3.072** | 1.792 | 0.768 | 0.256 | 1.536 | 0.000 |
| 32 | WGS | **2.304** | 1.280 | 0.512 | 0.256 | 4.608 | 2.304 |
| 128 | WGS | **2.560** | 1.280 | 0.768 | 0.512 | 6.144 | 2.048 |
| 256 | WGS | **3.840** | 1.792 | 1.024 | 0.768 | 8.704 | 1.792 |

The standalone table rebuild is therefore **2.30–3.84 us**, versus Opus's decode job 0252 at **1.8–2.8 us**. `route_early` is zero (FAST1 already owns small-M preissue; WGS has no early issue). WGS's later first-weight issue includes x gather + ranges and exposes another 1.8–2.3 us of first-weight wait; small-M's existing preissue already hides nearly all cold first-TMA latency.

Main phases and tail (same instrumented run):

| M | phase A after route | phase B | pre-barrier join | grid-barrier wait | counter reset | final pass |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 19.328 | 12.032 | 0.256 | **1.536** | 0.000 | 0.000 |
| 8 | 48.128 | 26.624 | 0.256 | **2.688** | 0.256 | 0.000 |
| 16 | 51.200 | 27.648 | 0.256 | **3.200** | 0.000 | 0.256 |
| 32 | 76.800 | 32.896 | 0.000 | **5.120** | 0.256 | 0.128 |
| 128 | 119.040 | 54.016 | 0.000 | **5.376** | 0.256 | 2.560 |
| 256 | 142.464 | 66.048 | 0.000 | **9.344** | 0.256 | 4.864 |

Interpretation MEASURED: counter resets and small-M final work are not the constant. The useful small-M targets are table rebuild and barrier/tail wait, not another first-stage prefetch. WGS additionally has gather/ranges before the first TMA and larger final/barrier tails. These are CTA-wait durations, not proof that the atomic barrier instruction itself is expensive; slow CTAs determine the tail.

### Route-table interface for decode fusion (stable)

- Both `cand_const_route1.py` and `cand_const_tinyready.py` keep `route(const Params&, Smem&)` and the existing `topk_ids` / `lo` / `nloc` / `M` inputs. A decode producer may replace those inputs with top-8 results while keeping the table-build call boundary.
- Downstream outputs and ordering are unchanged: `jE/jS/jC`, `njF/njS`, `ent`, `pos`, `cnt`, `off`, and `eid`; experts stay ordered by expert id and entries within an expert by original route index, including duplicate routes. MID and WGS retain the generic route.
- route1 alone does **not** initialize `S.wc`; a repository-wide use check found no reader outside the generic route. Do not make `S.wc` a new fusion input/output without noting that change. There is no adopted interface change.
- route1 is nevertheless **REJECTED for performance** (job 0292 below); it is not the frozen base. tinyready leaves routing tables untouched and changes only synchronization after them.

## A/B verdicts (MEASURED, five A/B + five A/A blocks, 24 reps, exact hard5 base)

- `0290-kimi-moec-fast3ab`, FAST1=3: aggregate B/A **1.0051 [1.0018, 1.0083]**, A/A ±0.27% — **REAL LOSS / REJECT**. bs8 1.0145, bs16 1.0092, bs32 1.0047, bs256 1.0046 are REAL LOSS; bs1 NOISE; bs128 shows 0.9943 but cannot offset the regressions. Full log: `results/0290-fast3.log`.
- `0292-kimi-moec-route1ab`, one-warp table: aggregate **1.0056 [1.0032, 1.0080]**, A/A ±0.34% — **REAL LOSS / REJECT**. bs8 1.0131, bs16 1.0099, bs32 1.0074, bs256 1.0058 are REAL LOSS; bs1 NOISE; bs128 0.9955. Full log: `results/0292-route1.log`. The SASS reduction alone did not produce an adoptable speedup.
- `0294-kimi-moec-wgspreab`, exact-plan WGS preissue: aggregate **1.0064 [1.0048, 1.0079]**, A/A ±0.41% — **REAL LOSS / REJECT**. bs8 1.0138, bs16 1.0098, bs32 1.0086, bs256 1.0052 are REAL LOSS; bs1 and bs128 NOISE. Full log: `results/0294-wgspre.log`. Repo-side JSON outputs were lost in the VM restart; the VM job logs were preserved locally instead.
- `0320-nw-kimi-moec-tr-ab`, tiny per-expert readiness: aggregate **1.0033 [1.0007, 1.0060]**, A/A ±0.55% — aggregate NOISE, but **bs8 1.0104 [1.0085, 1.0122] and bs16 1.0083 [1.0075, 1.0091] are REAL LOSS, so REJECT / DO NOT FREEZE**. bs1/32/128/256 NOISE. Full log: `results/0320-tinyready-ab.log`.
- `0330-kimi-moec-readyall-ab`, tiny+WGS readiness: aggregate **1.0059 [1.0044, 1.0073]**, A/A ±0.14% — **REAL LOSS / REJECT**. bs8 1.0206, bs16 1.0084, bs32 1.0047, bs256 1.0040 are REAL LOSS; bs1 NOISE; bs128 0.9955 is a REAL WIN but cannot offset regressions. Full log: `results/0330-readyall-ab.log`. This ran before the WS-helper generation fix, so it is not a correctness validation of the fixed bytes; the performance verdict already rejects the design.
- `0364-kimi-moec-wgsbalance`, fitted phase-B cost table: aggregate **1.0041 [1.0030, 1.0052]**, A/A ±0.39% — **REAL LOSS / REJECT**. bs8 1.0138, bs16 1.0106, bs32 1.0064 are REAL LOSS; bs1/256 NOISE; bs128 0.9961 is a REAL WIN but cannot offset regressions. Full log: `results/0364-wgsbalance.log`. Stop cost-weight iteration here.

## Work log

- H200 devbox was READY for jobs 0285/0290/0292/0294. Phase 0 completed and is tabulated above. An earlier broad-lab driver (`0278`) omitted PRMTSC in an extra diagnostic build and was replaced; `0288` was cancelled while queued because 0285 subsumes it. Neither is kernel evidence.
- Static inspection MEASURED: small-M builds already preissue two units before routing, overlap early top-k loads with mbarrier init, use skinny-only fat-free `run_phase`, and preload final route weights before the grid barrier. Do not claim those existing mechanisms as new fixes.
- SASS footprint MEASURED on the H200 judge toolchain: hard5 TINY/TINY2/MID `moe_fused` = 86,528 / 87,296 / 86,784 B; WGS = 378,112 B. route1 TINY = 80,256 B (−7.2%), but its A/B is a REAL LOSS.
- FAST1=3 lab md5 `ba0eafe792a6a5a6baa0d23b8870e8bc`; one-warp route lab md5 `14ca95ae914d4078e53f5734504f65d7`. Both rejected above.
- `cand_const_wgspre.py` md5 `49f0864f36518da3d75d3d98e3043551`: WGS weight producer computes exact ranges and preissues three stages during x gather; barrier 7 includes both producers and is non-aligned. H200 CPU-lane WGS compile passed; job 0294 is a REAL LOSS and the hunk is rejected.
- `cand_const_tinyready.py` current lab md5 `78fe60d9b01d9c2e3b9d4717d487ef9b`: per-CTA launch tickets, alternating doneA/doneB generations, per-expert phase-B readiness instead of the tiny final grid barrier. WGS retains its grid barrier. Source audit confirms the new counters occupy `scratch[0]` before `xready` without overlap. Local CUDA 13.4 initially caught an `other` shadowing error (fixed in this md5). The serial rebuild then reached ptxas successfully for all five CUDA variants: TINY/TINY2 142 regs, MID 141, WGS 96, no spills in those scored variants. Full local `load_inline` remains blocked by the local PyTorch C++17 `List_inl.h` wrapper error; this is not a full build/correctness pass. Logs and SASS: `constant/results/build_tinyready/`.
- `cand_const_readyall.py` current md5 `d12998770bb0f312353700ae365145c0` includes the WS-helper generation fix but remains REJECTED by 0330's pre-fix A/B; no rerun is justified without a new performance idea. `cand_const_tinyfix.py` md5 `8ae8eaa6596d348bbc804a0622f2ba1f` is the validation copy for that fix (`0351`).
- The devbox paused at the daily cap, then reopened. `0320` and `0330` are rejected above. `0321` timed out after M=1; `0327` was cancelled. `0343` then proved the defect: generation 1 doneA was 0/512 (`results/0343-debugready.log`). The helper inherited the base Params pointer before compute selected the launch generation. It now selects `p.doneA + (S.gen & 1) * 128` after its first join. `0351` is full changing-input SOAK_ALL_OK with M=385 and the zero tail (`results/0351-tinyfix.log`), validating that fix.
- `0353` WGSFIT measured five cold replays at bs32/128/256 (`results/wgs_fit_records.json`, `results/0353-wgsfit.log`). Pooled phase-B fitted stage costs normalized to N=8=95 are 95/107/115/125/133/144/157/174 (unmeasured nt6/8 retained). This is the `cand_const_wgsbalance.py` md5 `08b44b4284697c6e1bc7c285131d970c` hunk, queued as `0364-kimi-moec-wgsbalance`. bs32 is N=8-only and should be unchanged; the target is the phase-B spread at bs128/256.
- Opus reports decode-only WGS time 9–25 us above the standalone fit at T≥32 (CLAIMED from orchestrator / `problems/decode_layer/rebase/ROOFLINE_np2b.md` §14). Keep that investigation after the standalone constant. Routing-fusion interface is documented above.

## Final status

- **No frozen candidate and no `okc check` id.** FAST1=3, one-warp routing, WGS preissue, tiny readiness, all-shape readiness, and fitted WGS costs all failed the paired A/B adoption rule.
- The WS-helper generation defect is understood and fixed in tinyfix/readyall; `0351` proves the fix with full changing-input SOAK_ALL_OK and M=385. That correctness fix does not rescue the rejected performance designs.
- No jobs owned by this lane remain. No `okc check`, submit, or withdraw was used. If resumed, use a new mechanism rather than more cost-weight guesses; the measured target remains the phase-B CTA spread and grid-barrier wait documented above.

## 2026-10-28 16:40 UTC — rerun 0392 HUNG on route1 (MEASURED), cancelled
- `0392-nw-notpellew-moe-rerun` (fixed vj_ab, md5 6b35cb9b) reached `AB_CHECK A bs1 ok=True` for route1 block 0 at 14:18 and then made no progress for 2h19m, GPU at 100% (0381 timed out at 30 min the same way). With the old tool bug, B was never actually route1, so **route1 had never run before**. Treat route1 as having a real hang (deadlock/spin on a never-satisfied wait) at bs1 or the first B shape. It stays REJECTED, and the old 0292 numbers are void anyway.
- The remaining rerun arms (fast3, wgspre, tinyfix, readyall, wgsbalance, h5_nofence) did NOT run. Requeue them without route1, with a per-block timeout, so one hang can't hold the box for hours.
- Infra: `remote_dev.sh cancel --force` killed the job's shell but left the in-container python (pid 3446256, 16 GB) on the GPU; it had to be removed with `sudo docker exec okc_dev pkill -9 -f ...`. Fix cancel to kill the container process group.

## 2026-10-28 17:20 UTC — fixed-tool reruns 0412 (MEASURED; first valid verdicts for these arms)
vj_ab md5 6b35cb9b (AB_B_PATH honoured, B path printed per arm), 5 blocks × 24 reps, A = cand_const_base (= submitted hard5 b5569bc7), A/A per arm. B outputs match A exactly at every shape.
| arm | B file | geomean B/A [95% CI] | A/A band | per-shape REAL | verdict |
|---|---|---|---|---|---|
| wgsbalance | cand_const_wgsbalance | 1.0017 [0.9991, 1.0043] | ±0.19% | bs128 WIN 0.9941, bs256 LOSS 1.0132 | REJECT (bs128-only dispatch ≈ +0.1% geomean, not worth it) |
| fast3 | cand_const_fast3 | 1.0031 [1.0022, 1.0039] | ±0.17% | LOSS bs8 1.0076, bs16 1.0036, bs32 1.0020 | REAL LOSS, REJECT |
| wgspre | cand_const_wgspre | 1.0033 [1.0020, 1.0046] | ±0.33% | LOSS bs256 1.0098, bs32 1.0052 | REJECT |
| tinyready | cand_const_tinyfix | 1.0078 [1.0065, 1.0090] | ±0.43% | LOSS bs1 1.0184, bs8 1.0245 | REAL LOSS, REJECT |
| readyall | cand_const_readyall (d1299877) | — | — | **HANG**: block 0, B check at bs32 never returned (>3 min, GPU 100 %; bs1/8/16 B/A 1.0225/1.0255/1.0058 before it) | REJECT; a real hang in the fixed bytes; design exists only in this file |
| route1 | cand_const_route1 | — | — | **HANG** at bs1 B (0392) | REJECT |
| h5_nofence | rebase/cand_vj_h5_nofence | not this job | | | measured on `0419` and `0421`; see the 17:31 section |
Conclusion: every constant-lane design scored here is a loss or has no completed JSON. The constant lane is CLOSED; the old 0292/0330/… verdicts are void (tool bug) but the conclusion is the same.

## 2026-10-28 17:31 UTC — second exclusive-lane rerun (`0421`) and hard5 no-fence (`0419`, `0421`)

Fixed `vj_ab.py` md5 `6b35cb9b782eaa47ebb95681ee1d6aa9` (`VJ_AB_KEEPS_B` printed). Five blocks, 24 reps, exclusive lane, host `computeinstance-e00vwce8ptjwj23dad`. Ratio is B/A. Adopt only a REAL WIN with no scored-shape REAL LOSS.

`0421-nw-notpellew-moe-rerun3` rc 0, 17:27:59Z–17:31:01Z, timeout 9000. The box copy of `run_rerun_ab.sh` skipped `route1` and `readyall`. Constant-arm A is `cand_const_base.py` (md5 `b5569bc70a0da5ef1d3fef82457d7996`, same bytes as `rebase/cand_vj_hard5.py`). A/A anchor `okc_moe_w4a16_constaa_`. `0412` (17:13:26Z–17:19:20Z) is the first exclusive-lane measurement of the same four arms; its adoption decision matches `0421`. JSON written at 16:40–16:45Z while `0393` held the GPU was overwritten by `0412` and is not a verdict.

| arm | B | geomean B/A [95% CI] | A/A band | per-shape REAL | verdict |
|---|---|---|---|---|---|
| wgsbalance | cand_const_wgsbalance | 1.0019 [1.0000, 1.0039] | ±0.09% (A/A geo 1.0004) | WIN bs128 0.9945 [0.9921, 0.9969], WIN bs32 0.9985 [0.9972, 0.9997], LOSS bs256 1.0121 [1.0097, 1.0145]; bs1/bs8/bs16 NOISE | NOISE aggregate, REJECT |
| fast3 | cand_const_fast3 | 1.0024 [1.0002, 1.0046] | ±0.16% (A/A geo 0.9998) | LOSS bs8 1.0069 [1.0038, 1.0100], LOSS bs16 1.0038 [1.0028, 1.0047], WIN bs128 0.9964 [0.9932, 0.9996]; bs1/bs32/bs256 NOISE | REAL LOSS, REJECT |
| wgspre | cand_const_wgspre | 1.0035 [1.0022, 1.0048] | ±0.50% (A/A geo 1.0027) | LOSS bs32 1.0054 [1.0031, 1.0077], LOSS bs256 1.0090 [1.0059, 1.0121]; bs1/bs8/bs16/bs128 NOISE | NOISE aggregate, REJECT |
| tinyready | cand_const_tinyfix | 1.0082 [1.0056, 1.0107] | ±0.42% (A/A geo 0.9993) | LOSS bs1 1.0226 [1.0154, 1.0298], LOSS bs8 1.0232 [1.0195, 1.0270]; bs16/bs32/bs128/bs256 NOISE | REAL LOSS, REJECT |

`0412` agrees on those four REJECT decisions. Shape tags that are not the same on both runs: wgsbalance bs32 is NOISE on `0412` (1.0008 [0.9980, 1.0037]) and REAL WIN on `0421`; fast3 bs32 is REAL LOSS on `0412` (1.0020 [1.0005, 1.0035]) and NOISE on `0421`; fast3 bs128 is NOISE on `0412` and REAL WIN on `0421`. bs256 REAL LOSS on wgsbalance and wgspre, bs8/bs16 REAL LOSS on fast3, and bs1/bs8 REAL LOSS on tinyready are on both runs.

`h5_nofence`: A `rebase/cand_vj_hard5.py`, B `rebase/cand_vj_h5_nofence.py` md5 `263ac69ad01f0aea88fd71be6878c5fa`, A/A anchor `okc_moe_w4a16_v216h5aa_`. Two exclusive runs, both rc 0. Do not collapse them: the bs256 tag differs.

| job | window | geomean B/A [95% CI] | A/A band | per-shape REAL | verdict |
|---|---|---|---|---|---|
| `0419-nw-notpellew-h5nofence` (`ONLY_ARMS=h5_nofence`) | 17:26:49Z–17:27:25Z | 1.0003 [0.9991, 1.0015] | ±0.22% (A/A geo 1.0004) | WIN bs128 0.9953 [0.9924, 0.9982], LOSS bs256 1.0044 [1.0014, 1.0076]; bs1/bs8/bs16/bs32 NOISE | NOISE aggregate, REJECT |
| `0421` (same pair, after the four arms) | 17:30:25Z–17:31:01Z | 1.0011 [0.9994, 1.0028] | ±0.36% (A/A geo 1.0016) | none; bs256 1.0036 [1.0001, 1.0072] is NOISE because 0.36% does not clear the ±0.36% band | NOISE, not adopted |

Not measured, so no verdict:

- `route1`: no JSON. `0381` rc 124 and `0392` rc 143 both stopped after `AB_CHECK A bs1 ok=True` with no B check. `0392` ran 14:18:06Z–16:37:48Z and was force-cancelled (cancel file, rc 143), not preempted (not rc 96). The box script leaves this arm commented.
- `readyall`: no JSON. On `0412`, block 0 printed medians bs1 1.0225, bs8 1.0255, bs16 1.0058, then `AB_CHECK A bs32`, then the job was force-cancelled at 17:19:20Z (cancel file, rc 143, "no exit record: killed?"). That arm had been running since 17:15:52Z. The 17:20 "HANG" line is that gap plus the missing B check; the process was killed, so it was not observed to never return. Those three medians are one block, not a scored verdict. The box script leaves this arm commented.
- 17:31 UTC confirmation `0421` (same script, route1/readyall skipped): wgsbalance 1.0019 NOISE (bs256 LOSS), fast3 1.0024 REAL LOSS, wgspre 1.0035 NOISE (bs256/bs32 LOSS), tinyready 1.0082 REAL LOSS: the 0412 verdicts repeat. **h5_nofence vs hard5: 1.0011 [0.9994, 1.0028] NOISE** (A/A ±0.36%), so removing hard5's consumer fences buys nothing measurable, and fence stress 0393 shows no-fence is unsafe. Keep the fences.

## Reruns with fixed vj_ab.py (2026-10-29) — consolidated table

Every A/B in this lane before 2026-10-28 11:00Z ("A/B verdicts" above) ran with a tool whose `run`
mode dropped a caller-exported `AB_B_PATH`, so B was `rebase/cand_vj_hard2.py` and the candidate was
never loaded. The table below is the fixed-tool replacement (`vj_ab.py` md5 `6b35cb9b782eaa47ebb95681ee1d6aa9`,
`VJ_AB_KEEPS_B` printed, B path echoed per arm). Protocol unchanged: 5 blocks x 24 reps, CUDA-graph
replay with a 256 MB L2 flush, exclusive lane, ratio B/A, `dev/tools/abstat.py` verdict.

A = `cand_const_base.py` md5 `b5569bc70a0da5ef1d3fef82457d7996` (byte-identical to `rebase/cand_vj_hard5.py`).
A/A anchor `okc_moe_w4a16_v216h5_` -> `okc_moe_w4a16_constaa_` (per arm). Jobs: `0421-nw-notpellew-moe-rerun3`
(17:27:59Z-17:31:01Z, rc 0; numbers below), `0412` (17:13:26Z-17:19:20Z; same decisions), `0419`+`0421`
for the no-fence twin. JSON under `constant/results/rerun/` and `rebase/ab_hard5/rerun/`.

| candidate | geomean B/A [95% CI] | A/A band | per-shape REAL WIN / LOSS | verdict |
|---|---|---|---|---|
| fast3 (`cand_const_fast3.py`) | 1.0024 [1.0002, 1.0046] | ±0.16% (A/A geo 0.9998) | LOSS bs8 1.0069 [1.0038, 1.0100], LOSS bs16 1.0038 [1.0028, 1.0047], WIN bs128 0.9964 [0.9932, 0.9996]; bs1/bs32/bs256 NOISE | **REAL LOSS — REJECT** |
| route1 (`cand_const_route1.py`) | — no JSON | — | — | **NO VERDICT**: hangs in the candidate's first bs1 launch. `0381` rc 124 at the 30 min cap, `0392` 14:18:06Z-16:37:48Z force-cancelled; both stop right after `AB_CHECK A bs1 ok=True` (A was fine, B never returned). Unmeasurable as written; REJECT stands on that, not on `0292` |
| wgspre (`cand_const_wgspre.py`) | 1.0035 [1.0022, 1.0048] | ±0.50% (A/A geo 1.0027) | LOSS bs32 1.0054 [1.0031, 1.0077], LOSS bs256 1.0090 [1.0059, 1.0121]; bs1/bs8/bs16/bs128 NOISE | **NOISE aggregate, two real regressions — REJECT** |
| tinyready (`cand_const_tinyfix.py`) | 1.0082 [1.0056, 1.0107] | ±0.42% (A/A geo 0.9993) | LOSS bs1 1.0226 [1.0154, 1.0298], LOSS bs8 1.0232 [1.0195, 1.0270]; bs16/bs32/bs128/bs256 NOISE | **REAL LOSS — REJECT** |
| readyall (`cand_const_readyall.py`) | — queued | — | `0412` block 0 only: bs1 1.0225, bs8 1.0255, bs16 1.0058, then killed mid-block | **NO VERDICT YET** — `nw-notpellew-moe-readyall` in `h200/next_window/queue.txt` (`run_readyall_rerun.sh`: 7 min block-0 probe, then the full 5x24 arm) |
| wgsbalance (`cand_const_wgsbalance.py`) | 1.0019 [1.0000, 1.0039] | ±0.09% (A/A geo 1.0004) | WIN bs128 0.9945 [0.9921, 0.9969], WIN bs32 0.9985 [0.9972, 0.9997], LOSS bs256 1.0121 [1.0097, 1.0145]; bs1/bs8/bs16 NOISE | **NOISE aggregate, bs256 regression larger than the wins — REJECT** |
| h5_nofence vs hard5 (`rebase/cand_vj_h5_nofence.py`) | `0419` 1.0003 [0.9991, 1.0015]; `0421` 1.0011 [0.9994, 1.0028] | ±0.22% / ±0.36% | `0419` WIN bs128 0.9953, LOSS bs256 1.0044; `0421` none (bs256 1.0036 inside the band) | **NOISE — not adopted** (two runs, both rc 0; bs256 tag differs, keep both) |

Reading rules used here, unchanged from the lane: adopt only a REAL WIN whose CI clears 1 by more than
the A/A band and which has no scored-shape REAL LOSS. Nothing in the table qualifies, so the lane's
conclusion does not move: **no constant-lane design is adopted, no freeze, no `okc check`.**

Two corrections to earlier notes in this file:
- `readyall` was labelled a HANG at 17:20 and walked back at 17:31. It is still unmeasured; the queued
  job is the cheap way to settle it (a 7 min probe distinguishes "stalled" from "slow" without a wedge).
- `route1`'s hang is a property of the candidate, not of the tool: the tool's A side (base) completed its
  bs1 check in both jobs, and `prepare` for both sides finished before that. So `0292`'s 1.0056 was never a
  measurement of route1 at all, and no rerun of `0292` is possible until the one-warp table build is fixed.
