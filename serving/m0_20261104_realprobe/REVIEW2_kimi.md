# Independent round-2 delta review — M0d single-H200 realprobe

Review written 2026-11-04T12:04:07Z after `date -u`.

**Verdict: BLOCKED for this exact round-2 batch. Do not spend the approved H200 session on this seal yet.**

The blocking defect is still the batch's decision layer, not a newly demonstrated defect in frozen M0d. The original adversarial cases now pass, but new must-FAIL cases against the genuinely complete control show that `rp_summary.py` still returns **0 / `REALPROBE NO BLOCKER; COMPLETE`** for contradictory producer verdicts, a wrong-variant Q4 row, and contradictory Q5 build metadata. That violates `PREREG_v2.md:74-78` and can promote evidence that is not the claimed M0d evidence.

Q3 is safely excluded from the first-check go/no-go, but it is still not an exact serving front end: it rounds the stream before the pre-FFN norm, whereas SGLang norms the FP32 residual stream and rounds afterward. Its native-router substitution can also differ from JIT beyond ties. These are secondary to the fail-open summary because Q3 is explicitly a conditional, report-only proxy.

The frozen serving patch was not changed: md5 `d3dc7926f67935872d8a0234ffd25c6b` was re-asserted. The requested round-2 hashes also matched: `PREREG_v2.md` `189692f5185ab3d352a041c21e000844`, `PINS_v2.md5` `5ef1595adc4f3d2ee9469cc90ea37ec7`, and `MD5SUMS_v2` `1d31e7eefa7efaf3ed402435e570e535`.

## Scope and reproduced checks

`RP` below means `serving/m0_20261104_realprobe`; `M` means `serving/m0_20261103/out_m0d/overlay/python/sglang/srt/layers/moe/muse_spark_fast_moe.py`.

**MEASURED (local CPU/source):**

```text
md5sum -c --quiet RP/PINS_v2.md5
(cd RP && md5sum -c --quiet MD5SUMS_v2)
  both passed

python3 -B -I RP/tests/fixtures_cpu.py
  FIXTURES 104/104 OK (no --live network test)
python3 -B -I RP/tests/reviewers_regress.py
  REVIEWERS_REGRESS 42/42 OK
bash RP/tests/judge_image_cpu.sh
  JUDGE_IMAGE_CPU 28/28 OK (CPU only, --pull=never, no network)
python3 -B -I /tmp/realprobe_kimi_must_fail.py
  16/17 behaved as required; the one FAIL-OPEN is the old, intentionally inverted
  all-stock-Q5 expectation. This script uses round 1's partial control, so its
  nonzero results alone do not prove closure.
python3 -B -I /tmp/realprobe_kimi_r2_must_fail.py
  NEW_MUST_FAIL 1/12 behaved as required; 11 fail-open
```

The new script imports the same `complete_tree`, `mutate`, and `summarize` helpers used by `tests/reviewers_regress.py`, applies every mutation to the complete control, and removes each temporary result tree. Its source remains at `/tmp/realprobe_kimi_r2_must_fail.py` for reproduction.

No VM, box, GPU execution, `okc`, install, child agent, git write, external network request, or token use was used. The only repository file written by this review is this one. No sm_90a result is claimed from the CPU fixtures.

## Findings, ranked by severity

### R2-1 — HIGH / BLOCKER: the summary is still not fail-closed for contradictory and wrong-arm evidence

**MEASURED (source + complete-control reproduction).** `stage_state` accepts any exit-0 record whose verdict is not `CRASH` (`RP/box/rp_summary.py:136-137`). Q1, Q2, and Q3 re-derive their raw rows but never cross-check the producer's stage verdict (`:319-407`, `:422-499`, `:519-594`). Q4 checks metrics and keys but not that each row is the candidate `variant == "m0d"` (`:607-631`, `:640-657`). Q5 never cross-checks the producer's `build_failure_ranks` aggregate (`:192-256`). These are direct counterexamples to the sealed statements that producer verdicts/lists are cross-checked and disagreements are INVALID (`PREREG_v2.md:14,74-78`).

Each of these complete-control mutations returned **rc 0 with no blocker, invalid, incomplete, or fetch-stop entry**:

| mutation | evidence consequence |
|---|---|
| Q1 `verdict="INCOMPLETE"` with all 32 raw items clean FAST | contradictory producer verdict promoted to COMPLETE |
| Q2 `verdict="INCOMPLETE"` with all 60 layers measured | same |
| Q3 `verdict="INCOMPLETE"` with all 32 ranks clean FAST | same |
| first Q4 case changed to `variant="m0c"` | a control-arm row accepted as M0d evidence |
| Q5 `build_failure_ranks=[0]` with all raw ranks clean | contradictory producer aggregate accepted |
| extra `-DOKC_NW=32` in a Q1 or Q5 define tuple | not the exact frozen define pair, yet accepted (`rp_summary.py:223-228,308-316` only checks selected flags) |
| wrong Q1 or Q5 forward shape | forward evidence not validated beyond T and nonfinite count |
| Q3 per-rank `local_routes` removed from every case | promised route-density evidence absent, yet COMPLETE |
| Q3 layer-sum `ranks` inventory removed | eight-rank provenance absent, yet COMPLETE |

Reproduce with:

```bash
python3 -B -I /tmp/realprobe_kimi_r2_must_fail.py
# OK complete control passes: rc=0
# FAIL-OPEN ... (11 cases, each rc=0)
# NEW_MUST_FAIL 1/12 behaved as required; 11 fail-open
```

**Concrete failure scenario (MEASURED for acceptance; CLAIMED for the decision consequence):** a stale or incorrectly labelled producer record says Q1/Q2/Q3 is INCOMPLETE, or a Q4 control-arm row is present, while the other raw fields look clean. The report says NO BLOCKER; COMPLETE and authorizes the diagnostic first check on evidence that the pre-registration says must be rejected. The current normal producers set the expected variant and verdicts, so these fixtures do not allege that every ordinary run spontaneously corrupts records; they demonstrate that the final safeguard does not enforce its own malformed/contradictory-evidence contract.

**Required before running:** reject contradictory Q1/Q2/Q3 producer verdicts and Q5 aggregates; validate Q4 variant/class/stock identity; compare exact frozen define tuples; require the declared forward shapes and Q3 route/rank fields; then re-run these complete-control cases. The original R1/RP-S1 cases must remain green.

### R2-2 — MEDIUM: Q3 has the right width switch, but not the exact serving stream or routing numerics

**MEASURED (source + CPU numerical check).** The round-2 width rule is genuinely SGLang's: `_use_split_bf16_router` returns false through T=8 and true above it on SM90 (`serving/sglang/python/sglang/srt/models/muse_spark.py:245-253`), and `front_end` calls FP32 `gate(h.float())` below the switch and `gate.forward_split2(h)` above it (`RP/box/realprobe.py:953-961`). The split path is the real BF16 hi/lo decomposition with FP32 accumulation (`models/muse_spark.py:272-289`). The pre-expert projection uses the real dispatcher; with default `auto` on SM90 it falls through to `F.linear` (`layers/quantization/unquant.py:298-375,421-463`). M0d and all stock arms still receive identical `(x, ids, tw)` (`realprobe.py:1135-1147`).

Two fidelity problems remain:

1. **The pre-FFN norm input is rounded at the wrong point.** The probe computes `h = pre_ff(s.to(bfloat16))` (`realprobe.py:948-956`). SGLang's native fused boundary norms `new_stream` in FP32 and only then casts the normalized output to BF16 (`kernels/ops/muse_spark_v12/fused_norm_residual.py:258-266`); no `pre_norm_dtype` is supplied by the ordinary decoder call (`models/muse_spark.py:1074-1085`). Thus `PREREG_v2.md:100-106` is wrong to describe the probe as the boundary's torch reference on a BF16 input stream.

   A CPU check using the same `F.rms_norm` operation found this is not merely formal:

   ```text
   x: torch.randn(2, 8192, fp32), w: torch.randn(8192, bf16), seed 7
   a = rms_norm(x.to(bf16), w)
   b = rms_norm(x, w).to(bf16)
   bf16_elements_differ 4379 of 16384; max_abs 0.03125
   ```

   Reproduction used `.venv-judge/bin/python` and no GPU. The warning about mixed FP32 input/BF16 weight only confirms the unfused CPU path; it does not change the BF16 mismatch.

2. **`forward_native` is not established as a bit-faithful JIT stand-in.** Native uses `torch.sigmoid`, `torch.topk`, and `topk_scores.sum` (`fused_muse_spark_routing.py:940-988`). JIT deliberately uses Triton-style approximate sigmoid and accumulates selected scores sequentially in its top-k loop (`kernels/jit/csrc/muse_spark_v12/routing.cuh:47-50,218-266`). Different sigmoid rounding can change a near-boundary expert, and different score summation can change route weights even with identical IDs. `PREREG_v2.md:111-113` discloses JIT substitution and possible tie ordering, but not these non-tie numerical differences.

The proxy stream, omitted attention/residual boundary, serial FP32 eight-rank sum before `post_expert_proj`, and non-real activation/load distribution are already disclosed at `PREREG_v2.md:108-116`.

**Failure scenario (CLAIMED):** BF16-before-norm or native sigmoid rounding changes a top-8 boundary expert. Q3 then measures a different route set and local load from the judge; even with the same IDs, native route-weight rounding can alter the paired expert outputs from the JIT route.

**What Q3 may say:** a clean result establishes only that M0d and stock are close relative to stock A/A on these declared proxy streams, native routes, and real weight slices. A poor result is a genuine paired M0d-versus-stock discrepancy on those same proxy inputs and merits investigation, but has no pre-registered pass/fail threshold. Neither outcome estimates judge agreement, exact-token flips, or first-check success. `PREREG_v2.md:92-98` correctly bars all of those uses and forbids choosing a threshold after seeing data. This finding is therefore not an independent blocker if Q3 stays report-only; it is a limit on the fidelity claims and on B1/B2 interpretation.

### R2-3 — LOW: the independent watchdog does not cover the pre-arming launcher section

**MEASURED (source).** The watchdog is armed only at `RP/box/run_realprobe.sh:138`, after pins, host preflight, result/tree/scratch creation, overlay copying, and hash checks (`:39-137`). Most potentially slow commands have individual `bounded` wrappers, but the pre-arming section also has unbounded small-file overlay copies and hash work (`:84-92`). The later GPU-lock wait at `:154-155` is after the watchdog is armed and is not part of this gap.

**Failure scenario (CLAIMED):** a pathological filesystem stall before line 138 can outlast the advertised internal 38-minute guarantee without the watchdog existing to terminate it. The approved operator fuse remains the outer guard, and VM price/start/stop duties are accepted operator responsibilities, so this is not a new budget blocker. The tested stage/cleanup watchdog path itself passed D5/D6.

## Direct answers on serving flow and viability

### Q1 admission and B3

**MEASURED (source + judge-image CPU integration).** For each rank, layer 1 starts with an empty `_FULL_TEST_PASSED` and runs the full sweep (`RP/box/realprobe.py:893-895`; `M:4149-4153`). A FAST layer-1 item records its own define key, and later layers on that same rank receive exactly that key (`realprobe.py:895-900,914-916`). Matching keys run the short sweep; a different key or a layer-1 fallback runs full again, matching `M:4149-4153`. The `first` dictionary is per rank, so different rank outcomes do not contaminate one another. Judge-image J24/J26 exercised both the FAST-key path and the layer-1-fallback/full-again path; all 28 image checks passed.

B3 is now tied to the mode serving actually ran, not to the forced full recomputation: only layer 1 requires full in the summary, later FAST items use their recorded short/full admission mode, and extra full-only failures on later layers are report-only (`rp_summary.py:339-352,379-395`).

This is faithful for the **sampled layer sequence with the recorded initial state**. It is not whole-process serving coverage: `_GIVE_UP` is cleared per item (`realprobe.py:826`), the other 56 NVFP4 layers are not prepared, and the judge environment can differ. A sampled layer can therefore pass here and fall back on the judge because an unsampled earlier layer latched `_GIVE_UP`, an unsampled scale byte selected another build, or the judge's build environment differs. If layer 1 itself has a build/deadline latch, later layers can also pass in Q1 after the probe clears that latch, but the layer-1 B3/B6 already stops the first check. A later-layer B3 under the same recorded layer-1 state and environment has the correct short/full direction; the old systematic forced-full false blocker is removed.

### Can a correct run pass?

**MEASURED (source/fixture): yes structurally; native execution remains unverified.** The sealed and produced inventories align:

- Q1: layers `(1,59,2,31)` x eight ranks, 19 full-replay labels and forwards T1/8/256 (`realprobe.py:61-64,345-406,839-843`; `rp_summary.py:38-49`).
- Q3: 46 cases per rank (44 R/E widths plus two isolation) and 44 sums per fully measured layer (`realprobe.py:55-58,1135-1156`; `rp_summary.py:50-53`).
- Q2: 60 layers x eight rank guards and scale records, with matching header constants (`realprobe.py:1164-1282`; `rp_summary.py:503-506,519-594`).
- Q4: the same 13 prepare blocks, 322 cases, and 28 soaks of 300 queued replays, K=8, three synced (`realprobe.py:59-60,1300-1308,1351-1379`; `rp_summary.py:55-62,598-699`). The Q4 bounds match `m0_box.py:98-101,146-147`.
- Q5: eight unique ranks and forwards T1/8/32/256 (`realprobe.py:527-539`; `rp_summary.py:202-250`); stock warm-up has the same nine widths (`realprobe.py:755-764`; `rp_summary.py:63,266-273`).

The genuinely complete control exits 0. I found no inevitable producer/summary schema mismatch that would force every correct native run to INVALID or INCOMPLETE. R2-1 is instead about incorrect records being accepted.

### Slow download and time plan

**MEASURED (arithmetic from sealed plan/caps):** the plan is 2,241 items / 40.572465152 GB; Q1 expert slices are 28.991029248 GB. At 100/50/30/20 MB/s, all Q1 expert bytes take about 4.8/9.7/16.1/24.2 minutes and the full plan 6.8/13.5/22.5/33.8 minutes. Q1's 660-second cap therefore becomes incomplete at sufficiently slow rates; Q2's sample is whatever arrived when the fetcher is stopped, as pre-registered. The fetch deadline is `STAGE_END - 600` (`run_realprobe.sh:156-158`), and missing data cannot pass the exact inventories.

The non-parallel nominal stage caps total 2,280 seconds, while stages must finish in 2,130 seconds (`run_realprobe.sh:33-34,173-195`). Thus not every stage can consume its nominal cap; later stages become SKIPPED/INCOMPLETE. The claimed approximately 18-19-minute normal launcher path fits, but is not measured on this batch. The claimed approximately 42-GPU-minute worst case includes about four minutes outside the 38-minute launcher and remains within the approved 30-45-minute session only with the operator's boot/sync/fetch/stop fuse.

### Eight ranks on one 80 GB GPU

**MEASURED (source arithmetic); CLAIMED (actual native headroom):** the parent now generates the full synthetic layer once and writes rank-sized raw slices (`realprobe.py:460-496`), avoiding round 1's eight simultaneous full-board generators. Each rank loads one approximately 0.844-GiB native slice and creates one real-layer copy before the barrier (`:511-515`), then the hook builds the packed bank. The per-rank scratch is approximately 0.15 GiB from `_make_scratch` (`M:3536-3549`), consistent with the pre-registration's approximately 4.5-GiB per-rank estimate including context and FP64 oracle transients.

The parent clears its generation cache before the race, requires 48 GiB free, polls NVML throughout, and requires the peak in the summary (`realprobe.py:674-683`; `rp_summary.py:244-250`). Eight times approximately 4.5 GiB is about 36 GiB, so the gate is reasonable on this arithmetic. Actual coincident peak, compiler behavior, and 80 GB headroom are not locally measurable. An OOM or absent peak is INCOMPLETE, never a pass.

### `q5nonroot`

**MEASURED (source):** it uses the host UID/GID with `HOME=/nonexistent` in the same long-lived container (`run_realprobe.sh:165-166,195`), and records fallback/stall/crash and duration (`realprobe.py:574-602`). It is informative only about that specific non-root, unwritable-home scenario. The judge's user, mounts, writable cache, CPU quota, and image policy are unknown, so it cannot predict judge success or failure. Keeping it report-only is appropriate and does not close the judge-environment question.

### Post-data choices in `PREREG_v2`

**MEASURED (document/source):** I found no numeric threshold or case selection left to choose after seeing results. Q3 has no threshold and cannot feed first-check go/no-go; Q2's time-limited sample is fixed as “what arrived”; Q1's SC6-key assumption when layer 1 is unmeasured is recorded and the overall result is INCOMPLETE; non-root is report-only; B1-B6, INCOMPLETE, and INVALID are predeclared. The final human decision remains with T3/Yannic as intended. R2-1 is an implementation failure to enforce those sealed rules, not a hidden post-data choice in the document.

## Closure status of every round-1 finding

| finding | round-2 status |
|---|---|
| Kimi R1 / Sol RP-S1 — fail-open summary | **NOT CLOSED (R2-1).** The original cases are rejected, stockwarm is required, inventories are much stronger, and logs are scanned whole; new contradictory/wrong-arm cases still pass. |
| Kimi R2 / Sol RP-S5 — Q3 serving path | **Closed for decision safety; partial for fidelity (R2-2).** Q3 is barred from first-check go/no-go, the width switch/split path is real, but pre-norm rounding and native-vs-JIT numerics still differ. |
| Kimi R3 — layer-1/all-layer admission | **Closed for the sampled admission modes; scope remains limited.** Layer 1 is present on all ranks, rank-specific key/fallback flow is correct, later forced-full failures are report-only. Unsampled layers and whole-model latches remain uncovered. |
| Kimi R4 / Sol RP-S4 — Q5 OOM/memory/environment | **Closed for the revised batch design.** OOM/not-fast is INCOMPLETE, generation is parent-once, a free-memory gate and NVML peak are required. Native peak and judge environment remain unknown. |
| Kimi R5 — range content authentication | **Accepted residual limit, not fixed.** No content hash of partial ranges; I did not re-raise the accepted trust assumption. |
| Kimi R6 / Sol RP-S3 — time and operator bounds | **Mostly closed.** Stage/cleanup watchdog fixtures pass; the pre-arming gap is R2-3, and price/one-start/VM stop remain accepted operator duties. |
| Sol RP-S2 — stockwarm ignored | **Closed.** It is required, crash/hang is B1, absence/cap is non-passing, and whole logs are scanned (`rp_summary.py:30-35,93-111,146-166`). |
| Sol RP-S6 — error-body over-read | **Closed.** Non-206/non-200 bodies are not read (`hfrange.py:278-282`); A20 and Sol's verbatim regression passed. |
| Sol RP-S7 — root-only build test | **Closed only as the approved conditional control.** Non-root/unwritable-home is now exercised and report-only; the actual judge user remains unknown. |

## What I could not verify

No native sm_90a M0d or Marlin kernel, cold eight-rank build, stock JIT, real-weight self-test, Q3/Q4 numeric result, soak, or NVML peak ran here. I could not verify H200 download throughput/reset rate, actual VM wall time/cost, real Docker cleanup, operator price/one-start/stop compliance, or native 80 GB headroom. JIT-versus-native route differences on these real tensors remain a source-based risk, not an H200 measurement. The official gated listing was not refreshed without token use; only retained manifests and local checks were reviewed. Real activations, the other 56 layer preparations, unsampled scale outliers, mixed-rank/whole-model latch behavior, layers 0/61, TP8/EP8 collectives, DFlash acceptance, exact-token agreement, TTFT, throughput, and the judge's UID/mounts/CPU quota remain outside this batch's verified scope.
