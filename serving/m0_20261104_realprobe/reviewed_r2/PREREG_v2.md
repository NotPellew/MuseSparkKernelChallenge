# PRE-REGISTRATION v2: M0d real-weight probe on one H200 (written 2026-11-04 11:34 UTC, before any box run)

Round 2, after the reviews `REVIEW_sol.md` (BLOCKED: RP-S1..S7) and `REVIEW_kimi.md` (BLOCKED: R1..R6) and T3's decisions
1-9 of 2026-11-04. **No box run has happened and no data exists** (round 1 never ran). `PREREG.md` (md5 `3297043f…`) is
kept unchanged as the round-1 record; round 1's files are frozen in `reviewed_r1/` (its own `MD5SUMS` verifies there).
This file supersedes it. Sealed by md5 in `PINS_v2.md5`; the launcher refuses to run if this file changed. Nothing below
may change after a box run starts; a change needs a new file and a new seal. Labels: MEASURED (file / command) / CLAIMED
(basis).

## 0. What changed from v1, and why

| # | change | source |
|---|---|---|
| 1 | The summary is **fail-closed**: exit 0 needs every question's full pre-registered inventory (exact keys, each once, every mandatory field present and finite); every pass is **re-derived** from the raw records with constants sealed in `box/rp_summary.py`; a stage's own verdict is never evidence; producer aggregates are only cross-checked, a disagreement is **INVALID evidence (exit 1)**. Missing / duplicated rows, empty case lists, absent or crashed stages, absent eight-rank sums, a missing fetch receipt and contradictory records all exit nonzero. Logs are scanned **whole**. | Sol RP-S1, Kimi R1, T3 1 |
| 2 | The stock warm-up is a required stage: its crash, hang or illegal-access text is **B1**; its absence / cap is INCOMPLETE. | Sol RP-S2, Kimi R1, T3 2 |
| 3 | `HARD_END` (launch + 38 min) is a **real deadline**: stages end by `STAGE_END = HARD_END - 150 s`; every Docker, cleanup and summary step is clipped to `HARD_END` (skipped when no time is left); an independent watchdog TERMs the launcher at `STAGE_END` and, if no cleanup has completed, KILLs it, its children and the fetcher, removes the container and the weight scratch by `HARD_END`. The weight scratch is deleted first. The operator's fuse stays the outer guard. | Sol RP-S3, Kimi R6, T3 3 |
| 4 | **Q5 never reads as complete unless all 8 ranks end fast.** An OOM reads as **OOM** (INCOMPLETE, labelled), never as a guard fallback or a pass; a not-fast rank without a build failure is INCOMPLETE ("Q5 not answered"); build / import failure, give-up latch, timeout, crash or a missing rank stay **B6**. The synthetic layer is generated ONCE by the parent and written as raw bytes (each rank holds one 32-expert copy, not a 256-expert board), a free-device-memory gate (>= 48 GiB) runs before the race, all 8 ranks meet at a barrier and start their hooks together, and the NVML device-memory peak is MEASURED and required. | Sol RP-S4, T3 4 |
| 5 | Q3's front end runs **SGLang's own code**: serving's width rule for the router (`_use_split_bf16_router`: FP32 `MuseSpark1xRouter.forward` on `bf16(h).float()` at T <= 8, `forward_split2` BF16 hi + lo GEMMs above on SM90), `FusedMuseSparkRouting` (its `forward_native` path), `bf16_gemm_dispatch` after `initialize_bf16_gemm_config()`, the real pre-FFN and pre-expert norms. **Q3 is a conditional proxy measurement and can never be used for the go/no-go of the first check, nor as an agreement or token-flip estimate** (section 5). | Sol RP-S5, Kimi R2, T3 5 |
| 6 | **Layer 1 is sampled on all 8 ranks** (serving's first NVFP4 layer on every rank, the full self-test sweep). Q1 now runs every item in **serving's own admission mode** (section 6). A forced full sweep on layers 59 / 2 / 31 is **report-only**, any failing gate named in the summary for T3. The transfer cap is raised to 45 GB (plan 40.57 GB). | Kimi R3, T3 6 |
| 7 | The transfer cap holds on the bytes actually read: error, 200 and redirect bodies are **never read**; only 206 range bodies of at most the reserved length are. | Sol RP-S6, T3 7 |
| 8 | A **report-only non-root control** (`q5nonroot`, last, 120 s nominal): one `prepare_layer` as the host user with `HOME=/nonexistent` (an unwritable default extension directory): fallback, stall or crash, and how long. The judge's user stays UNKNOWN. | Sol RP-S7, Kimi R4, T3 8 |
| 9 | Accepted limits recorded (range bytes are not content-hashed; VM start / price / stop stay operator duties). | Kimi R5 / R6, T3 9 |

## 1. What is probed, and what is not touched

- Frozen M0d: `serving/release_m0d_20261104/patch.diff` md5 `d3dc7926f67935872d8a0234ffd25c6b`; module `36e9d2b9711455b78be3d1de0f9525e4`;
  SGLang base `a55ab7d5` (5,526 files pinned in `manifest/sglang_base_tree.md5`). **The patch and the module are not changed.**
- Real weights: the OFFICIAL gated checkpoint `meta-models/Muse-Spark-Open-816B-A42B-NVFP4` at `4239e4db…` (MEASURED,
  `manifest/pin_manifest.log`); both ungated mirrors match all 128 LFS oids / sizes / Xet hashes (`manifest/compare.json`).
  The box reads ranges from `unsloth/...@fc6908f5` without a token; every request is checked (resolve `X-Linked-Etag` = official
  oid, `X-Linked-Size`, `X-Xet-Hash`; CDN 206 `ETag` in {Xet hash, oid}, exact `Content-Range`) or the fetch aborts.
- Not established: real activations, TP8 / EP8 collectives, the full model, DFlash acceptance, exact-token agreement, TTFT,
  throughput. **No timing result is claimed**; P4 / NVML clocks are recorded, never gated.

## 2. Stages, order, caps

`HARD_END = launch + 2,280 s`; `STAGE_END = HARD_END - 150 s`; every cap below is clipped to `STAGE_END - now - 30 s`.

| order | stage | question | nominal cap | content |
|---|---|---|---|---|
| 1 | q5build | Q5 | 420 s | parent writes the synthetic layer once; memory gate; 8 rank processes, barrier, then all 8 real hooks at once (real `MuseSpark1xFp4Experts`, judge-default container: root, no `TORCH_EXTENSIONS_DIR` / `HOME` / `TRITON_CACHE_DIR` / `MAX_JOBS`); 4 forwards per rank; NVML peak |
| 1b | stockwarm | (B1 / INCOMPLETE) | 600 s, beside q1 | stock Marlin's first calls in the same default environment |
| 2 | q1 | Q1 | 660 s | layers **1, 59, 2, 31** x offsets 0..224, real class + real hook in serving's admission mode; full-precision recomputation of the full sweep |
| 3 | q3 | Q3 | 540 s | the Q1 items: M0d vs stock vs stock A/A at T1, T4 and the 20 judge widths (R and E families) + isolation; eight-rank sums |
| 4 | q2 | Q2 | 180 s | 60 NVFP4 layers: headers, guards on every (layer, rank), norm exactness, eps, scale bytes |
| 5 | q4 | Q4 | 360 s | synthetic weights, 14 widths: 322 numerics cases (qualification rules) + 28 bit-exact soak runs of 300 queued replays |
| 6 | q5nonroot | report only | 120 s | the non-root control |

Fetch order: Q1 layers' small tensors, the Q3 front-end tensors, the Q1 expert slices (layer 1 first; 28.99 GB), the other
layers' small tensors, then 2 passes of 4-expert scale blocks per (layer, rank) (11.27 GB); plan 40.57 GB, hard cap 45e9 B
on bytes read. The fetcher is stopped when q2 starts (Q2's sample = what arrived: a time limit, not a data choice).

## 3. BLOCKERS (any one stops the first `okc serve check` and goes to Yannic) — exit 1

- **B1 crash / hang / illegal access:** a required stage (q5build, **stockwarm**, q1, q3, q2, q4) crashes, exits nonzero
  without a clean record, or is killed by its cap while computing (`gpu:` / `cpu:`); a Q1 / Q3 item raises (ERROR); a
  stage log anywhere contains, **anywhere in the whole file**, "illegal memory access", "an illegal instruction",
  "unspecified launch failure", "misaligned address", "CUDA error", "cudaErrorLaunchFailure" or "device-side assert". An
  OOM in Q1 / Q3 / Q4 / stockwarm is labelled "(reads as OOM)" and stays B1.
- **B2 nonfinite M0d output at any width:** Q5 forwards, Q1 forwards and recomputed gates, Q3 cases and eight-rank sums, Q4
  cases and soak (re-derived from the raw counts).
- **B3 fallback in serving's own admission mode:** a Q1 item falls back (layer 1 under the full sweep; layers 59 / 2 / 31
  under the sweep serving would run there, section 6); a Q3 prepare falls back; a Q2 guard refusal on any (layer, rank)
  (re-derived from the raw rank records), a Q2 header / exclusion mismatch on layers 1-60, or the official config's
  `post_norm_eps` != 1e-8. A fallback caused by an OOM is labelled "ON CUDA OOM (reads as OOM, not a weight refusal)".
- **B4 LUT:** a Q1 / Q3 item selects the LUT build, or a Q2 scale byte outside 0x08..0x7E (re-derived from the counts).
- **B5 Q4:** a case outside the qualification's bounds, **re-derived** by the summary (finite; oracle and stock A/A finite;
  independent reference = module oracle exactly; vs oracle batch <= 1.2e-3, row <= 5.2e-3; vs stock batch <= max(1.5e-3, 4 x
  A/A), row <= max(7.5e-3, 4 x A/A); bit share >= A/A - 0.10; per-configuration median vs stock <= 1e-3; the path gate of
  each block); a soak run that is not bit-exact or breaks its round-3 bounds (fail, synced fail, nonfinite, queued / synced
  bit differences, vs synced <= 1e-3, vs oracle <= 1.8e-3), or has fewer than 300 queued replays, K != 8 or synced != 3.
- **B6 default-environment build failure:** a Q5 rank whose build / import fails, latches `_GIVE_UP`, times out or crashes
  (not an OOM), or a missing Q5 rank record.
- **INVALID evidence (also exit 1):** a malformed, duplicated, unexpected or contradictory record: e.g. a FAST Q1 item
  whose recomputed serving gates fail or that lacks its gates / forwards / natives-freed / frozen define pair, a build that
  contradicts its scale-byte counts, a recomputation that does not reproduce the module's logged string, a FAST Q3 rank
  without its 46 cases, a fully measured layer without its 44 eight-rank sums, producer lists or verdicts that contradict
  the re-derived ones, a missing fetch receipt, a stage that exits 0 without a record. Nothing in the batch may then be used.

## 4. Not blockers

- **FETCH FAILED CLOSED -> stop and tell T3 (exit 4):** pin / content-address mismatch, missing header, fatal HTTP, the
  transfer cap, or a refused plan. The real-weight questions are then unanswered; nothing is weakened or retried elsewhere.
- **INCOMPLETE (exit 3; not a pass):** items without data or time; a stage capped while waiting; a skipped / absent stage
  (stockwarm included); Q4 cases or soak runs absent; Q2 layers without small tensors; **Q5: an OOM (labelled OOM), a
  not-fast rank without a build failure ("Q5 not answered"), the memory gate refusing the race, or no recorded NVML peak.**
- **REPORT only (named, for T3):** all of Q3 (section 5); **a Q1 forced-full-sweep gate failing on layer 59 / 2 / 31**
  ("FORCED FULL SWEEP WOULD FAIL" with layer, rank, gate, value); a plain-PRMT build (a byte in 0x08..0x3F); stock
  nonfinite; Q2 (layer, rank) pairs with no scale-byte sample (UNCOVERED); the non-root control's outcome; the Q5 memory
  peak; Q5 libraries outside the default build root; clocks.

## 5. Q3: a conditional proxy measurement, report only

**Q3 is never an input to the go / no-go of the first check, never an agreement estimate and never a token-flip
estimate.** Its only decision role is B1 / B2 / B3 / B4 (crash, nonfinite, fallback, LUT). It reports, per case and per
eight-rank sum: M0d vs stock batch / row rel L2, bit share (all rows; routed rows), worst-expert rel L2 (isolation), the
stock A/A of the same, gap / A/A, M0d and stock vs the module oracle (R family at T1/8/32/128/256 and isolation), local
routes per token, nonfinite counts. No threshold; none will be chosen after seeing data.

**Front end (what is SGLang's own code, MEASURED by source):** the real `MuseSpark1xRMSNorm` pre-FFN norm on the BF16
stream gives the BF16 FFN input `h` (the fused attention boundary's torch reference; its router output is `h` cast to FP32);
serving's own width rule `use_split2 = router_in_fp32 and _use_split_bf16_router(T) and FP32 router weight and BF16 h`
picks `MuseSpark1xRouter.forward(h.float())` (T <= 8) or `MuseSpark1xRouter.forward_split2(h)` (T > 8 on SM90: BF16 hi + lo
GEMMs, FP32 accumulate); `FusedMuseSparkRouting` with the layer's correction bias, `output_multiplier`,
`routed_scaling_factor`, eps 1e-15; `bf16_gemm_dispatch` after `initialize_bf16_gemm_config()` (with the judge's default
backend `auto` on SM90 that is `F.linear`, as in serving); the real pre-expert norm as `_forward_marlin` applies it.

**What still differs, stated plainly:** (a) the stream itself is a proxy: R = isotropic Gaussian rows, E = the real
embedding rows of tokens 20000..20255 (the layer-0 stream); neither is a layer-L activation (no massive-activation channels,
no real token statistics); (b) the fused attention boundary's post-attention norm and residual gate are not run (the proxy
stands for the stream after them); (c) routing uses the op's PyTorch path `forward_native` instead of its JIT kernel (same
math; top-k ties may order differently; the JIT build is not paid); (d) routing density and per-rank load are whatever
the real router gives on these proxies: across 8 ranks top-8 means one local route per token per rank **on average**, not
per rank and not for real activations; (e) the eight-rank sum is a serial FP32 sum with one BF16 rounding, not NCCL, and it
precedes `post_expert_proj`; (f) the CPU fixture could only exercise `forward_split2` / `bf16_gemm_dispatch` with test
stand-ins (no CPU kernels); on the box they run as is.

**Token-flip bound: NOT estimable from this batch** (no attention, residual stream, later layers or LM head).

## 6. Q1 admission semantics (T3 decision 6)

Each rank of the judge is one process whose module state persists across its layers. Q1 reproduces that per rank:
- **Layer 1** (each rank's first NVFP4 layer): `_FULL_TEST_PASSED` empty -> the module's **full** sweep. A fallback = B3.
- **Layers 59, 2, 31**: `_FULL_TEST_PASSED` holds the key layer 1 passed with on that rank -> the module's own later-layer
  sweep (T16, T128, iso32, iso128, empty) when the build matches, the full sweep when it differs; if layer 1 fell back on
  that rank (not cached), the full sweep again, exactly as serving; if layer 1 was not measured on that rank, the SC6 key is
  ASSUMED (recorded). A fallback = B3.
- The full sweep is then **recomputed in full precision** on the same FastMoe for every FAST item; for layers 59 / 2 / 31
  its non-serving gates are the **forced full sweep: report-only**, failures named.
- `_GIVE_UP` is cleared per item (each layer's own admission is measured; a latch on layer 1 is itself B6 / B3).

**Stays uncovered (stated plainly):** the other 56 NVFP4 layers are not run through prepare_layer (Q2 checks their guards
and samples their scale bytes only); scale outliers in unsampled experts (outside the Q1 censuses only 2 four-expert blocks
per (layer, rank) are sampled if the fetch reaches them) can select another build at serving time; mixed-rank / whole-model
latch behaviour, layers 0 / 61 (BF16), real activations.

## 7. Q2, Q4, Q5 readings

- **Q2:** the module's own `_check_layer`, `_check_serving_mode`, `_kernel_norm_weight` per (layer, rank) on the real norm
  gain and the real global-scale slice (the four big natives are shape-only stand-ins); headers from the pinned tensor map;
  the official config's eps; scale bytes (Q1 census where present, else samples). Every refusal is re-derived from the
  per-rank records. Arithmetic note (CLAIMED, fixture J13): with the model's BF16 gain `bf16(w + 1)` the exactness check
  can only fail where |w| >= 256.
- **Q4:** synthetic weights; board at all 8 offsets (default), board at 0 / 224 (swapped), late at 96 (default + swapped),
  early at 96 (default); EP8-busiest routing at all 14 widths plus uniform top-8-of-256 routing on board default and late:
  **322 cases**; soak: default + swapped x 14 widths = **28 runs** of 300 queued replays, K 8, 3 synced each.
- **Q5:** builds in the image-default root environment (`--gpus all --ipc=host`, `PYTHONPATH` = the patched tree; the judge
  installs the checkout with `pip install -e`, which does not change torch's build directory); 8 ranks share ONE GPU; two
  define tuples (Arm A main / small) are built, so all ranks import the same TWO libraries. **Memory (CLAIMED, source
  arithmetic, MEASURED by the batch's NVML peak):** per rank ~0.6 GiB context + 1.69 GiB for the loaded and the parameter
  copy of the 0.84 GiB rank slice + 0.84 GiB WGS bank + 0.15 GiB scratch + ~1.2 GiB transient FP64 self-test oracle =
  **~4.5 GiB**; eight coincident peaks **~36 GiB** + the parent's ~0.6 GiB context (its one-time 256-expert generation, ~10
  GiB transient, ends before the race): **~37 GiB, inside an 80 GB card's ~79 GiB with ~40 GiB headroom**; the gate
  requires 48 GiB free before the race. **Non-root control:** report only; the judge's real user, mounts and CPU quota
  stay UNKNOWN.

## 8. Data handling

The HF token never leaves the dev PC. The box sends no token. Weights live only in a fresh `/var/tmp/rp_weights_*` on the
VM, are read as raw bytes (no pickle, nothing executed), never enter the results, this PC or git, and are deleted first in
cleanup (or by the watchdog by `HARD_END`); `--keep-scratch` keeps them on the VM only.

## 9. Accepted limits (T3 decision 9)

- **Range bytes are not content-hashed (Kimi R5):** a range cannot be checked against a whole-file sha256 without the whole
  file, and checking it against the Xet hash needs the Xet chunk reconstruction protocol (not cheap). Integrity rests on
  the per-request content-address headers (resolve + CDN) of HTTPS endpoints under huggingface.co / hf.co.
- **Operator duties (Kimi R6):** price gate, one start attempt, `HOLD_START`, sync, fetch-back, VM stop and its fuse stay with
  the operator; the launcher bounds only itself (38 min).

## 10. After the batch

A BLOCKER or INVALID evidence goes to Yannic (and T3) before the first check. FETCH FAILED CLOSED goes to T3. INCOMPLETE is
not a pass. Otherwise the result informs T3's and Yannic's decision; this batch authorizes nothing by itself.
