# PRE-REGISTRATION: M0d real-weight probe on one H200 (written 2026-11-04 09:51 UTC, before any box run)

Sealed by md5 (recorded in `PINS.md5`, `MD5SUMS` and `README.md`). The launcher refuses to run if this file changed.
Nothing below may be changed after a box run starts; a change needs a new file and a new seal. Labels: MEASURED (file /
command) or CLAIMED (basis).

## 0. What is probed, and what is not touched

- Frozen M0d: `serving/release_m0d_20261104/patch.diff` md5 `d3dc7926f67935872d8a0234ffd25c6b`; module
  `muse_spark_fast_moe.py` md5 `36e9d2b9711455b78be3d1de0f9525e4`; SGLang base `a55ab7d5` (5,526 base files pinned in
  `manifest/sglang_base_tree.md5`). **The patch and the module are not changed.** Every finding is reported, not fixed.
- Real weights: the OFFICIAL gated checkpoint `meta-models/Muse-Spark-Open-816B-A42B-NVFP4` at commit
  `4239e4db19376904f2e82c167e78f70abb5455fe` (listed with the local token on the dev PC, 2026-11-04 09:19 UTC, MEASURED
  `manifest/pin_manifest.log`). Both ungated mirrors match all 128 LFS oids, sizes and Xet hashes (MEASURED
  `manifest/compare.json`). The box reads byte ranges from `unsloth/...@fc6908f5` with no token; every request must show
  `X-Linked-Etag` = the official oid, `X-Linked-Size` = the official size, `X-Xet-Hash` = the official Xet hash, and the CDN
  206 must carry `ETag` = that Xet hash and `Content-Range` = the requested range of the official size. Otherwise the fetch
  aborts (fail closed).
- Not established by this batch: real activations, TP8 / EP8 collectives, the full model, DFlash acceptance, exact-token
  agreement, TTFT, throughput. **No timing result is claimed**; P4 / NVML clock logs are recorded, never gated.

## 1. Stages, order, caps (the launcher's hard end is 38 min after it starts)

| order | stage | question | nominal cap | what it does |
|---|---|---|---|---|
| 1 | q5build | Q5 | 420 s | 8 rank processes start together in the judge-default container (root, image defaults; no `TORCH_EXTENSIONS_DIR`, `HOME`, `TRITON_CACHE_DIR`, `MAX_JOBS` override); each constructs the REAL `MuseSpark1xFp4Experts` at its EP offset with the qualification's synthetic SC6-eligible weights and runs the REAL quant hook (`process_weights_after_loading` -> `prepare_layer`: build, repack, full self-test); 4 forwards per rank |
| 1b | stockwarm | (report) | 600 s, beside q1 | stock Marlin's first calls in the same default environment |
| 2 | q1 | Q1 | 660 s | layers 59, 2, 31 (in this order) x EP offsets 0..224: the real class, the real hook, the full first-layer self-test sweep FORCED on every item (`_FULL_TEST_PASSED` cleared: the strictest admission any layer can face), then the module's self-test recomputed in full precision |
| 3 | q3 | Q3 | 540 s | the Q1 items: M0d vs stock Marlin vs stock A/A at T1, T4 and the 20 judge widths, two input families + isolation cases, per rank and summed over the 8 ranks |
| 4 | q2 | Q2 | 180 s | all 60 NVFP4 layers: header facts, the module's guards on every (layer, rank), norm exactness, eps; scale bytes (Q1 census + sampled blocks) |
| 5 | q4 | Q4 | 360 s | synthetic weights, the 14 widths without a numeric case: the qualification's numerics rules (its own `numerics_verdict`) + the qualification's bit-exact soak (`soak_one`, 300 queued replays per width and configuration) |

The fetcher (host) works through the pinned plan in this order: Q1 layers' small tensors, the Q3 front-end tensors,
the Q1 expert slices (21.74 GB), the other layers' small tensors, then 2 passes of 4-expert scale blocks per (layer, rank)
(11.48 GB). Plan total 33.45 GB; the hard cap in code is 35e9 B. The fetcher is stopped when q2 starts: Q2's sample is
whatever arrived (a time limit, not a data-driven choice).

## 2. Definitions (all from the frozen module; bounds are STRICT `<`, as the module tests them)

- **fast / fallback:** `layer.fast_moe` set by the real hook, or the hook took stock's Marlin branch.
- **build:** from the defines the module selected: SC6 = `-DOKC_PRMTSC=1 -DOKC_SC6W=1`; PRMT = `-DOKC_PRMTSC=1` only;
  LUT = neither (every scale byte decides: PRMT needs 0x08..0x7E, SC6 additionally 0x40..0x7F).
- **self-test gates** (module `_self_test`, full sweep): T = 1..7 every row `< 5.2e-3`; the 28 rows of T = 1..7 pooled
  `< 1.0e-3`; T >= 8 batch `< 1.2e-3` and every row `< 5.2e-3`; isolation T32 / T128 also every local expert `< 2.8e-3`;
  T128 touches all 32 local experts; a batch without a local route returns exact zeros. Q1 records every observed
  value against its bound (headroom = bound / value).
- **stock A/A:** one prepared Marlin copy run twice plus a second prepared copy, against the first run (the
  qualification's `stock_aa`).

## 3. BLOCKERS: any one stops the first `okc serve check` and goes to Yannic

- **B1 crash / hang / illegal access:** a GPU stage (q5build, q1, q3, q4) or q2 ends with a crash record or a nonzero
  exit other than a clean stage verdict; or is killed by its cap while its last progress step was computing (`gpu:` /
  `cpu:`); or any stage log contains "illegal memory access", "an illegal instruction", "unspecified launch failure",
  "misaligned address", "CUDA error", "cudaErrorLaunchFailure" or "device-side assert"; or a Q5 rank process crashes; or a
  Q1 / Q3 item raises (recorded as ERROR with its traceback; the stage goes on to the next item).
- **B2 nonfinite output at any width:** any nonfinite element in an M0d output: Q5 forwards, Q1 forwards and self-test
  recomputation, Q3 cases (per rank and the 8-rank sums), Q4 numerics cases and soak.
- **B3 fallback on a real layer:** a Q1 item (any sampled layer and rank) takes stock's branch; a Q3 prepare falls back;
  Q2 finds a guard refusal on any (layer, rank) (certain fallback there: the module's own `_check_layer`,
  `_check_serving_mode`, `_kernel_norm_weight`); a Q2 header / exclusion mismatch on layers 1-60; config `post_norm_eps`
  != the kernel's 1e-8.
- **B4 LUT:** a Q1 or Q3 item selects the LUT build, or a Q2 sampled scale byte lies outside 0x08..0x7E (that rank-layer
  would select the LUT build: F7, never register-inventoried, 20 B spills).
- **B5 Q4:** any Q4 case outside the qualification's bounds (its own `numerics_verdict`: vs oracle batch <= 1.2e-3, row
  <= 5.2e-3, expert <= 2.8e-3; vs stock batch <= max(1.5e-3, 4 x A/A), row <= max(7.5e-3, 4 x A/A), bit share >= A/A -
  0.10; the independent reference = the module oracle bit for bit; finite; median vs stock <= 1e-3 per configuration), or
  any Q4 soak failure (every synced repeat and queued replay bit-identical to the input's first synced output, plus the
  round-3 bounds).
- **B6 default-environment build failure:** a Q5 rank whose build or import fails, latches `_GIVE_UP`, times out, or
  leaves no record; fewer than 8 rank records.

## 4. Not blockers

- **INCOMPLETE** (not a pass): items without data or time (`NO DATA`, `NO TIME`), a stage capped while waiting for
  data (`wait:`), a skipped stage, Q4 stopped before its inventory (inventory-only shortfall). Reported with counts.
- **FETCH FAILED CLOSED -> stop and tell T3:** the fetch aborts on a pin / content-address mismatch, a missing header, a
  fatal HTTP status (mirror gone, range ignored, disallowed redirect) or the transfer cap. The real-weight questions
  are then unanswered; nothing is weakened or retried with another source in this batch.
- **REPORT only:** Q3 (all of it, see section 5); a Q2 sampled byte in 0x08..0x3F (plain PRMT build: an extra cold
  build at startup); a Q5 rank not fast on synthetic weights without a build failure; stock nonfinite; a Q1
  recomputation that does not reproduce the module's logged summary string; P4 / NVML clocks; Q5 timings and paths.

## 5. Q3: report only, no threshold (the judge's bar is unknown)

Reported, per case (family x T, over the measured (layer, rank) items) and for the full layer (8 ranks summed in FP32,
one BF16 rounding): M0d vs stock batch / row rel L2, bit share (all rows and routed rows only), worst-expert rel L2
(isolation), the stock A/A of the same quantities, gap / A/A, M0d vs the module oracle and stock vs the module oracle
(R family at T1/8/32/128/256 and isolation), local routes per token, nonfinite counts per arm. Nothing is gated except
B1 / B2 / B3 / B4. No threshold will be chosen after seeing the data.

**Inputs and their limits (stated now).** There is no full model, so the MoE input cannot be a real activation. Each
input row starts from a stream proxy and then runs through the layer's REAL weights and code: the pre-FFN norm
(BF16 FFN input, FP32 router input), the FP32 router with its correction bias and routing (sigmoid x
`output_multiplier`, biased top-8 of 256, renormalised; a source mirror of `FusedMuseSparkRouting.forward_native`, not the
JIT kernel), the BF16 pre-expert projection and the pre-expert norm. Family R: isotropic Gaussian streams (seeded).
Family E: 256 real token-embedding rows (ids 20000..20255, the layer-0 stream). Because both norms rescale, the input
magnitudes and the routing density are the real layer's; the stream DIRECTION is not a real layer-L activation (no
massive-activation channels, no real token statistics), and EP8 routing density follows from the real router on these
streams (reported, about 1 local route per token per rank expected, not forced). The isolation cases use the module's
isolation routing on family-R rows.

**Token-flip bound: pre-registered as NOT estimable from this batch.** The batch has no attention, residual stream,
later layers or LM head, so a layer-level output gap cannot be turned into a flip probability; the report will say so
and give the stock A/A spread beside M0d's gap. (Nothing in the batch's design supports a bound; this is decided before
seeing data.)

## 6. Q1 / Q2 / Q4 / Q5 readings

- **Q1** answers "does the real hook accept real weights", per (layer, rank) with the reason when not, the build, and
  every gate's margin. Forcing the full sweep on every item is stricter than serving (where only each rank's first layer
  runs it); a full-sweep failure on any sampled layer is a B3 blocker because layer 1 (each rank's first) was not
  sampled and could fail the same way.
- **Q2** answers the weight-independent and small-tensor guards for every layer and rank (MEASURED by calling the
  module's own `_check_layer`, `_check_serving_mode`, `_kernel_norm_weight` on the real norm gain and the real global-scale
  slice; the four big natives are shape-only stand-ins). Sampled scale bytes give evidence, not a census, outside the Q1
  layers. Arithmetic note (CLAIMED, exercised by fixture J13): with the model's BF16 effective gain `eff = bf16(w + 1)`,
  `1 + bf16(eff - 1) == eff` can fail only where the BF16 grid is coarser than 1 (|w| >= 256); real raw gains were < 16 in
  the layer-31 scan (`serving/REAL_WEIGHTS_2026-10-27.md` section 6).
- **Q4** answers the 14 widths with the qualification's own rules and code on synthetic weights (board at all 8 offsets,
  swapped at 0 / 224, late at 96 default + swapped, early at 96; EP8-busiest routing at every width, plus uniform top-8
  of 256 routing on board default and late), and 300 queued replays per width and configuration (default, swapped).
- **Q5** answers whether the extension builds in the judge-default environment, where it writes (torch's default build
  root and every file written outside the mounts), how long it takes (per rank and as logged by the module), and
  whether 8 racing ranks all end fast with one shared library. Limits: the container runs with `--gpus all --ipc=host`
  and `PYTHONPATH` = the patched tree (the judge installs the checkout with `pip install -e`; the build directory does
  not depend on where the module lives); all 8 ranks share ONE GPU; the judge's real user, mounts and CPU count are
  UNKNOWN beyond the image defaults (root, HOME /root, no build overrides; MEASURED `docker image inspect` on the dev PC).

## 7. Data handling

- The HF token never leaves the dev PC (used only for the official listing and 4 small official JSON files; never
  printed, logged, written or synced). The box sends no token.
- Weights live only in a fresh `/var/tmp/rp_weights_*` on the VM, are read as raw bytes (no pickle, nothing executed),
  never enter the results dir, this PC or git, and are deleted at the end of the run (`--keep-scratch` keeps them on the
  VM only).

## 8. After the batch

A BLOCKER goes to Yannic before the first check. FETCH FAILED CLOSED goes to T3. Otherwise the result informs T3's and
Yannic's decision about the first check; this batch authorizes nothing by itself.
