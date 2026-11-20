# PR 4a re-review after fix round 1 (Opus 5.5, independent, different vendor)

Date: 2026-11-20T11:30Z (UTC). Read-only review of `17b7bda39ca8b23a50b085ae87af537c7a48a03e` (fix round 1)
against `2efa4c4d77732c1d9e2e88ed197beb66f3c09eb7` (PR 4a) on `okc/muse-wgs-moe`, and of the H200 packet sealed as
`h200/MD5SUMS` = `7c9aae34177f52102dda11273d07294b`. Line numbers refer to 17b7bda39c and to the sealed packet.
The builder was a GPT model. I built and launched nothing on a GPU. I ran two small FP64 CPU emulations of the new
test fixture (2 cores, nice 19; scripts in `/tmp/opus_r2_numerics/`, outside the repo).

## Verdict: FIX FIRST (packet only; the SGLang commit itself is clean)

- Every round-1 BLOCKS-PR finding is RESOLVED in 17b7bda39c, and the commit adds no new PR blocker.
- The kernel arithmetic is unchanged, and the bounds are G's.
- The new mutation tests fail as they should (MEASURED on the CPU oracle, section B2).
- One new **WRONG-EVIDENCE** finding is in the H200 packet (N1). The T8 row cannot meet the packet's own
  "working set ≥ 4 × L2" assertion on this box's 60 MiB L2. The sealed run would therefore stop at the first warm
  arm and end INVALID with no timing. The fix is a few lines in `bench.py` / `score.py` and needs a new packet and box seal.

## A. Round-1 findings

| # | Round-1 tag | Status | Evidence |
|---|---|---|---|
| 1 | BLOCKS-PR: blind test inputs | **RESOLVED** | The per-expert global scales are distinct and non-power-of-two: gate `(129+4e)·2^-22`, down `(131+4(31-e))·2^-20`, all ≤ 256 in significand, so BF16-exact (`python/sglang/test/kernels/muse_spark_wgs.py:358-361`). The BF16 gain is random per column (`:363-365`). Scale bytes cover the whole format range, with every byte forced into row 0 (`:334-353`). The 96-routes-per-expert split case is `test_muse_spark_wgs.py:263-276`. The scale-swap, gate-roll and zero-gain mutations are `:279-298`, and the low-amplitude down-scale roll is `:300-308`. They fail as they should (B2). Residual gap: low scale bytes (N2, NOTE). |
| 2 | WRONG-EVIDENCE: soak saw only the last replay | **RESOLVED** | Each replay adds its mismatch count to a persistent device counter (`muse_spark_wgs.py:377-386`). A planted transient on replay 2 of 4 counts exactly 1 (`test_muse_spark_wgs.py:177-185`). Parity uses the accumulator with 2,000 replays at T1/T8/T384/T385/T1024 (`h200/parity.py:72-85`), and the scorer requires all 30 per-case receipts with the exact replay count (`h200/score.py:476-493`). |
| 3 | WRONG-EVIDENCE: T1 timed with L2-hot weights | **RESOLVED for T1; superseded by N1** | The T1 graph holds 10 calls on 10 distinct experts, so every expert is reread after 255 MB of other traffic (`h200/bench.py:174-189`, `h200/score.py:38-39`). The new runtime guard `distinct_experts·EXPERT_BYTES ≥ 4·L2` (`bench.py:184-186`) is right in intent, but T8 fails it (N1). |
| 4 | WRONG-EVIDENCE: parity blind to rewired scale/norm arguments | **RESOLVED** | Gate/up column 1 differs from column 0, the scales vary per expert and per projection, and the gain varies per column (`h200/bench.py:50-64`). G derives its own launcher tensors through its original `_weight_slots` → `_stock_gate_global_scale` (column 0; `parity.py:50-53`, G `patch.diff:368-371`). Humming takes column 0 itself (Humming delta `muse_spark_humming_moe.py:121-125`). Main's Marlin path documents the same collapse (`muse_spark_fp4_moe.py:529-537`). Marlin's column is set by the bench (`bench.py:148`), so only G and Humming test their own choice. |
| 5 | BLOCKS-PR: no CI microbenchmark | **RESOLVED** | `test/registered/kernels/benchmark/moe/bench_muse_spark_wgs.py:20-64` sweeps T ∈ {1, 8, 32, 256, 1024} with PRMT. Its registration matches its peers (`bench_moe_route_warp.py:11-13`). `marker.do_bench` flushes L2 before each replay of 100 captured calls, and without clones `rotate_count` = 1 (`kernels/jit/benchmark/marker/timing.py:111-112, 135-178`). At T1 it cycles 10 experts (283 MB). At T ≥ 8 each call reads ≥ 8 experts (≥ 226 MB, 3.6 × L2). Nit N4. |
| 6 | BLOCKS-PR: oracle in the operator package | **RESOLVED** | `reference.py` and the bank inverse are deleted from the op package. The FP64 oracle is now `muse_spark_wgs.py:164-239` and the inverse `:242-329`, as `kernels/README.md:94` requires. `forward_native` is gone, and the op has a single JIT spec (`kernels/ops/moe/__init__.py:322-331`). The moved oracle differs from the old `reference.py` only in names and keyword-only arguments (diff checked). |
| 7 | BLOCKS-PR: JIT conventions | **RESOLVED** | `@cache_once`, `current_arch().cuda`, `is_sm(9, 0)` (`runner.py:46-53`), `current_arch().num_sms` (`:98`). `CHECK_CUDA(...) << ...` inside `host::init_once(device_id, …)` (`wgs_launch.cuh:29-39`), called from `launch` (`:76`). |
| 8 | NOTE: kernel name clash | RESOLVED | `muse_spark_wgs_kernel` (`wgs_kernel.cuh:13`). The matcher is `score.py:28-33`, and `\bmuse_spark_wgs_kernel\s*\(` matches the demangled name. |
| 9 | NOTE: nloc / PDL leftovers | RESOLVED | `kLocalExperts` (`wgs_common.cuh:60`). Lane read `:198` (`lane = tid & 31`, `:157`). Both `griddepcontrol` instructions are removed. G never set the PDL attribute (G `patch.diff:1524-1529`: cooperative only), so they were no-ops. |
| 10 | NOTE: names / comments | RESOLVED | `last_unit_start` (`wgs_pipeline.cuh:551`), 0x7E (`wgs_common.cuh:12`), `marlin_first_round`, WGS expanded (`__init__.py:14`). There is no "stock" left in the op, test or bench files. |
| 11 | NOTE: duplicated sizes / positional splat | RESOLVED | `workspace_sizes()` (`wgs_launch.cuh:20-27`), used by `allocate_workspace` (`runner.py:29-43`). Named fields (`runner.py:101-111`), and keyword-only `workspace` / `local_start` (`:75`). |
| 12 | NOTE: test admission / cost | PARTLY | Mirror test removed. Asymmetric CPU fixture (`test_muse_spark_wgs_cpu.py:28-82`). `parallel_compile` fixture (`test_muse_spark_wgs.py:56-58`). Explicit nonfinite-or-bound control (`:241-260`). `est_time=360` is still provisional (`:24`). |
| 13 | NOTE: provenance wording | RESOLVED | `__init__.py:1-3`: "of that repository. Modified for SGLang." The notices are kept. |
| 14 | NOTE: PR-level | PARTLY | The PR body lists Marlin, Humming and the other Muse paths and the 96-register reason (`PR_BODY_draft.md:20-23, 44-48`). Per-device `init_once` is done. Still open (owner actions): the upstream 4b issue link, and both commits are authored by `Codex <codex@users.noreply.github.com>`. |
| 15 | NOTE: best-case routing | RESOLVED | T128 seeded random top-8 over 256 experts, with zero-local and multi-local rows asserted (`bench.py:71-73, 187-188`). The scorer uses its observed counts (`score.py:87-92, 166-175`). |

## B. Did the fix commit add new problems?

### B1. Kernel arithmetic: unchanged (MEASURED by diff of every `.cuh`, 2efa4c4d77..17b7bda39c)
- **Renames only:** `fused_moe_kernel` → `muse_spark_wgs_kernel`, `stock_first_round` → `marlin_first_round`,
  `unbiased_exp` → `last_unit_start`.
- **Same value:** the literal `32` becomes `kLocalExperts` (= 32).
- **Always-true test removed:** `(lane < 32) ? S.wc[w][lane] : 0` → `S.wc[w][lane]`.
- **No-ops removed:** the two `griddepcontrol` instructions.
- **Launcher:** the same `kDynamicSmem`, grid (SM count) and cooperative attribute. The `TensorMatcher` sizes are the
  same constants under new names. `configure` now runs once per device inside `launch`.
- No epilogue, rounding, decode, merge or norm line changed.

### B2. Bounds and mutation power
- **Bounds are G's:** `MAIN_BLOCK_BOUNDS = (0.130, 2.70e-3)` and `MIXED_BOUND = 2^-4` (`muse_spark_wgs.py:16-17`), all compared
  with a strict `<`. `block_stats` and `mixed_statistic` are byte-identical to 2efa4c4d77 (the diff only appends).
- **The mutations really fail (MEASURED, CPU FP64 emulation).** I took the test's own `checkpoint_weights(PRMT, seed=17)`
  and `_decode_batch(32, 1, 71)` construction on CPU; the CPU RNG draws differ from CUDA's. The FP64 oracle stood in
  for a correct kernel. I compared `oracle(mutated)` against `oracle(original)` with the same `mixed_statistic`
  (bound 0.0625):

  | Mutation | Statistic | Margin over bound |
  |---|---:|---:|
  | gate_up ↔ down scale swap | 0.391 | 6.3× |
  | gate_up scale `roll(16)` | 0.125 | 2.0× |
  | norm gain dropped (w' = 0) | 0.196 | 3.1× |
  | down scale `roll(16)` at ×2^-15 (the test's low-amplitude case) | 0.152 | 2.4× |
  | down scale `roll(16)` at normal amplitude (not a test; shows why the low-amplitude case is needed) | 0.0034 | invisible |

- **The fixture is in range.** Gate preactivations have median |g| 0.57 and p90 1.48, and 55 % of them lie in
  0.5 < |g| < 6, so the SiLU nonlinearity is engaged. The low-amplitude z RMS is 2.8e-5..6.0e-5, below sqrt(eps) = 1e-4.
- **Gain rounding agrees.** The kernel rounds 1 + w' to BF16 (`wgs_pipeline.cuh:750-751`), and so does the oracle
  (`muse_spark_wgs.py:219`), so they agree on every column.

### B3. Benchmark and oracle placement (SGLang's own files)
- **Benchmark:** `bench_*.py` under `benchmark/<group>/`, registered on `base-b-kernel-benchmark`, uses `marker`
  (`.claude/skills/add-jit-kernel/SKILL.md`, Step 5). It handles L2 reuse with the flush plus expert rotation, which
  `.claude/rules/kernel-benchmark.md` accepts ("the requirement is only that the numbers are valid").
- **Oracle:** in `sglang.test.kernels` (`kernels/README.md:94`).

## C. New findings

### N1. WRONG-EVIDENCE: T8 fails the packet's own ≥ 4 × L2 assertion on this H200, so the run ends INVALID
`h200/bench.py:184-186` (with `score.py:38-39` and `PREREG.md:47-49`)

- **The box's L2 is 60 MiB (MEASURED).** It reports `L2_cache_size` = **62,914,560 B (60 MiB)**: `l2_bytes` in 384
  worker records, e.g.
  `h200/results/i4_control_path_v3_20261101T0720Z_jobs/bf16-i4-graph-v3_packet/07-clean-2-B/worker.json`, read with
  `cuDeviceGetAttribute(…, 38 = L2_CACHE_SIZE)` at
  `dev/research/problem_owners_2026-10-31/bf16/i4_graph_timing_v1/worker.py:222-224`. My round-1 review used
  "~50 MB (CLAIMED)"; that was wrong.
- **T8 is below the threshold.** It routes one token to each of 8 experts in one call:
  8 × 28,311,552 = 226,492,416 B < 4 × 62,914,560 = 251,658,240 B (ratio 3.6). T1 passes at 4.5 (10 experts), and
  every other case at ≥ 14.
- **The run stops at the first warm arm.** `batches_for("8")` raises in `warm-wgs`, `run.sh` stops under `set -e`
  after the tests and parity, and no timing is produced.
- **Fix (smallest):** set `calls_per_graph("8")` to 2. Offsets 0 and 1 give 16 distinct experts (453 MB, 7.2 × L2).
  `validate_warm` (`score.py:94-97`), the replay count (`bench.py:293`) and the Nsight counts (`score.py:407`) already
  follow `calls_per_graph`. Update PREREG lines 45-46 to match.
- **Alternative:** lower the guard to 3 × L2 and state the reason, which the SGLang rule allows. That is a change to
  the pre-registered rule, so I prefer the first fix.

### N2. NOTE: the tests contain every scale byte, but they cannot see decode faults in the low bytes
`muse_spark_wgs.py:334-353`. The bytes are uniform over 0x00/0x08/0x40..0x7E, so each dot product is dominated by
its top binades.

MEASURED (CPU emulation of `test_isolated_expert_blocks` with the test's fixture, decoding the listed bytes as zero
in both projections):

| Fault | LUT max\|bias\| / max excess | PRMT max\|bias\| / max excess | Caught? |
|---|---|---|---|
| bytes < 0x08 (LUT subnormals) | 0.0045 / 5.5e-4 | — | no |
| bytes < 0x10 (PRMT) | — | 0.0096 / 7.6e-4 | no |
| bytes < 0x20 | 0.021 / 1.30e-3 | 0.019 / 1.31e-3 | no |
| bytes < 0x40 | 1.28 / 6.8e-3 | 2.12 / 6.8e-3 | yes |

The bounds are 0.130 bias and 2.70e-3 excess.

- **Practical impact is small.** Real NVFP4 block scales also cluster near the top, so a low-byte decode error would
  matter little in practice.
- **Wording.** The PR body's "Hopper tests cover every finite nonnegative scale byte" (`PR_BODY_draft.md:30`) reads as
  decode verification. Say "include", or add a band-limited case: rows whose bytes lie only in 0x00..0x1F (and
  0x40..0x5F for SC6), so that band dominates those rows.

### N3. NOTE: the bench's L2 reason is not stated, and it has a single backend column
- **L2 reason.** `bench_muse_spark_wgs.py:63` passes `graph_clone_args=None`. The skill says "if you narrow it, keep
  every read … tensor", but here the inputs are closure state, and L2 is handled by the flush and the expert
  rotation. One comment line saying so for T ≥ 8 would pre-empt the question.
- **Backend column.** A maintainer may also ask for a Marlin column next to `wgs`.

### N4. NOTE: two comments are slightly wrong
- `muse_spark_wgs.py:362`: "Use exact BF16 increments so both paths form identical 1 + w gains". For odd positive k,
  1 + k/256 is not BF16-exact. Both paths round it to BF16 the same way, so the result is right but the stated reason
  is not.
- `wgs_common.cuh:70`: "its gain 1 + w' is formed in FP32 here" leaves out the BF16 rounding at
  `wgs_pipeline.cuh:750-751`.

### N5. NOTE: carry-overs for the PR
- `est_time=360` (`test_muse_spark_wgs.py:24`) still needs the H200 `tests.log`.
- Commit author: both commits are by `Codex`.
- The 4b issue link is still pending.
- The soak runs 2,000 replays at five widths and 5 at the other five (`PREREG.md:31`). That is adequate for this PR.
  The AGENTS.md per-scored-shape 2,000-replay rule applies to judge submits.
