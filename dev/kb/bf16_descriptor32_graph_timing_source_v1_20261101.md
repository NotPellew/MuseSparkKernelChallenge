# bf16 descriptor32 vs fixed32 graph timing — SOURCE ONLY, TIMING UNRUN (2026-11-01)

Packet: `dev/research/problem_owners_2026-10-31/bf16/descriptor32_graph_timing_v1/`
Seal: `artifacts sha256 5df26e7ff371436fc99507619fe658d55635b2b6161723841da28527e6de726a`,
`manifest md5 50554fe8c03283202305ce694e3f22e1`,
output namespace `h200/results/descriptor32_graph_timing_v1_50554fe8c03283202305ce694e3f22e1`.
Written 2026-11-01 17:28 UTC. Status **IMPLEMENTED_SOURCE_ONLY**: no H200 run, no timing,
no speed claim, no review, no owner final, no ROOT admission. Zero builds, zero CUDA TUs,
zero VM/queue/okc/git actions were performed by this author.

Seal history (honest): three author-time ARTIFACTS generations were produced while fixing
an inspect key (`counts`, not `call_counts`) and while adding the analysis-side sealed-build
join and the per-block summary; the two earlier ones (`4cc2943c…`, `8f626883…`) were deleted
before any execution and must not be used. Only the final seal `5df26e7f…` exists in the
packet. Under it, the only process that has ever run is `entry.py --inspect` (rc 0, no
GPU path, no output directory, no ledger); no worker, no timed entry stage and no analysis
has run.

## What the packet measures

One prospective timing experiment on the **already built, already accepted 0861 SO**:
descriptor32 escape-metadata policy (`ESC_COMPACT=true`, mode 1, arm B) against the exact
matched fixed32 dispatch (`ESC_COMPACT=false`, mode 0, arm A), on the one original
`o / m8 / n8192 / k1024 / seed731002` bank. AA is the same fixed32 dispatch through a
**byte-identical renamed copy** of the adapter file/module (`adapter_aa.py` /
`i2d32_timing_adapter_aa`, sha `97fcc734…`). The compiled native module name, basename,
ABI, binding identity, CUDA sha and exported symbols are identical in all three arms; the
binary is never renamed.

Only `ESC_COMPACT` changes. Same lossless packed BF16 payload, same `t01/u01`, same FP32
accumulate to completed-BF16 output, same grid/block/smem: grid `512×1`, block `256`,
dynamic smem `4096`. Nsys demangled identity is the typed 16-parameter template
`v18s_gemv<1,1,1,2,0,0,256,8,8192,1024,1,8,2,1,0,false|true>` parsed by the read-only
`graph_timing_i2_v4/template_symbol.py` (no prefix/substring match; the exact nsys text
with `(int)1` / `(bool)0|1` casts and `const int4 *` was confirmed from
`h200/results/testfirst_i0v5_i2v2_20261101T0505Z_control/I2_RAW_PROFILE_DIAGNOSTIC.json`).

## Immutable inputs (all re-verified on every stage)

| item | value |
|---|---|
| binary | `h200/results/real_tests_20261101T1455Z_jobs/bf-i2-d32-contact-v2_extra/private_output/build/i2d32_contact_v2_86d45663fd05549885bb18cc.so` sha `f23ce54394b352fcf7e221b46c3287d2232ff0908fb39d436fe429b3af950b3a` |
| source manifest | `2872854df778406fb5295a7f090cf62a9cb4de1a7e23dca3a545a1b8f5b16fdc` |
| adapter (A/B) | `97fcc7344d2ffb7f24940afd7e53ef8313c7657877e747c2677e91c51f008774` |
| CUDA | `47957fcf07054fbdf164d481b0b1f518b162b28af46687747d83019ec236f580` |
| binding | `639d8b7c76721b8a17170135b6c86948f53306962a7e917df920442b5ba38d66` / `86d45663fd05549885bb18cce103ea3da96c91db52d92598db2c2e9a5aafe9c3` |
| image | `sha256:11244d805109814bad974f763a0b5255ce41a42c89da36acf2bb2a9f3ec5db61` |
| 0861 provenance | intake `FACTS.json` `4ea15191…`; control `REPORT.json` `11f3c8c1…`, `MEASURED_CELLS.json` `180c0b5d…`, `FINAL_CLOSURE.json` `bf2f9dcb…` |
| origin build | `build.json` `8014dba9…` (BUILD_PASS, 1 attempt, 1 CUDA edge, identity before = after) |

Reused measured pins (from the accepted 0861 contact): weights `16c3d77e…`, payload
`b0aa15d5…` 12582912 B, tables `[4412466856170370870, 0]`, escape 957 over 4096 groups,
metadata A/AA `42811890…` 131072 words, B `2625060c…` 5053 words, 4 active blocks/SM for
both modes. Banks are regenerated inside **every** worker and hash-gated to `54a3bf49…`
(normal, seed 731003), `1bf9442b…` (outliers, seed 731004) and `885e65dd…` (special
one-hot/near-zero); no bank is read from an older output.

## Design (as sealed)

* 23 fresh OS processes: 1 throwaway warm (descriptor, 1 replay), then six
  all-permutation A/B/AA blocks (18 clean), then four nsys profiles A/B/B/A.
* Clean: 8192 graph replays per process, chunk 128. Before each replay one 1 GiB
  uint8 `add_(1)` cold-L2 flush is queued **outside** the timed interval; gross is the
  CUDA-event pair around `graph.replay()` only, no overhead subtraction, per-process
  median, 18×8192 = 147456 clean replays total.
* Every process must pass the original checker on five phases (eager, poisoned graph,
  changed outliers, changed one-hot/near-zero, final), the exact `[path]` gate
  (mode/kind/words/fallback/payload/stamps/adapter role), payload/tables/escape/metadata
  pins, 4 blocks/SM, binary host-file + mapped inode/device + ABI/CUDA/binding stamps,
  and prove that X, the resident payload and the metadata were not mutated.
* Statistics: six paired log ratios A/B and A/AA, Student t95 df5, unchanged 1 % band
  `[1/1.01, 1.01]`; AA outside the band → `INCONCLUSIVE_AA`; verdicts
  `GROSS_GRAPH_GAIN` / `GROSS_GRAPH_REGRESSION` / `INCONCLUSIVE` / `INCONCLUSIVE_AA`.
* Clocks: supported query must contain `(3201, 1830)` `(memory, graphics)`; readback
  `clocks.sm,clocks.mem == [1830, 3201]` before **and** after every timed stage; the
  2026-10-31 P4 rule is applied read-only (`dev/research/timing_table/tools/p4_validity.py`,
  sha `f63d6804…`) to the worker-window-filtered 100 ms log, ≥10 busy samples.
* Profiles: `--cuda-graph-trace=node`, capture range on `cudaProfilerStart/Stop`, 8192
  main kernels + 8192 flush kernels per profile, exact flush text
  `void at::native::vectorized_elementwise_kernel<(int)8, at::native::CUDAFunctorOnSelf_add<unsigned char>, std::array<char *, (unsigned long)2>, (bool)0>(int, T2, T3)`
  at grid `1048576×1`, block `128`, smem 0. Output: per-profile `operations.csv`,
  `lanes.html`, and `time_moved.json` (operation / cold-L2-flush / host-API /
  synchronization / CUPTI-overhead / measured-gap, plus logical metadata bytes labelled
  as logical). nsys durations are descriptive; no HBM counter was collected, so no
  compute/HBM floor is invented (`floor_us = null`) and no roofline gate is applied.
* Analysis re-joins all 23 receipts against the *sealed build copy*
  `<output>/build/<module>.so` and its `BINARY_HANDOFF.json` (0 builds, 0 compiles, no
  JIT), requires 23 distinct PIDs, re-applies the hard `[path]`/pin gates, re-runs the P4
  rule and compares it bit-for-bit with the entry's stored verdict, and emits
  `analysis.json` with `clean_summary` (per-block `median_us` A/B/AA, `ab_ratio`,
  `aa_ratio`, 8192 samples each), `ab`/`aa` CIs, profile register/geometry facts and the
  honest `missing_causal_data` + `smallest_future_discriminating_test` text.

## Caps (inclusive, additive, as sealed)

`initial 2+2+8 = 12`; `warm 84+6 = 90`; each clean `2+45+2+1+2+3 = 55` ×18 = 990; each
profile `2+55+2+8+2+5 = 74` ×4 = 296; `analysis 34+6 = 40`. Sum
`12+90+990+296+40 = 1428 s ≤ HOST 1800 s`; 372 s margin is never assigned to a hidden
timeout. `core.cap_arithmetic` asserts every nested sum and the host bound; worker
SIGALRM caps (80/42/52 s) sit below the entry process caps (84/45/55 s) so an overrun
writes an INVALID receipt instead of being SIGKILLed. One exclusive attempt claim per seal
under `h200/results/descriptor32_graph_timing_attempt_ledger/<seal>.json`; no retry, no
renamed copy of a used seal, fresh output directory only.

## Exact ROOT commands (as sealed)

Run from `REPOSITORY_ROOT`; `<output>` and the ledger entry must not already exist. The
interpreter is the judge image's `/opt/sglang/bin/python3`, not a host interpreter.

Runtime (23 fresh processes, one exclusive attempt claim):

```
/opt/sglang/bin/python3 -B dev/research/problem_owners_2026-10-31/bf16/descriptor32_graph_timing_v1/entry.py --native h200/results/real_tests_20261101T1455Z_jobs/bf-i2-d32-contact-v2_extra/private_output/build/i2d32_contact_v2_86d45663fd05549885bb18cc.so --output h200/results/descriptor32_graph_timing_v1_50554fe8c03283202305ce694e3f22e1 --attempt-ledger h200/results/descriptor32_graph_timing_attempt_ledger --seal-sha256 5df26e7ff371436fc99507619fe658d55635b2b6161723841da28527e6de726a --image-id sha256:11244d805109814bad974f763a0b5255ce41a42c89da36acf2bb2a9f3ec5db61
```

Inspect only (no output, no ledger; rc 0, `INSPECT_ONLY`, run at author time):

```
/opt/sglang/bin/python3 -B dev/research/problem_owners_2026-10-31/bf16/descriptor32_graph_timing_v1/entry.py --native h200/results/real_tests_20261101T1455Z_jobs/bf-i2-d32-contact-v2_extra/private_output/build/i2d32_contact_v2_86d45663fd05549885bb18cc.so --output h200/results/descriptor32_graph_timing_v1_50554fe8c03283202305ce694e3f22e1 --attempt-ledger h200/results/descriptor32_graph_timing_attempt_ledger --seal-sha256 5df26e7ff371436fc99507619fe658d55635b2b6161723841da28527e6de726a --image-id sha256:11244d805109814bad974f763a0b5255ce41a42c89da36acf2bb2a9f3ec5db61 --inspect
```

Both are copied verbatim from `SEAL.json` (`runtime_command_argv` / `inspect_command_argv`).
The entry prints `D32TIMING VERDICT <verdict>` on stdout and writes `analysis.json`,
`time_moved.json`, per-profile `operations.csv`/`lanes.html` and `BINARY_HANDOFF.json`
under `<output>` only.

## Local validation actually run (CPU/stdlib, no GPU)

```
OKC_MEM=1G OKC_NOLOCK=1 OKC_SKIP_STALE_LOCK_CLEANUP=1 MAX_JOBS=1 \
PYTHONDONTWRITEBYTECODE=1 TMPDIR=$PWD/.cache/tmp TORCH_EXTENSIONS_DIR=$PWD/.cache/torch \
CUDA_CACHE_PATH=$PWD/.cache/cuda ../../../../gpurun python3 -B test_source.py
```

MEASURED 2026-11-01 17:27 UTC: rc 0, 122 checks, `PASS source tests`. Covers pins vs
`FACTS.json`, AA byte identity, schedule/cap arithmetic (including the two negative
sums), the typed parser (casts, `unsigned long`, `__nv_bfloat16*`, 14/17 args, wrong bool,
ABI order, prefix/suffix), `[path]` positives and 6 mutations, a full synthetic clean
receipt accepted by `core.join` plus 17 mutation refusals, all four verdicts, receipt
exclusivity/NaN refusal, a synthetic nsys SQLite profile (64 replays) parsed into
roles/gaps/queue with wrong-bool, wrong-geometry, unexpected-op and short-flush refusals,
P4 window filtering + VALID/INVALID/INSUFFICIENT/clock-mismatch, flat-closure/tamper/
stray-file/dependency negatives, and a no-torch/no-native import check.

`entry.py --inspect` with the real seal: rc 0, `INSPECT_ONLY`,
`binary_sha256 f23ce543…`, `cap_arithmetic.sum_s 1428`, 23 jobs, no output/ledger
side effects. Wrong `--native` (rc 3 `binary_pin`), wrong `--seal-sha256` (rc 3) and wrong
`--image-id` (rc 3) all refuse without writing anything. No GPU, torch, nsys, nvidia-smi,
VM, queue, okc or git action was used.

## Seal layout

`DEPENDENCIES.json` (12 runtime files: `checks.py`, `reference.py`, the pinned
`original_packer.py`, adapter/pins/sidecar/generated, source `MANIFEST.sha256`, the symbol
parser, the P4 tool) `ebea9015…`; `STAGING.json` (43 entries = 10 packet files + 33
ROOT-relative inputs incl. the exact SO and origin build) `2e2c0ba8…`; `ARTIFACTS.sha256`
over exactly `core entry worker analyze prereg test_source adapter_aa README .gitignore
seal DEPENDENCIES STAGING`; `SEAL.json` last with both shas, argv, caps and
`status/ timing_unrun/ no_hardware_claim`. `verify()` fails closed on any extra top-level
file, any payload change, any dependency change or any pinned-input change. The seal is
one-shot: `seal.py` refuses to replace an existing seal.

## Not established

No timing, no speedup, no current-BOARD / full-candidate / decode / serving claim, no
driver-SASS authentication (host bytes + mapped inode/device + native stamps only), no
2000-queued-replay stress (the pre-seal check is explicitly `UNRUN`), one shape and one
bank, and no transportable serving evidence (one standalone kernel, TP/EP serving layout
untouched). A promising GROSS_GRAPH result would still need a distinct prospective
current-baseline/full-candidate integration before any team use.

## Do not retry / authoring traps found

1. Do **not** compare `metadata_sha256`/`metadata_words` across A and B; they differ by
   design (policy). Only A vs AA must be equal, and each must equal its own pin.
2. Do **not** add any top-level file to the packet directory after sealing — the flat
   closure is exact. Notes belong in `dev/kb`, outputs in `h200/results/...`.
3. Do **not** rename the native basename/module for AA. AA renames only the adapter file
   and Python module; both adapter files are byte-identical.
4. Do **not** use `nameId` for kernel rows of a fresh nsys export; kernels carry
   `demangledName` (runtime/overhead carry `nameId`). The typed parser rejects any extra
   token such as `__restrict__` or `long long`, and no substring fallback exists.
5. Do **not** treat nsys durations, CUPTI overhead or logical metadata bytes as time.
6. Do **not** edit `ARTIFACTS.sha256`/`SEAL.json` in place or rename a used seal; a new
   experiment needs a new packet/seal.

## REVISIT

1. **Event-timing resolution vs the 1 % band.** The timed interval is the o8 GEMV alone
   (~3–5 µs) with the 1 GiB flush outside it. 8192 samples per process give a stable
   median, but per-event CUDA timestamp resolution (~0.5 µs) may dominate small
   differences; the AA arm is the guard. If AA leaves the band, report `INCONCLUSIVE_AA`
   and change the design (bigger work per replay, or chunked intervals) instead of
   loosening the band.
2. 2000 queued-vs-synced replay stress before any judge/BOARD use (graph-only launch, no
   async-copy/mbarrier/split-K change here, so this is the standard team gate, not a
   finding).
3. Other banks/shapes and a real serving-path A/B before any adoption claim.
