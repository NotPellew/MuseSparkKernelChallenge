# PR 4a · Implementation report

WGS is a registered SM90 JIT MoE operator in local commit
`2efa4c4d77732c1d9e2e88ed197beb66f3c09eb7` on `okc/muse-wgs-moe`.
The CUDA launch path, lossless packing, 384-token chunk loop, FP64 Torch
reference and numerical tests are implemented. Local checks verified packing,
the reference and the JIT build. Hopper execution, bitwise output agreement and
performance remain unverified.

## What moved

- The launch and device code live in `python/sglang/kernels/jit/csrc/moe/muse_spark_wgs/`.
  The TVM FFI launcher checks tensor layout and launches a cooperative grid on
  the current stream.
- `python/sglang/kernels/ops/moe/muse_spark_wgs/` contains packing, the
  caller-owned workspace API, the forward chunk loop and `forward_native`.
  The MoE registry records the JIT entry with an exact SM90 requirement.
- The tests are in `test/registered/kernels/ops/moe/`. Their FP64 comparisons
  retain the strict isolated-block limits of 0.130 absolute signed bias and
  2.70e-3 excess, plus the mixed-route limit of 2^-4.

The port drops the Torch extension build child, deadline, watchdog, startup
logging and load-time admission checks. It removes unused parameter and shared
memory fields and the dead global scratch regions. Grouped prefill, runtime
wiring, and weight-update handling belong to later changes. The CUDA package
keeps the original Apache-2.0 notices and the stream-K epilogue attribution.

## Local results

Commands ran from the SGLang worktree under the supplied CPU controls where
compilation or a test suite required them. The isolated test environment used
Torch 2.15.0+cpu. The JIT build used nvcc 13.4 and the repo's pinned TVM FFI.

| Command | Exit | MEASURED result |
| --- | ---: | --- |
| `python -m pytest -p no:cacheprovider -q test/registered/kernels/ops/moe/test_muse_spark_wgs*.py` | 0 | 5 CPU passes. All 159 Hopper tests skipped. |
| `python -m pytest -p no:cacheprovider -q test/registered/unit/kernels/test_kernels_namespace.py` | 0 | 111 passed and 2 subtests passed. |
| `python -m pytest -p no:cacheprovider -q test/registered/unit/kernels/test_fused_op_dispatch.py` | 0 | 75 passed after installing the CPU-side import dependencies. |
| `python pack_parity.py` | 0 | Both projection layouts matched G's bytes on one full-size expert per projection and format. Six comparisons covering 84,148,224 bytes. |
| `python compile_wgs.py` | 0 | Used SGLang's actual JIT loader with the target overridden to sm_90a in the local compile process. All three scale-format modules compiled, linked and loaded. |
| `pre-commit run --files <12 changed files>` | 0 | All applicable hooks passed, including CUDA formatting and test registration. |
| `git diff --cached --check`, `gitleaks git --staged --redact=100 --no-banner --verbose=false`, `git diff HEAD^ HEAD --check` | 0 each | Clean diff and secret scan. The staged patch was about 121 KB. |
| `h200/run.sh --check <OURS> <SGLang>` | 0 | Packet, G patch, pinned trees, Humming delta and P4 helper verified. |
| `bash -n h200/run.sh`, Ruff checks, fabricated scorer run, and `git apply --check` for the Humming delta | 0 each | The synthetic scorer emitted timing rows and stream diagrams and rejected wrong-path and A/A mutations. Humming's Python delta applied to the pinned main base. |

The first compiler probe used a partial architecture override and reached
nvcc with an invalid CPU-derived target. The corrected probe bound all JIT
target lookups and passed. The first lint run caught an abbreviated variable
name flagged by codespell. It was renamed and the hooks passed on rerun.
Earlier dependency-only collection failures were resolved for the focused and
namespace suites. Before the final dispatch pass, stock and PR 4a both
reported the same two missing-dependency errors under the same CPU environment.

Receipts are in the [managed CPU job artifacts](/home/yannic/.local/state/dev-job/jobs/20261120T100717-pr4a-env-2033ec0ef9a2/artifacts),
the [seal receipt](/home/yannic/.local/state/dev-job/jobs/20261120T102239-pr4a-h200-seal-15b400278d13/artifacts/output.log)
and the [packet fixture receipt](/home/yannic/.local/state/dev-job/jobs/20261120T102315-pr4a-packet-selftest-5363bb08a03b/artifacts/output.log).

## Numerical scope

**MEASURED on CPU.** G uses the same packing transforms for the checked
gate/up and down tensors in all three formats. The tests separately recovered
the original code and scale bytes and checked the Torch reference against a
constant-expert case with an absent route.

**CLAIMED from source.** With the same inputs, scale format, local expert
offset, SM count and 384-token partition, the WGS arithmetic has the same
projection rounding, stream-K reduction order and final slot order as G's
ordinary chunk loop. Workspace and shared memory offsets changed. The
workspace allocations shrink by about 36 MiB per stream from the source
formulas, including the omitted grouped path's two staging tensors.

**Unverified on Hopper.** The cooperative launch, CUDA graph capture and
replay, the FP64 tolerances, exact output bits against G, sustained scratch
reuse, backend comparisons and Nsight Systems export need the H200 run.
The bitwise comparison covers G's chunk loop. G's grouped path uses a
different partition of the stream-K work.

WGS folds route alignment and finalization into the cooperative launch.
It still stages activation tiles and stores FP32 route outputs in scratch.
At low token counts, launch gaps and streaming the selected weights can
dominate. At prefill widths, the 384-token loop can stream the banks again
for every chunk. The separate Nsight traces and the two memory traffic
models address where time moves across the three implementations.

## Handoff

The [sealed H200 packet](h200/PREREG.md) caps the script at **105 GPU-minutes**
on one H200, with 15 minutes of the approved window available for owner-managed
setup and teardown. The comparison uses identical synthetic inputs across WGS,
Marlin and the separate benchmark-only Humming archive from PR #51768.
The [PR draft](PR_BODY_draft.md) leaves the H200 numbers open, and the
[4b design](DESIGN_4b.md) records the runtime eligibility and weight lifecycle.
The local branch and base are in [branch.txt](branch.txt). The SGLang
checkout had no configured author identity, so the local commit uses a
per-command Codex identity. No Git identity settings were written.
