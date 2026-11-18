# Candidate A — tiled MoE route planning

**Stage 1 passed. Candidate A is ready for Opus review.** The full patch on SGLang `297e54fd` includes scored v2g-r1. Its MD5 is `fcaab758fcb8a0f8a6a2bd56aabc2bee`. At 16,384 tokens the route planner took **69.6 µs versus 285.5 µs** on the local RTX 5070 Ti, a **4.10× planner speedup**. My conditional serving-score estimate is **1.262× stock**, compared with v2g-r1’s measured **1.2534×**. I recommend the held **16-user check** after Opus reviews these bytes. Only the judge can establish the serving gain. [Local measurements, lines 2–4](evidence/local_summary.csv) · [Scored r1, frontier](../m0e_v2g_20261116/scored_run_711ba70c366e4e05_20261117T043638Z.json) · [Score sensitivity, lines 2–5](evidence/load_sensitivity.csv)

## Where the time goes

**MEASURED, single H200, retained trace.** On layer 59, rank 0, real expert weights and uniform synthetic routes, the median profiled regrouped call at 16,384 tokens took **6.867 ms**. The fused expert kernels occupied **5.003 ms**. The first kernel began **1.175 ms** into the call, and the nested host planning range took **0.737 ms**. These intervals overlap. At 8,192 tokens, the first kernel began **1.213 ms** into a **4.223 ms** call. The older job's separate speed gate was invalidated by variable clocks. This trace identifies work and its order on one rank. The eight-GPU phase split remains unknown. [Trace-derived ranges, lines 1–4](evidence/h200_ranges.txt) · [Original clock verdict, line 5](../../h200/results/m0e_20261116T090449Z/raw_results/50_v2e/V2E.md) · [H200 operations, waits and floors](evidence/h200_ops.csv) · [Measured H200 timeline](evidence/h200_lane.svg)

The expert kernel is the largest measured component. Its three matrix multiplies have an ideal compute floor of about **39 µs per full 384-row regrouped launch**, derived from `384 × 6 × 4096² / 989 TFLOP/s`. That floor omits weight decoding, communication and the expert epilogue. The planner presented a smaller opportunity that could be exercised locally without changing any expert arithmetic. [Operation-level floors](evidence/h200_ops.csv) · [Hardware constants, lines 16–24](../../dev/tools/sol_gate.py)

## What changed

v2g-r1 built long integer keys, globally sorted every expert choice and assembled padded rows through a sequence of PyTorch operations. Candidate A counts routes in tiles, scans the counts for each local expert, then sorts unique `(expert, lane)` keys **inside each tile**. A route's destination is the first padded row for its expert, plus its expert's count in earlier tiles, plus its ordinal inside the tile. That gives exactly the old ordering by expert, token and slot, including the padding and the inverse map used by the final weighted sum. Every call computes its plan from its current routes. [Planner implementation, starting at patch line 2537](patch.diff)

One host copy of the expert counts still determines the number of launches and whether to split a heavily routed pass. The fast path accepts CUDA int32 ids with safe 32-bit offsets. A bounded scan handles short columns in one GPU program per expert, and larger columns use the general scan. The caller makes strided ids contiguous once. The preceding revision exposed a genuine r1 failure on a transposed id tensor. The final forward test covers it. The WGS extension, launch arguments, expert weights, FP32 router and finalize, BF16 boundaries, collectives and graph predicates remain byte-identical or execute the same statements. [Layout reproduction, lines 1–4](evidence/layout.txt) · [Exact applied files](evidence/tree.md5)

## Local measurements

**MEASURED, synthetic routing, single RTX 5070 Ti.** Each sample includes host planning, its internal device-to-host copy and completion of all planner output buffers. This node executes eagerly inside the breakable prefill graph. The test used all six orderings of r1, A and a second r1 arm, with matched routes, warm kernels and 24 measurements per arm and size. The profiler ran separately. [Raw paired samples](evidence/final_plan.json) · [Median and paired savings, lines 2–4](evidence/local_summary.csv)

| Tokens | r1 median | A median | Second r1 median | Median paired saving |
|---:|---:|---:|---:|---:|
| 8,192 | 278.8 µs | 66.8 µs | 282.9 µs | 207.5 µs |
| 11,519 | 286.1 µs | 67.2 µs | 291.9 µs | 220.0 µs |
| 16,384 | 285.5 µs | 69.6 µs | 290.1 µs | 217.2 µs |

**MEASURED.** At 16,384 tokens, the original planner generated **70 device activities**. A generated **five** — histogram, prefix scan, count transfer, row initialization and stable scatter. Peak live tensor allocations above the pre-call level fell from **7,387,136 B to 1,847,808 B**. The first implementation still spent **67.265 µs** in PyTorch's outer-dimension scan in a separate trace. A's per-expert scan took **1.569 µs** in its trace. The remaining elapsed time includes dispatch and the host round trip. Full-call medians above are the clean timing evidence. [Device activities and allocations, lines 16–17](evidence/targeted.log) · [Earlier scan, line 3](evidence/75ed_targeted/local_v2i_ops.csv) · [A's five activities, lines 2–6](evidence/local_v2i_ops.csv) · [Local timeline](evidence/local_lane.svg) · [A operation times and modeled bandwidth floors](evidence/v2i_floors.csv) · [r1 operation times and modeled bandwidth floors](evidence/r1_floors.csv)

## Expected effect by load

**CLAIMED sensitivity.** If each H200 rank saves the local **217.2 µs** on the serving critical path, a representative first prompt saves about **59 ms per conversation**. This assumes 60 MoE layers and 74,160 / 16,384 large-chunk equivalents. The calculation excludes later-turn gains, uses the published rung means for wall time, and reinterpolates throughput at stock per-user speed. Actual chunk counts, overlap, CPU pace and rank imbalance can move the result. A zero or negative serving gain is possible. [Model and formulas](tests/summary.py) · [Per-load inputs and results, lines 2–5](evidence/load_sensitivity.csv)

| Users | MEASURED r1 frontier | CLAIMED A frontier | CLAIMED raw throughput gain |
|---:|---:|---:|---:|
| 1 | 1.2685× | 1.276× | +0.35% |
| 4 | 1.2614× | 1.270× | +0.55% |
| 16 | 1.2493× | 1.258× | +0.70% |
| 32 | 1.2345× | 1.243× | +0.71% |

Use **16 users** because the same configuration has an exact-r1 check at **1.240×** and a scored c16 point at **1.2493×**. Compare the new check with that check as well as the scored point. Prior run-to-run variation is comparable with the forecast. No flag change accompanies the patch. [r1 check, lines 229–246](../m0e_v2g_20261116/check_eaba435e09d74f2c_20261117T094514Z.json)

## Stage 1 receipts

**MEASURED on the selected patch.** Live rules, public API and `llms.txt` were read. The retained checker enforces every live forbidden name plus additional names. Its other patch constraints match. Checker self-test passed, the patch was CLEAN and all **19** resulting file hashes matched after strict application to the pinned source archive. Patch size is **196,533 B**. The parent patch is `b74ab50871dffaa5ac1d7f9aef3d05f4`. [Rule comparison](evidence/rules_check.txt) · [Patch bytes](evidence/selected/patch_md5.log) · [Strict application](evidence/selected/make_tree.log) · [Checker verdict](evidence/selected/check_patch.log)

- **MEASURED integer equality.** All **68** planner cases matched r1 in padded row count and every produced field, including tile tails, masked slots, all-local, all-remote, a single local route, heavy skew, recursive-split conditions and both sides of the prefix-scan limit. [Case inventory](evidence/final_plan.json) · [Execution receipt, line 2](evidence/targeted.log)
- **MEASURED integrated numerics.** Six calls to `FastMoe.forward_regrouped` used a WGS stand-in and the actual GPU finalize. Every BF16 element matched r1. Each row met the 1.25× r1 error bound against an independent FP64 reference for the stand-in's computation. This included the recursive split, empty rank, int64 fallback and strided ids. Corrupting the token map changed **1,415,918** output elements. [Forward cases, lines 2–58](evidence/final_forward.json)
- **MEASURED compilation.** Four new Triton programs produced Hopper cubins across **seven** compiler cases, including the largest single-program scan. The assembler reported zero spill stores. The inherited proof covers the compiled WGS source. [Hopper compilation receipts](evidence/hopper_cubins.json)
- **MEASURED regression result. All 31 suites passed on these bytes**, including 117 CPU fixtures, the compiled WGS identity proof, standalone route/finalize tests, admission memory controls, release-image capture/replay and row-sharded GEMM comparisons. [Suite summary, lines 1–32](evidence/selected/SUMMARY.txt) The version-specific identity check pins both runner digests, and compares every other file in that historical assertion byte for byte. All **47 of 47** inherited negative controls failed for the required reason, including the one-comment mutation in the new runner. [Control results, lines 1–48](evidence/controls/NEGATIVE_SUMMARY.txt) · [Stage record](STAGES.log) [Harness adaptation](tests/stage1.py) · [Negative controls](tests/controls.py)

## Risk and qualification

- **Agreement.** The metadata determines the order of floating-point work downstream. Exact map equality and the mutation test address that failure mode locally. Real checkpoint agreement, KL and output lengths on the serving node are unmeasured for A.
- **TTFT.** The expected benefit is concentrated in long prefill. First-use Triton compilation, host scheduling and the slowest rank could offset it. The inherited load-time regroup self-test exercises the new path. The judge's TTFT at each load is unverified.
- **Memory.** The isolated planner allocated less transient memory. Full-node KV capacity, graph-pool effects, allocator fragmentation and memory versus stock need the serving run.
- **Crash or fallback.** Local execution and Hopper cross-compilation covered different failure modes. This run did not execute A on an H200, start an eight-rank server, inspect real-weight outputs from A or run a judge job. No prior H200 waiver or judge verdict is transferred to these bytes.

## Decisions I made

I chose the integer planner for A because a single GPU can verify all planner outputs directly and the retained H200 trace shows a delay before expert work starts. A real-weight single-H200 run would refine the MoE timing. The held judge check measures whether that delay is exposed at TP8/EP8. I kept the existing eager-node boundary and used the local GPU for exact route-map and forward tests. The run ledger records both superseded revisions and the target compilation scope. [Run ledger](evidence/runs.txt)

## Reproduction and scope

The session was `20261117T225759-v2i-stage1-6630839f17ad`. All heavy commands ran through dev-job, pinned to CPUs 6, 7, 14 and 15 at nice 19 and idle I/O priority. GPU execution used `dev/gpurun`. The check used anonymous organizer endpoints, the existing judge image by digest and the public SGLang source archive with SHA-256 `585180253713ecc350880d30b8335bbfd8e203256121bfe571c9270f5a501591`. No VM, quota, secret or Git mutation was needed. [Source and digest check](tests/stage1.py) · [Resource wrapper](tests/managed.sh)

For a fresh run, use a private repository copy that preserves the packet layout. Keep the input files in its evidence directory and start with empty destinations for the new positive and control outputs. Put the verified archive at `$DEV_JOB_SCRATCH/base.tgz`, its extracted tree at `base/`, the same source with v2g-r1 applied at `r1/`, and the pinned lint binaries under `lint/bin/`. From the repository root in the managed session, set `V2I_STAGE_DIR=selected` and run the following through [the resource wrapper](tests/managed.sh).

```bash
packet=serving/m0e_v2i_20261118
python3 -B "$packet/tests/stage1.py"
bash "$packet/tests/extra.sh"
python3 -B "$packet/tests/controls.py"
```

The suite runner requires both exit code 0 and the parent harness's pass marker for each positive suite. The source adapter replaces Git archive acquisition with the hash-verified tarball and preserves the strict apply and file-list checks. Two preliminary patch revisions have separately labeled receipts. Neither supplies a pass to the selected MD5.
