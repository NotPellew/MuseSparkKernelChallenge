# One-rank real-weight prefill MoE comparison

**Decision.** Advance B to further serving qualification if its real-router proxy improves the complete MoE call by at least 20% at 16,384 tokens and 10% at 8,192, with the numerical, memory, control and trace gates below. Otherwise retain A. This is a report-only experiment. The result estimates one EP rank on one layer. It supplies no eight-GPU serving score, TTFT, stage 2 or stage 3 verdict.

**Budget and operator.** Request one start, one H200, 90 GPU-minutes maximum including VM startup and stop. T3 checks the fresh spot price is strictly below $3/GPU-h, the remaining total allocation covers this batch, the last start attempt was at least an hour ago, and the external stop fuse is armed. Set the absolute deadline from the start attempt. The host script clips its body to the earlier of 70 minutes and five minutes before that deadline. The exclusive queue guard ends when the host signals completion or timeout. T3 stops the VM on all exits and verifies STOPPED. The queue and stop watchdog are owned by T3.

## Inputs and paths

The sealed A is fcaab758fcb8a0f8a6a2bd56aabc2bee. C is a separate tree copied from the same A patch, with its own process, bank and extension build cache. B is the exact patch named in SEALED.md5. The primary runner checks this manifest against the seal supplied by the release before fetching slices or loading models. The judge image uses the v28 immutable digest and Linux/amd64 configuration. Each arm checks its actual imports and verifies every installed patch blob. Every loaded layer passes the same model preparation and admission as the real public SGLang forward.

Use L59/r0, the v28 nsys item, with all 32 local experts, all public checkpoint ranges for the expert tensors, scales, final norm and router (914,373,632 bytes). The v28 range fetcher checks the official content addresses and reads the pinned public mirror without credentials. The input is the v28 BF16 normal proxy for the experts. R uses the real router with independent BF16 normal input. U and S use v28's uniform top-eight and skewed route constructions. Both token counts and all three route sets run on each arm. Stock generates the inputs once and saves all bytes and their fingerprints privately. The harness retains timings and statistics. Tensor payloads remain in disposable VM scratch.

Stock Marlin runs once to produce a full reference for every cell. A separate FP64 reference reads checkpoint-native weights independently and reconstructs NVFP4 values. It uses the independent m0_box.ref_reference with stock-scale first rounding, BF16 activation boundaries, gain before norm and final BF16 conversion. For each workload it computes 128 full output rows, including every local route, at evenly spaced positions in the ordered list of tokens with any local route. The set is fixed by the routing, spans the full call and contains 4096 channels per selected row.

Verify the fast path immediately after each load and before timing every shape. A and C must execute only chunks of up to 384 rows with total rows equal to the observed count rounded separately per expert to 64. B must call only the grouped extension once per 4096-token stripe. Both require one real graph break and two recorded graph segments. The scorer re-reads these data and separately verifies the actual kernels in the nsys pass.

## Measurement

After the post-restart throwaway loads of stock, A, C and B, run fresh processes in these six blocks, left to right.

| Block | Order |
|---|---|
| 0 | A C B |
| 1 | B C A |
| 2 | C B A |
| 3 | A B C |
| 4 | B A C |
| 5 | C A B |

Each cell uses the actual publicly dispatched expert layer inside SGLang BreakableCUDAGraph. Its initial and terminal tensor copies are captured, and its production eager MoE node runs between the segments on replay on both arms. Every run includes all routing, the A host synchronization or B device plan, expert computation and finalize. The same enclosing graph and synchronization bounds apply to A, C and B. Measure 768 unprofiled replays on static input after 24 warm-ups, synchronizing after each. Record wall and event times of every replay. Separately measure 24 complete eager calls with the same timing boundaries. Only replay wall time is decisive.

The VM first enumerates supported (memory, graphics) steps. With the highest supported memory step, choose the highest listed graphics clock at or below 1320 MHz. Lowering the rate leaves power-cap margin on this compute-heavy probe. Log clocks, active throttle bits and utilization at 100 ms per cell in each unprofiled and nsys process. Re-read the raw CSV and require at least ten busy samples, the supported target pair read back on every busy sample, constant clocks and no P4 slowdown bit. A frequency request alone never qualifies a result. The speed applies at the measured rate. The time ledger's advertised-peak floors are optimistic hardware lower bounds.

Profile independent fresh processes in the order A then B at 8192, B then A at 16384. Each process records two complete eager calls and two real graph replays for each set under distinct NVTX ranges. SQLite feeds an operation CSV containing all device kernels, copies and memsets with duration and per-stream gaps. Separate host-API and phase CSVs expose time before the first projection, D2H count, bytes and copy time, host synchronization between the D2H submit and first projection, total projection/gather time and finalization tail. Every A region must contain D2H and every B region must be free of D2H. CPU submit timestamps classify host-late gaps. Scheduled waits without a known dependency stay unattributed. The per-stream diagrams and floors use the profiled traces only. These measurements also require P4. No profiler runs during clean timing.

## Gate

For each cell and block, take each arm's median complete graph wall time. Divide the geometric mean of A and C by B's time. Use the median of these six ratios for the headline. Require the median absolute log A/C discrepancy to be no more than log(1.03) on every cell. Require each real-router block above 1.03, the median real-router improvements in the Decision paragraph, and at least 0.97 on every cell. These classify whether the one-rank effect merits further work.

Compare complete eager and graph outputs with the same stock tensor and warm-A tensor. All values must be finite. Rows with no local routes must be positive zero. B's pooled relative L2 error against stock must be at most 1.25 times the worse A/C value. Its maximum relative row error must be at most 1.5 times that baseline. B's change against warm A is bounded by 2.5 times the larger stock-to-baseline or observed A/A pooled relative error. On the independent FP64 rows, B must reach at most 1.25 times A's pooled relative error in every shape, set, block and execution mode. Each of the 128 individual rows must also stay within 1.25 times the larger of its A and C FP64 errors. A zero FP64 denominator requires exact zero error on all arms. Arithmetic comparisons use rates or norms, allowing nondeterministic reductions. Require B's incremental peak through one full forward and graph capture/replay to be within 2,000,000,000 bytes of each baseline. Retain steady-state replay peaks separately. Server graph-pool and KV capacity require serving qualification.

ADVANCE or KEEP_A is a completed measurement with exit 0. Missing data, wrong paths, insufficient or invalid clocks, inconsistent references, nonfinite output, A/A beyond noise, incomplete profiling or an expired cap produces INVALID and exit 3. A numerical or speed miss with otherwise complete evidence yields KEEP_A. Decisions, raw block ratios, separate eager/event times and per-operation traces are retained. Any change to these rules or the candidate requires a newly sealed batch.


## Queued replay diagnostic

After clean timing, independently reload A and C to compute synchronized references for both R sizes on three distinct whole inputs. Keep each token's activation, all eight IDs and weights together and cyclically rotate the token axis by 0, floor(T/3) and floor(2T/3). Check all three input fingerprints differ for each tensor and every reference comes from the intended kernel path. B runs twice synchronized per variant, then captures one CUDA graph of the exact production FastMoe.forward_regrouped call, including its device plan, grouped projections and finalize. The extension witness must record the actual B launch sequence at capture. This pass is separate from the measured SGLang graph comparison.

Queue exactly 2,000 replays of that same graph at each token count, cycling variants on the same static buffers. Enqueue device-to-device copies of all three tensors, replay B, then replay the corresponding device validation graph on the same stream. All 4096 output channels on every token participate. There is one synchronization after queuing all 2,000 calls. Per-input device counters must read 667, 667 and 666. Retain maximum pooled and per-row relative L2 errors against synchronized B and A, and counts of nonfinite, nonzero-on-zero and out-of-band calls. Every count of bad calls must be zero for ADVANCE.

For each norm against synchronized B use a bound of 1.25 times the largest of the independently loaded A/C difference, B/B synchronized difference and 2^-24. For the norm against A include synchronized B/A in the maximum. The floor accommodates finite FP32-order variation when controls agree. A zero reference row requires exactly zero output. The scorer recomputes all four bounds and checks raw extrema against device counters. An observed replay-only failure keeps A. An incomplete count, wrong path or corrupted reference invalidates the experiment.

The diagnostic covers one real layer/rank, two prefill shapes and three routing/input arrangements per shape. It does not cover every scored shape, topology or serving mode for a formal submit. The three extra fresh processes have caps of 180, 180 and 480 seconds, all within the existing body and absolute VM deadlines.
