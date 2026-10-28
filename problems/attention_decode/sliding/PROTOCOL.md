# Sliding lab protocol and review notes

All performance conclusions remain CLAIMED until the result JSON and abstat support them. Phase 0 has MEASURED evidence from job 0276; no phase-1 win is established yet.

## Distributed-flag finalizer (initial argument; takeover review below)

The flags use the existing counter allocation's unused indices `[4096,8192)`. For a per-request grid, `bp = request * kv_pairs + kv_pair`; its flags occupy `bp * n_splits + split`, which is below `grid.x * grid.y * grid.z`. The host caps that product at 4096. Existing ordinary request counters use `[0,4096)`, and original parity/epoch arrays start at 8192. Flat registration areas above 30000 are unchanged. No flags are input-derived cache state, and every flag is reset within the timed call.

1. Each active split computes exactly its original assigned keys, with the original precision, shared-memory fences and MMA waits. The original merge emits FP32 atomics and reaches its existing all-thread CTA barrier.
2. Thread 0 releases its own flag. Split 0 is the designated finalizer. Warp 0 lanes acquire all `ceil(n_keys/chunk)` active splits' flags; empty splits do not contribute. The grid still contains trailing empty splits, but the finalizer never waits for them.
3. A warp barrier followed by an all-thread CTA barrier carries those acquired generic-global writes to every output writer. `fin_nc1` is unchanged: it reads the one-copy FP32 workspace, normalizes/gates, stores output, and zeros accumulators. No async-proxy access occurs to the flags or workspace.
4. Another CTA barrier waits for every finalizer output writer, then threads clear all flags for that request. CUDA stream/kernel completion precedes the next replay, so reset cannot race the next launch's publications.
5. The new path is enabled only after an occupancy query of the **actual chosen kernel instance** (including ONE/SPEC) says the grid fits. It is launched with `cudaLaunchCooperativeKernel`. The runtime ordinary launch path uses original last-CTA finalization if this check fails. This is not an occupancy-only forward-progress claim.

This argument reuses the existing original merge's generic-global publication via the CTA barrier. It does not claim generic-to-async proxy publication. Every hard3 `fence.proxy.async.shared::cta` remains. `NP_READ_PROXY_FENCE` is not used because no fence optimization is involved.

The finalizer is only an experimental implementation. It needs independent protocol review, block A/B, changing-input soak, nearby gate and sanitizers before any freeze. No result from its source or local compiler establishes runtime correctness.

## Ring experiment (CLAIMED mechanism)

Four/six 64-key slots replace three in a dedicated sliding module. Requested dynamic shared memory is at least 116 KiB, above half the H200's per-SM capacity, to force one physical CTA per SM. Splits are floor(SMs/request-pairs). Only a resource range that permits >=4 splits/request and has >=8 request-pairs uses this path; other grids use original dispatch. Registers/MMA/softmax precision and every fence stay unchanged. Fewer partials may reduce the reduction tail; deeper lookahead may reduce tile-loop waits. Both can also lose because each CTA does more work with fewer resident warps. The paired measurement decides.

## Timing and validation boundaries

`phase.py`: globaltimer records cross-SM CTA-start skew and same-CTA phase durations; clock64 records same-CTA cycle differences. Instrumented/uninstrumented times are both retained. First-tile wait is residual after Q setup. First-tile compute includes QK, softmax, PV and required synchronization. It does not individually time asynchronous overlapping MMA and scalar softmax. Output normalization/gating/reset/store is a combined interval, and stores are timed through CTA completion rather than DRAM acknowledgement. Launch/event/tail residual remains unattributed.

`ab.py`: five fresh processes for A/B and five for independently compiled A/A; cold 512 MiB L2 read and 300 us gate before every replay; alternating starting side, replay order and A/A-vs-A/B block order. Per-shape verdicts and actual weighted load-time sums are reported separately. `abstat` supplies the CI and noise verdict. A screening process does not establish a win.

`gate.py`: four QKV states, immutable historical cache/metadata, QKV changes on every one of >=2000 replays per sliding scored shape. Every replay compares all rows to that state's reference-approved hard3 output (max row-relative-L2 0.3%, plus no NaN/Inf), and compares the new FP8 cache bytes exactly. Full reference checks run before/after for all states. This covers changing activations and new KV, not changing page mappings on every replay. Independent seeds/metadata occur in the reference/nearby gates and A/B blocks.

Sanitizers are run on the changed sliding routes. The known hard3 flat-q8 synccheck report is recorded in the upstream `rebase/HANDOFF.md`; these experiments neither repair nor claim a clean sanitizer result for that unchanged full-layer kernel.

## Takeover review — Astra, 2026-10-28

Reviewed unchanged `cand_ready.py`, md5 `789c32a7c6cda4f54a42341da6e24250`.
**MEASURED source/primary-spec inspection: no new ordering or progress defect found
in the flag path under ordered, non-overlapping invocations. Runtime qualification
is still UNTESTED.** This review is the new owner's review, not another delegated
review or a sanitizer result.

Primary sources read for the judge's CUDA 13.0 / PTX 9.0:
[release/acquire and synchronization](https://docs.nvidia.com/cuda/archive/13.0.0/parallel-thread-execution/index.html#memory-consistency-model),
[CTA barrier semantics](https://docs.nvidia.com/cuda/archive/13.0.0/parallel-thread-execution/index.html#parallel-synchronization-and-communication-instructions-bar),
and [cooperative grid launch](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html#grid-synchronization).
PTX §§8.8–8.9 defines release/acquire synchronization and transitive base causality;
same-address generic operations preserve it. CTA barriers include prior `red`
writes. CUDA §11.7 documents cooperative launch with occupancy sizing for residency.

Source-specific proof and limits:

- **Publication (3940–3994):** all workspace `red` writers reach
  `csync<WS,NT>()` before thread 0's `st.release.gpu`. `WS` is false for the
  per-request instances, so this is the entire CTA, not only a consumer subset.
  For every workspace word X, the reduction on X precedes the writer barrier,
  flag release, matching acquire, finalizer CTA barrier, and final read/reset of X.
  The endpoints are the same generic address. The earlier mixed-proxy composition
  objection does not apply to this path; none of these accesses is TMA/WGMMA.
  All original proxy fences and precision operations remain in the source.
- **Fan-in (3995–4012):** warp 0 acquires each active split's individual flag.
  Lanes with no peer still reach the warp barrier; every finalizer thread reaches
  the CTA barrier. This propagates each lane's acquired publication to all output
  writers. No finalizer workspace load can precede completion of that fan-in.
- **Participation (4355–4409):** with `coop=0`, uneven splitting is disabled.
  `chunk = ceil(ceil(n_keys/64)/n_splits)*64`; nonempty splits are exactly
  `[0,ceil(n_keys/chunk))`. Split 0 is nonempty for valid inputs. Empty splits
  return without publication. A speculative-length miss exits `segment` before
  global publication (2468–2474), then repeats using the actual sequence length.
  The finalizer consequently waits on the actual active set, not the speculation.
- **Storage (3992 and 5216–5226):** `bp*n_splits+split` is a unique linear grid
  index, and the host checks total grid size <=4096. Flags stay in `[4096,8192)`;
  `_workspace` zero-allocates at least 32768 counter words. The ordinary counter,
  parity and flat-registration regions do not alias this range on supported
  challenge shapes. One copy (`nc=1`) matches `fin_nc1`'s addressing.
- **Reuse (4010–4017):** the finalizer clears flags only after all acquires and
  all finalizer writers reach the second CTA barrier. Other splits never read
  flags and have no payload writes after publication. Ordered kernel/graph
  completion precedes the next invocation. A second kernel sharing `_WS` on an
  unordered stream is outside this proof, as it is for the original workspace.
- **Progress (4962–5013):** occupancy is queried after ONE/SPEC kernel selection
  using the actual instance and dynamic shared memory. Only a fitting grid gets
  `resident=-1` and `cudaLaunchCooperativeKernel`; otherwise it runs the original
  last-arriver path. Launch failure throws. This is an actual cooperative launch,
  not an occupancy-only scheduling assumption. No polling cycle exists between
  producer splits: each publishes unconditionally before returning.

The guard's finite spin limit can still trap under extreme instrumentation or
device stalls; it is a failure, not a successful output. Hardware gates must
exercise the flag route, including short requests with empty trailing splits and
speculative metadata misses. `gate.py` now explicitly tests those misses and
checks cleared flag storage on every changing-input soak replay. These new tests
are PREPARED, not run on H200 yet.

## Phase-1 interpretation and next experiments

**MEASURED source inspection:** q8 sliding baseline selects `coop=1`, including
the tuned b32 case. `ready` also changes that to a single designated finalizer.
Thus a ready-vs-base delta cannot be attributed solely to distributed flags.
`cand_last.py` isolates the original last-arriver atomic counter / `fin_nc1` route
with the same split counts. It introduces no inter-CTA wait or new protocol.

`cand_fin4.py` uses the same last-arriver route and changes `fin_nc1`'s load group
from two to four independent row passes in its sliding module. Q1 still has one
pass; q8's four passes can issue their loads in one group. Row arithmetic, output
precision, reset writes and fences are unchanged. **CLAIMED mechanism:** fewer
serial workspace/gate load rounds may reduce the measured finalize interval;
extra register pressure/code size may instead lose. `fin4_vs_last` isolates this
change; both candidates also get independent comparisons against hard3.

Offline validation exhausts positive sliding key counts through 2055 and split
counts through 1024, checks flag bounds and finalizer row coverage, and compares
the exact original fence statement sequence and Apache header. It does not prove
GPU execution or measure latency. Ring4/ring6 remain unchanged pending real A/B.
