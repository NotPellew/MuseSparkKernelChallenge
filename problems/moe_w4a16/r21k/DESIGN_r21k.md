# DESIGN r21k: "zgc", deterministic z-producing K2 plus a grid-wide combine

Status 2026-10-27 ~20:00 UTC, Kimi MoE small-batch implementation lane. Base: `r20/cand_r20_fc.py`, unmodified. All work is in `r21k/`.

## 0. Why this lane

The independent feed probe (`dev/kl_probe/moe_feed_2026-10-27.md`, with its judge logs spot-checked) changes the target:

- L13 dequant is at its floor; this design does not touch it.
- On judge nodes the steady weight feed is already about 3.57 TB/s, the same as a flat LDG stream. This design does **not** assume the rental node's 4.4 TB/s and needs no feed improvement to win.
- The remaining exposed costs include the combine and kernel boundaries. The scored r19 profile (`profiles/cand_r19_fc.9578a411f18646a5.txt`) reports `moe_combine` spans of 4.1 us (bs1), 9.2 us (bs8), 20.4 us (bs16), and 16.8 us (bs32). These spans include PDL waiting, so they are an upper bound on recoverable time, not a promised saving.
- The current combine uses only bs CTAs (16 at bs16), each reading all of a token's local y rows and doing a full 4096-wide norm reduction. At small bs this leaves most SMs idle.

Opus's fsk is a different lane: balanced inter-column strips, a 16-consumer TMA engine, and a separate split-K combine. zgc keeps r20_fc's proven GEMM feed and tasking and instead removes the separate normalization/combine launch.

## 1. Decomposition

For buckets 1, 4, 8, 16, and 32 (bs 1-64), zgc runs:

1. the bucket's existing K1, including its existing DFL releases;
2. a new K2 variant with the same GEMM mainloop and DFL acquire polling, followed by a grid-wide flat combine. There is no K3 launch.

K2 changes only its epilogue and tail:

- It stores `z = y * (1 + post_norm_w)` instead of unscaled y. The BF16 norm weight is read directly; no wider weight copy exists.
- Each K2 task stores one deterministic sum-of-squares partial per (pair, row-group warp), rather than atomically accumulating a global sum.
- A per-pair arrival counter elects the last K2 task. One warp of that task sums the partials in a fixed order and writes `rstd = rsqrt(sum / 4096 + 1e-8)`, then resets the counter. Only the tiny norm finalization is last-arriver work; the expensive token combine is never serialized on one CTA.
- A cooperative grid barrier then releases every K2 CTA into a flat `(token, 8-column)` combine over the whole grid. Duplicate experts use the existing first-slot rule and sum their gate weights in slot order. Every output row is written, including all-zero rows.
- The DFL counters and grid-barrier scratch return to zero before kernel completion.

This differs from the old `fused_tail`/`MOE_FUSE` dead end: that made the last CTA combine whole tokens and serialized the large y reads and output work. zgc's last arriver reduces only 128-256 floats per pair; all CTAs then share the combine.

## 2. Determinism and synchronization

- Per-task partials have fixed addresses `[pair][rbg * RBG + r]`. RB1 has 256 partials/pair and RB2 has 128.
- CTA completion uses `__syncthreads`, a GPU release fence, and an acquire/release atomic add. The elected warp reads each partial in a fixed sequence and uses a fixed shuffle reduction. Which CTA arrives last cannot change the result bits.
- Arrival counters are zero in prepare and self-reset after each finalization. No output or input-derived state survives a call.
- The one-shot grid barrier has an arrive counter, an observed-release counter, and a release flag. Every CTA must observe the release before the second counter can complete; the last observer resets all three words. Thus the next call starts from zero and no CTA can miss a quick release/reset.
- The K2 launch is both PDL and cooperative. Co-residency is required by the grid barrier. Prepare tests every dispatchable size with its exact grid before enabling a bucket; any refusal keeps r20_fc's path for that bucket.
- DFL `rdy` is reset only after the grid barrier, when all K2 tasks (and therefore all required K1 releases) are complete.
- z/rstd reads use volatile assembly loads after the barrier, preventing invariant-load hoisting across it.

## 3. Byte and instruction budget

The GEMM mainloops and weight bytes are unchanged: 28.3 MB per touched expert, with no additional HBM weight traffic.

Per local pair:

| item | r20_fc K2 + K3 | zgc K2 |
|---|---|---|
| y/z stores | 16 KB FP32 | 16 KB FP32 (z instead of y) |
| combine z/y reads | 16 KB, expected L2 | 16 KB, expected L2 |
| norm-weight reads | in K3 | in K2 epilogue, same BF16 source |
| sumsq side traffic | none | 0.5-1.0 KB partial writes + reads; 4 B rstd |
| arrivals | none | one atomic per K2 task, not per element |
| combine reduction | full row reduction in bs CTAs | fixed partial reduction in one warp/pair |
| combine output work | bs CTAs | the entire K2 grid |
| launches | K1, K2, K3 | K1, K2 |

The extra K2 epilogue work is the norm-weight multiply and sum-of-squares that r20_fc previously did in K3, plus 128-256 float partial traffic per pair. It is small beside the 4096-element GEMM epilogue. The extra CTA barrier is once per K2 task; the grid barrier is once per call.

Expected latency, to be tested rather than assumed:

| bs | main recoverable cost | conservative zgc target |
|---|---|---|
| 1 | one combine launch and a single-token combine CTA | 1-2 us net after K2 epilogue/barrier |
| 8 | eight combine CTAs and launch/ramp | 3-5 us net |
| 16 | sixteen combine CTAs; 20.4 us profile span | 5-8 us net |
| 32 | thirty-two combine CTAs; 16.8 us profile span | 4-7 us net |
| 48-64 | same bucket-32 route | adopt only if paired nearby-shape measurements also win |

At bs16/32 even a 4 us net gain is about 3-4%; at bs1 the gain is smaller but the route must not expose extra latency. Adoption requires paired mean and median ratio <= 0.97 versus the exact r20_fc route, correct numerics, and no nearby-shape regression beyond the same threshold rule agreed for the bucket.

## 4. Why it can beat both r20_fc and fsk

- Against r20_fc, it removes one launch and replaces a low-parallelism combine with a grid-wide one while leaving the measured 3.57 TB/s feed untouched.
- Against fsk, it is much smaller and attacks a different term. fsk still pays a separate PDL combine that sums its split-K partials. zgc can also serve as a fallback if fsk's feed does not beat the judge's 3.6 TB/s ceiling.
- It does not depend on TMA, wgmma, a new weight layout, or a cheaper dequant. Local sm_120 tests therefore exercise the actual new arithmetic and synchronization path, although local timing remains non-evidence.

## 5. Risks and fallbacks

- **Profile span is not net combine cost.** The paired lab decides; if zgc does not reach <= 0.97, the bucket stays r20_fc.
- **K2 register pressure or spills.** Inspect sm_90a and judge register/local-memory reports. Any mainloop spill rejects the variant.
- **Grid-barrier overhead or refusal.** Measure it in the paired FULL route. Every dispatchable size is launched in prepare; failure falls back per bucket.
- **DFL/PDL ordering.** Keep the existing acquire polls. Run graph replay, adversarial routing, nearby-shape, and several-hundred-replay bitwise stress gates. Any mismatch rejects the route.
- **Atomic finalization cost.** There is one atomic per task and only a 128-256-float reduction on the last task. If this costs more than the old K3 reduction, reject rather than tune blindly.
- **Numerics.** z is FP32 and the norm reduction order changes. Require the existing `<1e-2` prepare bound and judge's 1.5% output tolerance; compare against both FP32 reference and r20_fc.
- **Memory.** Partial storage is at most `bs * 8 * 256 * 4` B (2 MB at bs256, 0.5 MB at bs64); rstd and counters are tiny. No persistent output cache exists.

Fallback is exact r20_fc per bucket, including its wsk routes at bs >= 91. The generator appends deterministic source/driver posts to `cand_r20_fc.py`; generated files must be byte-exact across runs.

## 6. Lab and gates

First lab: B = exact r20_fc route, Z = zgc with identical K1/K2 variants and DFL settings. Paired alternating-order CUDA-graph replays, cold L2, five synthetic routings, at bs 1, 4, 8, 16, 32 plus nearby 12, 24, 48, 64; skewed 16, 32, 64. Check output error, rdy/counter/barrier reset, and register/local-memory usage. No TMA ceiling probe is needed because the design makes no >3.6 TB/s assumption.

Before freezing: harness tests and scored shapes under graph replay, nearby sizes, normal/skewed/adversarial routes, and several hundred queued replays compared bitwise with a synced replay for every adopted bucket. Freeze only adopted buckets with TUNE/LAB off, regenerate twice and compare bytes, then run one exact-file `okc check`.

## 7. First judge result and the K3-only fallback

Check `6356224d0e744ec0` (5/5, timed r20_fc = 1.9716x) rejected zgc everywhere. Mean Z/B ratios were bs1 1.166, bs8 1.234, bs16 1.132, bs32 1.205, rising to 1.35 on skew. The z-producing K2 epilogue/finalization is therefore not adoptable; the separate flat-K3 control (zsf) is retained only to isolate its cost.

The cheaper fallback is **zcc**: leave K1/K2 and y untouched, and replace only K3 with CL=2 or CL=4 CTAs per token in one cluster. Each CTA computes its own 2048- or 1024-column slice and one norm partial per local pair. After `cluster.sync`, warp 0 sums the CL partials in rank order through DSMEM. All output math and y traffic are the same as the old K3; only the norm reduction layout changes. PDL `griddepcontrol.wait` still precedes every y read. Cluster co-residency is a launch property, so no cooperative grid barrier or cross-grid polling exists.

The second lab compares exact r20 (B), zgc (Z), zsf (F), and zcc with CL2/CL4. A C route is adopted only with paired ratio <= 0.97, numerics passing, and deterministic replay. If all routes fail, this lane stops rather than spending more checks on the rejected K2-epilogue family.

## 8. Combine lane closed; stage-packed TMA feed (ptx)

The actual second lab (reduced to B/C2/C4 plus K3 isolation) gave C4/B FULL ratios bs1 0.9931, bs8 0.9952, bs16 0.9972, bs32 0.9984. These do not meet the 0.97 adoption threshold, and the lab later failed at bs64 on both the local GPU and judge (`f038c6832d794f45`, setup failure). K3-isolated C4 was 5-7% faster but too small a component to matter. The cluster route is rejected, not frozen.

Opus's `aa9d638b` measurement changes the next lever: large 1D TMA copies beat LDG by 10-15% on the judge, while fsk loses that gain in cross-CTA y reductions and combine. **ptx** therefore keeps the board's tasking, full-row K2, K3, and all reductions, and changes only the existing PT feed:

- A lossless repack groups every (expert, row-group, super-step) into one contiguous stage. With RB2 the stage is `8 * 2 * 2304 = 36,864 B`; with RB1 it is 18,432 B. The producer issues one `cp.async.bulk` per stage instead of up to eight smaller copies.
- Empty barriers use one arrival per consumer warp after every lane's `fence.proxy.async.shared::cta` and `__syncwarp`, rather than 256 per-thread arrivals.
- Two stages and the existing register-x path (no shared-memory x ring) keep two CTAs/SM at every targeted size. A one-stage local twin is for correctness only.
- Route K changes only K2 and retains the board K1's DFL releases and the new K2's existing acquire polls. Route A changes both GEMMs with DF off, explicitly measuring the value of DFL overlap against the feed gain.
- K3 is the original `moe_combine`, and y rows remain whole; there is no fsk split-K partial reduction, no grid-wide combine, and no cross-CTA wait.

The ptx lab reports FULL B/K/A and K1/K2-isolated B/PTX ratios. Adoption still requires <= 0.97 paired mean and median, clean numerics, and deterministic stress. If K wins, K1's baseline DFL path remains untouched; if A wins, the DF-off cost is included in the measurement.
