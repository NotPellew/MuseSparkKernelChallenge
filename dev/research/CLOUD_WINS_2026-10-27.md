# Cloud wins, 2026-10-27

Candidates only. Nothing here was timed. This sandbox has no GPU and no `okc` token, so the numbers below are occupancy and byte arithmetic against the 2026-10-27 profiles (`dev/research/bottlenecks_2026-10-27.md`, `dev/kl_probe/moe_feed_2026-10-27.md`, job `9578a411` for MoE, job `9a6aabaa` for bf16). A check that lands inside CI noise (±1.5%) is a tie.

CPU proof of the schedules: `python3 dev/research/check_cloud_wins.py` (no torch). It passed in this sandbox.

Board files were not modified. Each candidate is a full copy of the current best file with one knob changed, so `okc check` can take the file as-is.

| rank | candidate | where it pays | expected score move | confidence |
|---|---|---|---|---|
| 1 | `problems/moe_w4a16/cand_cloud_k2grid.py` | MoE bs=1, and the same kernel inside decode at T=1 | MoE **+0.5% to +2.2%** if K2 drops 1–4 µs. Decode decode1 load only, a few tenths of a percent | medium |
| 2 | `dev/r12/cand_cloud_sk256.py` | bf16 qkv, m=256 only (verify32) | **~+0.9% bf16** (1.376 → ~1.388) if Triton holds cuBLAS's per-SM rate. Can also lose | medium-low |
| 3 | `problems/decode_layer/cand_cloud_k2grid.py` | same K2 grid as rank 1, inside the frozen decode layer | same 1–4 µs on the T=1 MoE, on top of rank 1 | medium, and only worth a check after rank 1 wins |
| 4 | `problems/moe_w4a16/cand_cloud_pl2.py` | MoE buckets 1 and 4, K2 L2 prefetch depth 1 | 0 to ~1 µs at bs1. r14's wider prefetch lost, so this can cost time | low |
| 5 | `problems/attention_decode/cand_cloud_v1split.py` | sliding verify, batch 1 only | 0 to ~+1.5% attention. A prior lab read split 17 as about neutral | low-medium |

Prefill: no candidate. The boundary kernels and the extra `_dequant_p` round trip are real, and they are not a small correct-by-construction edit. KPS2 is already the shipped schedule; MINB2 was measured slower.

---

## 1. MoE K2 grid, bucket 1, `c2` 3 → 1

**File.** `problems/moe_w4a16/cand_cloud_k2grid.py`, copied from `cand_r19_fc.py`. Only `DEFAULTS[1]` changes: the K2 CTA-per-SM field goes from 3 to 1. K1 stays at `c1=2`. Buckets 4 and up, and `DEFAULTS_BOARD` (the DF-off fallback), stay at `c2=3`.

**What the schedule does.** `task_of` with LH bit 5 clear is grid-stride: CTA `b` of `G` owns tasks `b, b+G, b+2G, ...`. `my_nt` is 0 when `b >= T`, else `ceil((T-b)/G)`. Every task id appears once, and the busiest CTA has at most one more task than the idlest. `dev/research/check_cloud_wins.py` checks that for T in {1, 7, 128, 256, 333, 396, 512, 1024} at both grids.

**Why it should be faster.** H200 has 132 SMs. Bucket-1 K2 is `(8, 4, 1, 1, dss=18945)`. `18945 % 64 = 1`, so the register ring is one stage, and `18945 & 32 = 0`, so the schedule is grid-stride. Profile at bs1 (feed doc, job 9578a411):

| | c2=3 (board) | c2=1 (this file) |
|---|---|---|
| grid | 132 × 3 = **396** | 132 × 1 = **132** |
| tasks at ~2.6 local experts | 333 | 333 |
| idle CTAs | **63** | **0** |
| tasks per live CTA | 1 | 2 or 3 |

Those 63 CTAs still run `build_routing` and then return (`my_nt == 0` returns before the ring). The 333 live CTAs each have a single 73.7 KB task, so the ring never issues the next task. K2 is 12.9 µs against a 6.8 µs stream ceiling at 3.6 TB/s: about 6 µs of non-stream time, inside the ~14 µs K1+K2 gap. Cutting the grid removes a wave of prologue and lets each CTA cross two or three tasks.

**Score.** Six MoE loads count equally. bs1 is 33.04 µs. A 1 µs cut is `33.04/32.04`, and `1.031^(1/6) ≈ +0.5%` on the MoE geomean. A 4 µs cut is `+2.2%`. bs8 and above pick buckets 8, 16, 32, 128, 256 and do not see this knob. bs=2 is a log-distance tie between buckets 1 and 4, broken toward 1, so the nearby shape uses the same grid. bs=3 is closer to 4 and stays on the board config.

**Risk.** In-flight weight bytes at c2=3 are ~55 KB/SM; at c2=1 they fall to one CTA's ring, ~18 KB/SM. Little's law at 3.6 TB/s wants ~22 KB/SM, so one CTA is near the line and can expose the 3.4 round trips per SM. The older c2-vs-c3 sweep that picked 3 was on a pre-L13 kernel. This can lose 1–2 µs. It is in its own file so a loss does not hide the prefetch experiment.

**Test.**

```bash
python3 dev/research/check_cloud_wins.py
# on the GPU box, after the usual weight setup the file's prepare() already self-checks:
dev/gpurun python -c "
import importlib.util
p='problems/moe_w4a16/cand_cloud_k2grid.py'
s=importlib.util.spec_from_file_location('cand', p)
m=importlib.util.module_from_spec(s); s.loader.exec_module(m)
print('bucket', {b: m._pick({'table': m.DEFAULTS}, b)[3] for b in (1,2,3,4,8)})
"
```

The print must be `{1: 1, 2: 1, 3: 2, 4: 2, 8: 2}` (`_pick` returns the choice tuple; index 3 is K2 `c2`). Then a graph-replay compare of `kernel_fn` against `problems/moe_w4a16/reference.py` at bs 1, 2, 4, 7, 8, 32, 256, including one skewed route. `prepare()` already refuses the build if its fp32 self-test fails.

**Check to spend.** `okc check problems/moe_w4a16/cand_cloud_k2grid.py` on `muse_moe_w4a16`. Read the bs1 row. Withdraw if bs1 is slower outside CI; the other rows should match the board because their tuples are unchanged.

---

## 2. bf16 qkv m=256, 128 CTAs, MODE 0

**File.** `dev/r12/cand_cloud_sk256.py`, copied from `cand_r12_a.py`. One new `SK_TABLE` row:

```text
('qkv_gate', 256): ('sk', (144, 32, 128, 1, 8, 3, 1, 0, 0))
```

`(BN, BM, BK, split, num_warps, num_stages, evict, mode, stream)`. The existing `('qkv_gate', 32)` row is unchanged. o, unpooler, and pooler m=256 stay on their current cuBLAS / cuBLASLt entries.

**Geometry.** N=2304, M=256, K=8192. Tiles = (2304/144) × (256/32) = 16 × 8 = 128. `nkb = 8192/128 = 64`. `split=1` divides `nkb`, `stream=0`, so each CTA owns one whole tile and stores directly (`nmine == nkb`). MODE 0: no FP32 atomic on the output. 8 warps → 144×32/256 = 18 fp32 accumulators per thread. `check_cloud_wins.py` checks the cover and a toy integer GEMM reduced in split order.

**Why it should be faster.** The scored kernel is cuBLAS nvjet 96×64, grid 8×12 = **96 CTAs**, 19.3 µs kernel / 19.59 µs scored, ~500 TFLOP/s. The tensor pipe on the active SMs is 73.7%; 73.7% × 96/132 = 53.6% of the chip, which is 500/989. Occupancy penalty `132 × ceil(G/132) / G`:

| grid | penalty vs a full 132 |
|---|---|
| 96 (cuBLAS) | 1.375 |
| **128 (this row)** | **1.031** |
| 144 (an earlier draft, 72 tiles × split 2) | 1.833, worse than 96 |

Same per-SM rate: 19.3 × (96/128) = **14.5 µs**, about 4.8 µs off verify32's qkv. verify32's five layers sum to 85.9 µs, one of six equal loads, so the geomean moves by about `(85.9/81.1)^(1/6) − 1 ≈ +0.9%` (1.376 → ~1.388). That matches the corrected figure in `dev/research/ideas/SECOND_userideas_2026-10-27.md` (they used 132 CTAs and charged a 1 µs reduce; this row is 128 CTAs and split 1, so there is no reduce).

**Why o and unpooler are absent.** unpooler m=256 already runs ~128 CTAs at ~690 TFLOP/s. Replacing it with Triton would spend a check to confirm a kernel that is already full. A 144-CTA qkv tile, which was the first draft here, has a 12-CTA second wave and a worse penalty than 96 CTAs.

**Dispatch.** `kernel_fn` sends a shape through the table only when `_r11_ours` is true. Scored m is in that set. qkv's `R11_OURS` is `(1, 16)` plus the scored set, so m=129..255 and the m=512 correctness case stay on `F.linear`. `R11_OURS` was not widened.

**Risk.** Triton has to match cuBLAS's per-SM efficiency on a 42 MB working set. It never has, at this shape. BN=144 is a multiple of 16 and not a power of two; if the compile or the launch throws, `_sk_post` keeps the cublas row (the prepare log must contain `qkv256:sk`). If the kernel launches and is merely slower, the table still switches, and the check gets worse. Do not submit that binary. 18 accumulators plus 3 stages can spill; a spill turns the 4.8 µs into a loss.

**Test.**

```bash
python3 dev/research/check_cloud_wins.py
dev/gpurun python -c "
import importlib.util
p='dev/r12/cand_cloud_sk256.py'
s=importlib.util.spec_from_file_location('cand', p)
m=importlib.util.module_from_spec(s); s.loader.exec_module(m)
print(m.SK_TABLE[('qkv_gate', 256)])
"
```

Then `prepare()` on a real weight dict and read `[table+sk]`. `qkv256:sk` means the row installed. Compare `kernel_fn` to `F.linear` at m=256 qkv (rel L2 and the power-of-two probe rows; router tolerance does not apply). Time it the way the judge does: CUDA-graph replay of `kernel_fn`, cold L2, through `dev/gpurun`.

**Check to spend.** `okc check dev/r12/cand_cloud_sk256.py` on `muse_bf16_proj`, after the local graph replay beats the cublas row by more than 1.5 µs. A check that only proves the row launches is not worth the quota.

---

## 3. Decode, the same K2 grid

**File.** `problems/decode_layer/cand_cloud_k2grid.py`, copied from `cand_o11a_cz_frozen.py`. Only `_ms_DEFAULTS[1]` K2 `c2` goes from 3 to 1. `_ms_DEFAULTS_BOARD` stays at 3. Attention, qkv, o, router, and the other MoE buckets are the frozen o11a route.

Decode's MoE is this same family (`_ms_FEATURES` still has `PF=0`). T=1 hits bucket 1, so d1 sliding and d1 full both launch the 132-CTA K2. Verify batch 1 is q_len 8, which picks bucket 8 and is unchanged. K2 at d1 sliding is 16.3 µs of an 80.69 µs case. The MoE check is the one that tells you whether the 132-CTA grid is faster; spend `okc check` on `muse_decode_layer` only if that MoE row won.

Local test is the same graph-replay compare against `problems/decode_layer/reference.py`, T=1 and T=8, sliding and full. `python3 dev/research/check_cloud_wins.py` already asserts the decode tuple.

---

## 4. MoE K2 L2 prefetch, depth 1, buckets 1 and 4

**File.** `problems/moe_w4a16/cand_cloud_pl2.py`. `FEATURES['PF']` stays 0, which is what makes the r14 PL2 branch live: `!MOE_PF && !GATED && !CPA` (`cand` source around the `griddep_wait`). Before the PDL wait, lane 0 of each warp issues `cp.async.bulk.prefetch.L2` for the next `a.pfd` super-steps of its first task's weights. The pointers are `ring.wp` / `ring.sp`. K1's output is not in that list. `my_nt == 0` returns before this code, so the 63 idle CTAs do not prefetch.

The knob tail on buckets 1 and 4 is `(x1, x2, pf1, pf2) = (0, 0, 0, 1)`. `_knobs` zero-pads the rest, so W2PF, x-prefetch, and fuse stay off. `c2` stays 3 and 2. Bucket-1 K2 `dss % 64 = 1`, so CPA is off and the branch compiles. `pdl` is 1 and 163, both odd, so `a.pdl` is set and the prefetch is not skipped.

**Bytes.** One super-step, RB=1: 2048 B of codes + 256 B of scales per row block, per warp. Eight warps → ~18 KB issued per live CTA, aimed at that CTA's first task. W2 for ~2.6 experts is ~24.5 MB and fits in the 50 MB L2, so the hope is that K2's first loads hit L2 while K1 is still in its tail. Depth 1 is one issue, not the 3/4/15-step prefetches r14 measured at +0.5 to +6.7 µs.

**Score.** Same bs1 arithmetic as rank 1, with a smaller numerator. A 1 µs win is ~+0.5% MoE. A repeat of the r14 loss is −0.5% to a few percent and should be withdrawn.

**Test.** Same harness as rank 1, on this file. Print `_knobs(m.DEFAULTS[1])` and confirm index 3 (pf2) is 1 and index 3 of the choice (`c2`) is still 3. `okc check` on `muse_moe_w4a16` only after rank 1, so the two knobs are not confounded.

---

## 5. Attention, sliding verify batch 1, 33 → 17 splits

**File.** `problems/attention_decode/cand_cloud_v1split.py`, copied from `cand_r12_frozen_c.py`. The last write of `(True, 1, 8, 16, 2, 1)` is `('wv', (17, 3))`. Variant 3 is DEFER|FUSE, so the pre-kernel is already skipped. No later `_TABLE.update` overwrites that key (`check_cloud_wins.py` walks the AST). Full verify batch 1 stays at `('wv9', (132, ...))`.

`nsplit` is a runtime argument. `wv_launch` accepts `1 .. 32 * MG_MAXP` with `MG_MAXP = 6`, i.e. 1..192. 17 is inside that range. The merge is the same LSE kernel over fewer partials, so the result stays inside tolerance and is not bitwise identical.

**Why it might be faster.** The window is 2048 keys × 2 kv heads × 2 (K and V) × 64 B = 512 KB, about 0.11 µs at 4.8 TB/s. v1 sliding is 10.27 µs, of which `wv_merge` is 2.6 µs (profile `3d9daafa`). The extra splits are launch and merge. Halving 33 toward 17 cuts the merge toward ~1.3 µs if it scales, ~60 µs on the weighted v1 load (weight 46) out of ~745 µs, about `+1.3%` attention if it lands and nothing else moves. The lab that was ready and not launched (split 33/24/17/9) expected split 17 to tie. That is why this is last.

**Test.** Graph-replay `kernel_fn` against `problems/attention_decode/reference.py` on the scored sliding verify B1 shape and on one short-context sliding case (batch 3, ctx 2047). `okc check` on `muse_attention_decode`. Only the verify-1 sliding case should move.

---

## Rejected

- **Even / blocked-order persistent schedule (feed idea B).** Grid-stride is already balanced to within one task. At bs1 K2, G=396 and T=333, blocked order (LH bit 5) assigns the same 0-or-1 counts as stride; `check_cloud_wins.py` asserts the two count vectors are equal. The ×1.19 tail is the task quantum (a row-block group), which a different order does not shrink. r15 measured blocked order as a loss at the old grids. Splitting inside a row block would need atomics. Not implemented.
- **TMA producer ring (feed idea C).** BK, PT, and TMA were slower than the register ring on r14. A TMA ring is worth writing only after a stream probe beats the 3.6 TB/s the flat expert read already hits. Not implemented.
- **Wider PL2, W2PF, own-weight `pfd` 1–8.** Measured losses. W2PF also compiles into every K1 and grows the cold instruction cache. The depth-1 file above is the narrow retest, kept separate.
- **Dequant micro-opts.** The 9-op L13 dequant is at its floor. The 4-op fake dequant saved 4–6% on the older 11-op version and would save less now.
- **bf16: drop `rk_zero`, one-shot `o`, compressed qkv at m=16/32.** Measured losses. An in-kernel zero that keeps the split is ~+0.5% and the lab4 first-writer was slower.
- **bf16: route nearby m onto the m=256 tile.** Today's nearby m uses `F.linear`. Sending it through the m=256 entry makes the held-out shapes depend on a kernel that was sized for m=256.
- **bf16: MODE-1 stream-K at exactly 132 CTAs.** That is the occupancy optimum, and it requires MODE 1 (FP32 atomics into a self-zeroed workspace). The guild replay bug is that pattern. MODE 0 cannot cross a tile. 128 CTAs of MODE 0 is the legal neighbour of 132.
- **Fusing the merge into WV9, or cutting full-v1's 132 splits.** The notes say the fuse needs `NLD=1` and starves the ring. Full v1 is parallelism-bound; fewer splits make it worse.
- **Prefill fused W4A16, boundary fusion, deleting `_dequant_p`.** Real bytes, not a small edit that stays correct by construction. KPS2 shipped; MINB2 lost.
- **Decode launch reshuffle.** The chain is already under the sum of its stages (80.98 µs against ~84 µs of parts). The remaining lever is the MoE, which is rank 1.

---

## Correctness and legality

Checked against the rules in `TASK.md` / `AGENTS.md`. Nothing in these diffs caches an output, branches on a value read back from the device, or changes a weight's precision.

- **Graph capture.** `c2`, `pf2`, `nsplit`, and the `SK_TABLE` key are functions of the shape (bucket or scored m). No `.item()`, no host sync, no data-dependent host branch was added. `T` stays on device; the host does not cap the grid by the live task count, because that count depends on the route.
- **Weights.** `prepare()` is the board file's prepare. These diffs do not repack anything new. Router hi/lo and the FP8 query path are untouched.
- **Atomics.** The new sk row is MODE 0: one workspace slot per split, fixed-order sum, direct store when `split=1`. The board file still has MODE-1 `tmap` / `rk` paths and router FP32 atomics into a zeroed buffer. Those match the replay bug called out in `dev/research/GROKBOT_answer_2026-10-27.md` (SGLang PR #36557, guild t/42). They are pre-existing, and this pass does not add another one. The shipped qkv m=32 sk row is already MODE 0.
- **MoE combine fuse.** `FEATURES['FUSE']=0` in every candidate. The arrival-counter fuse stays compiled out.
- **PL2 addresses.** The prefetch runs only after `phase_start` has set the first task, and only when `my_nt > 0`. It prefetches weight pointers.
- **Single file.** Each candidate is a complete submission. They do not import the board file.
- **Held-out shapes.** Bucket dispatch is log-distance, so every bs lands on a tuned neighbour. The K2 grid change covers bs=1 and the bs=2 tie, not a single hard-coded batch. The sk row is keyed by scored m=256 and the r11 gate keeps every other qkv m on `F.linear` or its own small-m kernel. The attention change is one scored key; other sliding shapes keep their splits.
- **Numerics.** K2 grid and PL2 are the same math. The sk row is the same dot, summed in a fixed split order (one split, so it is a direct store). The attention merge is the same LSE over 17 partials instead of 33: inside tolerance, not bitwise.

`python3 dev/research/check_cloud_wins.py` is the CPU stand-in. GPU correctness still has to go through `dev/gpurun` on the owner's machine, then one `okc check` per file, in the order rank 1 → rank 2 → (rank 3 if rank 1 won) → rank 4 → rank 5.
