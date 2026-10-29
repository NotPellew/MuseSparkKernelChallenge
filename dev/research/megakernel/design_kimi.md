# Decode-layer megakernel / partition design — Kimi desk study

## Verdict

Build **(a), qkv+attention with early q/k/v readiness**, first; then try **(b), dynamically scheduled barrier-free MoE**. Do **not** start with the whole-layer megakernel. The best first partition is the existing chain with only K1|K2 removed. If both probes pass, the first larger partition worth building is **P3 = [qkv+attention+o+boundary1] | [pooler+router+route+MoE] | [unpooler+boundary2]**.

A single launch is resource-feasible on paper, including a 24-warp physical CTA that can emulate two logical CTAs, but it is not the best risk/reward. Most streaming edges are already cheap under PDL. The valuable mechanisms are fine-grained activation readiness and removal of work, not another way to prefetch weights into L2.

All quantities below are **MEASURED** (with file:line or job), **DERIVED** (arithmetic shown), or **ESTIMATE** (unmeasured judgement). Unlabelled statements describe code structure or proposed actions. Score values are **DERIVED from ESTIMATE savings**, not performance claims.

Files abbreviated below:

- `ROOF` = `problems/decode_layer/rebase/ROOFLINE_np2b.md`
- `IDLE` = `dev/research/megakernel/idle_budget_sonnet.md`
- `CAND` = `problems/decode_layer/np2rr_v2b/cand_v2bw4.py` (verified md5 `7e60888d543edc5393147394516746db`)
- `KMAP` = `dev/research/kernel_map_2026-10-29.md`

## 1. What the measurements actually buy

The board score is **2.1229×, MEASURED** (`dev/kb/decode_layer.md:11`). The often-quoted decode-1 sliding span is **83.3 µs with 37.0 µs lost, MEASURED** (`ROOF:229-241`), but that is np2b, not the current board file, and “lost” is not all launch gap. The useful current decomposition is Sonnet's measured stack8b trace:

| shape | span µs | floor excluding glue | tier 1: handoff / launch / glue | tier 2: attention + MoE structure | rest including qkv cold start |
|---|---:|---:|---:|---:|---:|
| d1 sliding | 75.2 | 49.9 | 10.2 | 11.4 | 3.8 |
| d1 full | 80.8 | 54.9 | 9.9 | 11.8 | 4.3 |
| d16 sliding | 138.8 | 100.0 | 9.3 | 19.3 | 10.2 |
| d16 full | 229.3 | 181.7 | 9.3 | 28.7 | 9.7 |
| d32 sliding | 176.1 | 124.6 | 14.8 | 28.1 | 8.5 |
| d32 full | 321.2 | 259.3 | 14.1 | 39.5 | 8.3 |
| v1 sliding | 101.0 | 69.4 | 10.1 | 15.8 | 5.7 |
| v1 full | 101.6 | 67.9 | 10.0 | 17.6 | 6.0 |
| v16 sliding | 247.5 | 172.3 | 20.4 | 39.4 | 15.5 |
| v16 full | 335.2 | 246.4 | 20.7 | 53.1 | 14.9 |
| v32 sliding | 318.0 | 207.8 | 28.6 | 51.8 | 29.8 |
| v32 full | 481.6 | 345.8 | 28.3 | 77.9 | 29.6 |

**DERIVED** from the traces; copied from `IDLE:495-508`, whose rows sum to the span within 1.1 µs. The corresponding per-kernel start/duration/floor/gap tables are `IDLE:64-262`. np2b's per-stage lost-time table is `ROOF:39-53`; MoE is the largest stage at **12.87% score if all its lost time vanished, MEASURED** (`ROOF:75-85`), not a prediction that it can vanish.

Key bounds:

- A perfect removal of tier 1 at zero fused-work cost is **+9.34% score, DERIVED** (`IDLE:527-533`). Charging **0.9 µs per fused edge**, using the measured hot MoE barrier, reduces this to **+4.61%, DERIVED** (`IDLE:529-531`). These are sensitivity bounds, not estimates of a working implementation.
- The three glue-node removals measured **+9.42% on np2b, MEASURED** (`ROOF:103-111`). F1/F2 then showed that moving the same chains into GEMM epilogues loses **2.23–4.77%, MEASURED** (`ROOF:635-655`). Output norms and top-k must genuinely disappear from the critical path; moving them does not help.
- MoE has a measured **3–4.5 µs A→B DRAM-idle bubble**, **0.8–1.0 µs barrier**, and **11–16 µs phase-A finish spread at T=128/256**, all **MEASURED** (`ROOF:128-156`). Readiness can address the first two; it does not automatically fix the third.
- At T≤32, L2-resident o weights saved only **0.24 µs**, and 16 MB of pooler head saved only **0.48 µs**, while the prefetch variants lost overall, **MEASURED** (`ROOF:686-718`). Side-branch, PDL-window, and piggyback L2 prefetch all lost (`ROOF:453-518`, `ROOF:673-725`). Therefore this study gives no score credit to “fill every idle HBM window.”
- K8 already starts **0.9–1.7 µs before K7 ends** at small T, **MEASURED** (`dev/kb/decode_layer.md:392`). At T=32 the measured overlap is larger, **4.69–4.83 µs** (`IDLE:329-331`). A persistent MoE→unpooler transition cannot claim that time again.
- A one-CTA finisher costs **3.7–14 µs**, and a glue-sized grid wait has a roughly **6 µs floor at T=1**, **MEASURED** (`dev/kb/decode_layer.md:383`, `:395`). No proposed design uses a whole-grid last-arriver or a single-CTA output tail.
- Attention's single-phase experiment costs about **1 µs per extra pipelined tile per CTA**, and the cluster epilogue costs another **1.35 µs**, **MEASURED** (`dev/kb/attention_decode.md:205-210`). The attention schedule below preserves logical CTA counts and the existing finalizer rather than adding a cluster round.

The design target is therefore **per-head, per-token, and per-K-slab readiness**, with all output work distributed. The target is not a grid-wide flag replacing a grid-wide kernel boundary.

## 2. Resource budget: one launch is possible, but only with logical roles

### 2.1 Existing stages

The following smem values are **DERIVED** from `CAND:10446-10477`, `:11045-11057`, and the selected configs at `:12134-12202`, using `smem = 1024 + NSTAGE*SST + 16*NSTAGE + 32 + corrections + 64*8 + 128`. “Threads” is the existing CTA size, also derived from those formulas. These are totals including the formula's control allocation, not just the weight ring.

| stage | existing logical CTAs / threads per CTA | smem KiB, DERIVED | register fact / budget |
|---|---|---:|---|
| qkv T=1–8 | 96 / 288 | 164.0 | qkv/sk2 sweep: 58–106 regs, no spills, **MEASURED** (`dev/kb/decode_layer.md:331`) |
| qkv T=16 | 96 / 288 | 178.0 | same |
| qkv T=32 | 96 / 288 | 214.2 | same; the 32-token routing-warp cliff is separately measured (`dev/kb/decode_layer.md:394`) |
| o T=1–16 | 256 / 288 | 74.0 each | two logical CTAs/SM in the measured 0.97-wave launch (`ROOF:235`, `:263`) |
| o T=32 | 256 / 288 | 102.2 each | two logical CTAs/SM |
| fused pooler+router T=1–8 | 128 / 544 | 202.0 | includes four routing warps |
| fused pooler+router T=16 | 128 / 544 | 210.0 | includes four routing warps |
| pooler T=32, separate | 128 / 288 | 158.2 | no routing-warp variant assumed here |
| unpooler slice T=1–8 | 128 / 416 | 116.0 | one logical CTA/SM |
| unpooler T=16 | 256 / 288 | 110.0 each | two logical CTAs/SM (`ROOF:269`) |
| unpooler T=32 | 128 / 288 | 114.2 | one logical CTA/SM |
| small-M MoE | 132 / 288 | 174.0 ring + control | max of its A/B ring formulas, **DERIVED** from `CAND:8882-8889`, `:9036-9042` |
| WGS MoE | 132 / 576 | **225.75 total** | 96 regs in the hot loop, **MEASURED source/compile fact** (`CAND:8172-8176`; `dev/kb/moe_w4a16.md:334-335`) |

The WGS total is **DERIVED** exactly: `Smem = 22,240 B` from the fields at `CAND:5720-5763` with JMAX=88; aligned base = 22,272 B; weight ring = `3 × 36,864 B`; x ring = `3 × 32,768 B`; total = **231,168 B = 225.75 KiB**, below the **227 KiB (232,448 B) dynamic-smem cap** used by the existing launcher. Only **1.25 KiB** is spare, so new counters belong in global scratch or existing Smem fields, not a new large Smem array.

Attention is shape-specialized (`CAND:809-836`, `:1492-1543`):

- Per-request q_len=1: 128 threads and a 248-register launch cap, **DERIVED** from `65536/(2×128)`, capped at 248.
- Per-request q_len=8: 256 threads and 128 registers, **DERIVED** from `65536/(2×256)`.
- Flat q_len=1: 256 threads, base 128, producer 56, consumer 144, **DERIVED** from `CAND:824-828`.
- Flat q_len=8: 384 threads, base 80, producer 32, consumer 104, **DERIVED** from the same formula.
- Its measured smem footprint is about **58–94 KiB**, **MEASURED** (`ROOF:713-716`).

### 2.2 Two physical shells, rather than pretending all stages have one layout

**For (a), T≤32:** use 132 cooperative physical CTAs with **16 warps / 512 threads**, one per SM. The initial allocation is **128 regs/thread, DERIVED** as `floor(65536/(16×32)/8)×8`. Role-specific `setmaxnreg` then permits:

- qkv: nine active warps, seven idle;
- per-request q_len=1 attention: four active high-register warps, 12 reduced-register idle warps;
- two logical flat-q1 attention CTAs: eight consumers at 144 and eight producers at 56, averaging **100 regs**, **DERIVED** `(8×144+8×56)/16`;
- per-request q_len=8: eight active warps and eight reduced warps.

This is a budget proof, not a working register allocation. Every role must be compiled and its SASS checked for `SETMAXREG`, spills, and hot-loop changes. `setmaxnreg` requires launch bounds; otherwise ptxas can silently drop it, **MEASURED** (`dev/kb/infra.md:141-145`).

**For the full kernel:** use 132 cooperative physical CTAs with **24 warps / 768 threads**. Initial allocation is **80 regs/thread, DERIVED** as `floor(65536/(24×32)/8)×8`. Two logical flat-q8 attention CTAs need exactly **80 average regs**, **DERIVED** `(16×104 + 8×32)/24`; one WGS role needs **74.7 average regs**, **DERIVED** `(16×96 + 8×32)/24`. This leaves enough budget for producer/idle warps at 32 regs.

The maximum smem stage is **DERIVED**:

```
max(qkv32 214.2,
    fused pooler 210.0,
    two o32 2×102.2,
    two un16 2×110.0,
    WGS total 225.75)
= 225.75 KiB < 227 KiB.
```

Use Hazy-style paged smem: 13 pages of 16 KiB = 208 KiB, plus at most 19 KiB of stage-specific control. Pages are released and reused; no stage gets a second permanent ring. This is why a monolithic launch is physically possible. It is also why its code-generation and synchronization risk is high: two logical CTAs must use disjoint named barriers, never an accidental whole-physical-CTA `__syncthreads()` across roles.

## 3. Common design: weights, readiness, epochs, and graph replay

### 3.1 Weight movement across stages

Use only **TMA into the destination stage's own Smem pages**. A page released by stage N can immediately accept stage N+1's first weight tile while stage N's remaining pages drain. The weight is read once from HBM and consumed once from Smem. There is no L2-prefetch copy, no concurrent side-branch kernel, and no extra CTA whose only job is prefetch.

This differs from the failed experiments mechanically, but the expected benefit is still capped by their result: L2-resident weights barely helped sk2. Therefore the design uses page handoff to **avoid a ramp**, not as a reason to claim the whole attention or MoE latency disappears. WGS has no free ring page to reserve for the next stage; its cross-stage prefetch begins only when a live ring slot is actually released.

For boundaries that remain, keep the existing **two-stage sk2 pre-stage before `griddepcontrol.wait`**. It is already in the code (`CAND:10499-10543`). Increasing it to 4/16 stages measured **−0.84% / −1.66%, MEASURED** (`ROOF:487-509`). Do not repeat that experiment.

### 3.2 Readiness and the two 8192-wide RMS norms

No whole-grid barrier is needed if work is partitioned by token and norm scalars are deferred:

1. **o→boundary1→pooler/router.** Each o tile contributes its four per-token sums. At T≤32 the pooler uses the O1 two-accumulator identity: one accumulator for `(α(1+w)⊙s)Pᵀ`, one for `(β(1+w)⊙a)Pᵀ`; the two scalars `1/ρ(s1)` and `1/ρ(a)` are applied in its epilogue. Weight streaming and both GEMM accumulations happen before the scalar wait. This is the only measured glue-removal mechanism that has worked at T≤8, **MEASURED** (`dev/kb/decode_layer.md:340-341`). At T=128/256, do **not** double the token dimension with two virtual rows: pooler is already at the compute/memory ridge. Instead, free logical CTAs perform the per-token b1 apply while other CTAs pre-stage pooler, then release h per token. s1 is materialized by routing warps for boundary2.
2. **pooler→expert input norm.** Σp² is accumulated per token across pooler output tiles. W13 consumes the unnormalized p and applies `1/ρ(p)` before SiLU, using linearity. Top-k runs only after all 256 logits for that token are ready; it does not wait for all tokens.
3. **MoE expert output norm.** Each B output tile publishes y. A per-route counter reaches 16 only when the whole 4096-wide row exists. A token's final work starts only when all its local routes are complete. It computes each route's Σŷ² and then the weighted m row, distributed over `(token, column-segment)` tickets. There is no grid-wide last arriver.
4. **unpooler→boundary2.** Each unpooler tile contributes the four sums for `ρ(f)` and `ρ(s2)`. The final per-token apply uses all 16 warps of a logical CTA, as today's boundary2 does, but other CTAs continue their own tickets. This preserves the unavoidable output norm. It does not assume the failed last-CTA fold becomes cheap.

### 3.3 Epoch-based flags that need no host reset

Allocate control blocks in `prepare()`, one per shape bucket, initialized to zero once. Every CTA has a persistent 64-bit `cta_epoch[blockIdx]`. On entry it increments its own epoch; because a graph node cannot overlap its next replay on the same stream and the grid is fixed for that bucket, every CTA observes the same epoch for a call.

- Single-producer readiness: `st.release.gpu.global.u64 flag = epoch`; consumer polls `ld.acquire.gpu.global.u64` for that epoch.
- N-arrival readiness: monotonic 64-bit `red.release.gpu.global.add.u64`; consumer target is `epoch*N`. Nothing is reset between calls.
- Dynamic work tickets: monotonic 64-bit ticket counter; work index is `ticket − (epoch−1)*total_tickets`.
- Full/empty Smem rings retain their mbarrier phase parity within the call. Their init happens before any producer issue, with `fence.mbarrier_init.release.cluster`.

The 64-bit release/add and acquire/load forms compile for sm_90a in `handoff_probe.cu`. The epoch words are synchronization state only, not cached inputs or outputs. Fresh inputs are fully recomputed on every replay.

Memory ordering follows the existing hardened code:

- Generic global stores → named CTA barrier → release flag; acquire flag → generic global loads.
- Generic global stores that a TMA later reads require `fence.proxy.async.global` before the release, and the TMA issuer follows the existing acquire/fence pattern (`CAND:7978-7987`, `:8041-8049`).
- Generic Smem reads before an async-proxy refill retain the full `fence.proxy.async.shared::cta`; the empty read-only fence was shown unsafe (`dev/kb/infra.md:228-241`).
- Use release/acquire, not a stronger sequentially consistent fence, unless the code already requires the stronger form.

### 3.4 Capture and judge re-checks

`prepare()` performs all builds, the cooperative-launch occupancy sweep, and forced-on/forced-off correctness checks. Capture uses fixed state pointers and no host synchronization, allocation-dependent branching, or input-value branching. A cooperative-launch refusal selects the existing multi-kernel path in `prepare()`, never during capture.

Every replay recomputes activations, cache entries, routing, and outputs. Only epoch/counter state persists. Back-to-back replay tests must change inputs and check every output on every repetition, including the judge's mid-timing re-check case (`dev/kb/infra.md:267-270`). Both enable and fallback states need gate, soak, memcheck, and synccheck. Nearby T values use the same bucketed role schedule or the existing path; no slow one-off persistent fallback is allowed.

## 4. Design (a): qkv + attention, with q/k/v ready before the gate finishes

### 4.1 Why ordinary row reordering is insufficient

An output q row needs all 8192 K contributions. Simply putting q/k/v rows on 54 CTAs and gate rows on 42 others does **not** make q/k/v finish in 56% of qkv time: every CTA still runs all 16 K stages. This is the central scheduling constraint.

Use the 36 otherwise-idle SMs to add q/k/v split-K workers:

- **90 CTAs:** stream-K over 54 row blocks covering the 1024 q + 256 k/v rows, with FP32 fixups. The 54th 24-row block also carries the 16 gate rows from the mixed q/k/v/gate block, so no real row is duplicated or dropped. Relative to the original 54 owners, there are `90/54 = 1.667×` workers.
- **42 CTAs:** ordinary full-K owners for the remaining 42 gate row blocks (1008 rows). They stream gate weights from time zero and need no cross-CTA reduction.
- When a q/k/v row block is complete, its owner performs q/k head norm and RoPE, writes new FP8 k/v, and releases the corresponding head/request counter. Attention needs gate only at its output epilogue, so QK, softmax, and PV start before gate completion.

The early-readiness target is **ESTIMATE 7.5–8.0 µs** at decode 1: `2.5 µs measured fixed qkv cost + (10.0−2.5)/1.667 ≈ 7.0 µs`, plus **0.5–1.0 µs ESTIMATE** for fixup/release. The fixed 2.5 µs is **MEASURED** (`ROOF:811-818`). Best case is **ESTIMATE 6.5 µs** if the split-K fixup stays off the critical path. A simple q/k/v-first row permutation gets no credit.

### 4.2 CTA and attention schedule

T=1–32 uses the 16-warp shell in §2.2.

- **T=1 sliding:** after q/k/v readiness, 32 of the 90 stream-K CTAs become today's 32 attention CTAs. The rest finish fixups or prepare o-projection pages. Gate continues on the other 42 CTAs.
- **T=8 sliding:** same, with 33 attention CTAs.
- **T=16/32 sliding:** preserve the current per-request split and tile counts. Finished q/k/v CTAs join attention; gate CTAs join when they finish. No extra cluster epilogue.
- **T=16/32 full:** use two logical flat-q1 attention CTAs per physical CTA once enough producers have drained, preserving the 264-logical-CTA schedule. Attention dominates these shapes; fusion removes only its qkv-side prologue, not the 88–170 µs main attention stream.
- **T=128/256:** initially leave today's kernels unchanged and assign zero savings. qkv uses different GEMMs, and T=256 is near the memory/compute ridge. The full 24-warp shell can represent two flat-q8 CTAs, but that is a separate implementation.

For weight overlap, q/k/v and gate streams both start at entry. After gate CTAs finish, their released pages may accept o weights. The attention output remains behind per-request flags; no o activation is read early. There is no speculative L2 traffic.

### 4.3 Synchronization and resources

Use one monotonic counter per `(request, q-head-group)` for q readiness, one per request for new k/v, and one per output slice for gate. Attention's existing split-KV merge/finalize stays. No grid barrier and no new cluster finalize.

The launch's maximum Smem is `max(qkv32 214.2, attention ≈94) = 214.2 KiB`, **DERIVED / MEASURED** as cited above. Split-K FP32 partials and flags live in global scratch. The 16-warp shell preserves qkv's nine-warp path and attention's logical CTA counts. Biggest implementation risk is that split-K q/k/v plus early attention traffic slows the gate stream or re-rolls ptxas enough to erase the 2–3 µs overlap.

## 5. Design (b): barrier-free MoE with single-owner W2 accumulation

### 5.1 Work decomposition and schedule

Keep the existing 132-CTA persistent MoE and its small/WGS builds. Do not create a second global y-partial array.

- Phase A unit `(job, ub)` produces 128 intermediate columns. Two adjacent A units make one 256-column B K-slab. This is already the WGS layout (`CAND:7705-7713`, `:7980-7987`).
- Publish `doneAs[job][slab]` after both A units' four warpgroups finish, as today. Small builds must publish per unit instead of crediting doneA at the CTA's whole phase-A end.
- Order A tickets by early B slab first, while retaining the existing cost model within a slab. Do not use the failed equal-chunk split-expert reorder.
- A CTA that runs out of A work claims a B unit. One CTA owns that whole B unit and accumulates all 16 K stages in its existing FP32 registers. It waits per slab, not per grid. There is no 16× y-partial writeback and no global FP32 reduction across B K slices.
- The B weight producer TMA-fills its ring ahead of the x/intermediate readiness wait. Thus W2 bytes stream while late A slabs finish. The x producer issues only after `doneAs` reaches eight.
- A-priority scheduling prevents deadlock: unclaimed A work always outranks waiting B work. Early finishers process ready B; slow A CTAs cannot starve all B owners forever. There is no fixed G0/G1 phase split.

This differs from M-CHUNK, whose A credit still arrived at each CTA's whole phase-A end and which lost **1.35% aggregate / 6.4% at bs1, MEASURED** (`dev/kb/moe_w4a16.md:293-310`). It also differs from TG's static two-group order, which won at bs1 but lost at bs8/16 (`dev/kb/moe_w4a16.md:312-324`). Those results are why the proposed queue is dynamic and B has one accumulator owner.

### 5.2 Final combine without a grid barrier

Keep the existing B epilogue (including WGSFINSS=1) so the 96-register WGS loop does not acquire the FINSS0 spills measured at `dev/kb/moe_w4a16.md:357`. A route-ready counter tracks its 16 B units. Token-ready tracks all local routes of that token.

Any free CTA claims a `(token, column-segment)` final ticket, computes the route norms and weighted sum, and publishes m for the unpooler if fused. Final work for early tokens overlaps late experts. No single CTA performs all tokens, avoiding M-FZ/M-ZGC and D-B2FOLD. WGS's existing per-stage readiness means the main new value at T≥32 is better B ownership and removal of the final grid barrier, not a claim to recover the entire 11–16 µs A spread.

T=1 has fewer A units than CTAs, so idle CTAs can start B as soon as the first slab lands. T=8/16 exercises the risky case where static two-group scheduling already lost; dynamic A-priority is essential. T=32/128/256 keeps WGS's stream-K fixup and designated finishers; do not add per-element atomics to its hot epilogue.

### 5.3 Resources, weights, and biggest risk

Smem and register budgets are unchanged. New ready/ticket arrays are global. The B ring fills with real W2 stages consumed later, not L2 prefetch. No extra NVFP4 copies or precision changes are needed.

The biggest risk is scheduling/codegen: A reorder can reduce DRAM locality or move ptxas's WGS schedule, while polling and ready queues cost more than the 3–4.5 µs bubble. WGS codegen changes alone have measured about **0.8% loss**, and larger layout edits lost across non-split routings (`dev/kb/infra.md:265`; `dev/kb/moe_w4a16.md:360`). The A-finish spread is largely systematic, so readiness alone cannot recover it.

## 6. Full megakernel and the two useful smaller partitions

### 6.1 Full persistent kernel: [qkv+attention+o+b1+pooler+router+route+MoE+unpooler+b2]

Use the 24-warp, 132-CTA shell and paged Smem. Every CTA is cooperative and resident for the entire call.

| phase | CTA / warp schedule | resource use |
|---|---|---|
| qkv + attention | Start with (a)'s 90 q/k/v + 42 gate roles at T≤32; morph finished q/k/v roles into attention. At T=128/256 use custom large-T GEMM roles, then two logical flat attention CTAs. | 16 active warps at small T, up to 24 for two flat-q8 roles; max qkv 214.2 KiB |
| o + boundary1 | Two logical 9-warp o CTAs per physical CTA where today's launch has two/SM. Accumulate b1's four sums per token; defer its scalars into pooler. | 18 active warps; 148–204.4 KiB for two o roles |
| pooler + router + route | 128 logical CTAs. Router tiles run first; four routing warps per logical CTA produce top-k using the existing exact tie rule. Pooler tiles release p slabs and Σp². | 17 active warps for the fused small-T role; 202–210 KiB |
| MoE | All 132 CTAs run (b)'s A/B/final queues. Early experts start when their route and required p slabs exist; no grid phase barrier. | Small-M: 9 active warps; WGS: 18; 225.75 KiB maximum |
| unpooler + boundary2 | Per-token m readiness releases K slabs. Use two logical unpooler CTAs where required. Distributed final apply for b2 after per-token sums. | Up to 18 active warps; at most 220 KiB for two un16 roles |

T=1–32 emphasizes latency/readiness. T=128/256 requires replacements for cuBLAS/nvjet qkv, pooler, and unpooler because libraries cannot be called inside this kernel. Those replacements must remain near the measured ridge; otherwise the fusion win is consumed by GEMM inefficiency. This is one of the two largest full-kernel risks.

The other is the final boundary. There is no following weight stream long enough to hide b2, and F2/B2FOLD already failed. The full estimate therefore gives little realistic credit to b2 beyond distributed scheduling; its best case assumes the four-sum/per-token version works much better than previous folds.

### 6.2 P3, three kernels — recommended larger partition

`[qkv+attention+o+b1] | [pooler+router+route+MoE] | [unpooler+b2]`

- Kernel 1 implements (a), then two-logical-CTA o and b1 sums/deferred scalars.
- Kernel 2 starts pooler weights under PDL while kernel 1 drains, performs router/top-k and (b)'s MoE. Expert W13 begins per ready p slab, not after a route kernel.
- Kernel 3 starts unpooler weights under PDL, then performs distributed b2.

Each launch gets its own shell, so this is much less codegen-sensitive than the monolith. The remaining b1→pooler boundary has **0 µs tier-1 price, DERIVED** from the traces (`IDLE:291`, `:390-401`): pooler weight streaming already covers b1. The remaining MoE→unpooler boundary costs **0.6–1.5 µs, DERIVED** (`IDLE:298`, `:461-472`). Both retain two-stage smem pre-staging.

### 6.3 P2, two kernels — higher ceiling, higher integration risk

`[qkv+attention] | [o+b1+pooler+router+route+MoE+unpooler+b2]`

The first kernel is exactly (a). The second is the full post-attention dataflow chain using the 24-warp shell. Only attention→o remains. Its tier-1 price is **0.2–1.5 µs depending on shape, DERIVED** (`IDLE:289`, `:362-375`), and o keeps its two-stage weight pre-stage. This is the “post-attention → MoE → unpooler” option in the brief. It has almost the full kernel's integration risk but slightly less qkv/attention coupling.

## 7. Score model and the savings behind every estimate

Use the exact six-load model from `IDLE:37`, not a single-shape average:

```
L_j = 46*t_sliding,j + 16*t_full,j
score = 2.1229 * exp((1/6) * Σ_j ln(L_j / (L_j - ΔL_j))).
```

The judge base times are **MEASURED** (`IDLE:37`): `74.4, 81.6, 135.7, 212.4, 158.5, 306.2, 111.0, 120.2, 248.0, 332.8, 319.2, 485.2 µs`. Hence **DERIVED** `L = 4728.0, 9640.6, 12190.2, 7029.2, 16732.8, 22446.4 µs`.

All cells below are **ESTIMATE savings in µs**, written `realistic / best`. Shape order is d1s, d1f, d16s, d16f, d32s, d32f, v1s, v1f, v16s, v16f, v32s, v32f. They are incremental to the board design; route removal at T≤16 is not charged again.

| design | d1s | d1f | d16s | d16f | d32s | d32f | v1s | v1f | v16s | v16f | v32s | v32f |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| (a) | 2/3 | 2/3 | 2/3 | 2/3 | 2/3 | 2/3 | 2/3 | 2/3 | 0/0 | 0/0 | 0/0 | 0/0 |
| (b) | 2/4.5 | 2/4.5 | .5/3 | .5/3 | .5/2 | .5/2 | 1/3 | 1/3 | .5/2 | .5/2 | 1/3 | 1/3 |
| (a)+(b) | 4/7.5 | 4/7.5 | 2.5/6 | 2.5/6 | 2.5/5 | 2.5/5 | 3/6 | 3/6 | .5/2 | .5/2 | 1/3 | 1/3 |
| P3 | 4/12 | 4/12 | 3/10 | 3/10 | 3/10 | 3/10 | 3/10 | 3/10 | 2/13 | 2/13 | 3/17 | 3/17 |
| P2 | 4.5/13 | 4.5/13 | 3.5/11 | 3.5/11 | 3.5/11 | 3.5/11 | 3.5/11 | 3.5/11 | 3/14 | 3/14 | 4/18 | 4/18 |
| full | 5/14 | 5/14 | 4/12 | 4/12 | 4/12 | 4/12 | 4/12 | 4/12 | 4/16 | 4/16 | 5/20 | 5/20 |

Rationale for the ranges:

- (a)'s realistic 2 µs is below the **ESTIMATE 2.5–3 µs** overlap from an 7.5–8 µs q/k/v ready time, leaving room for sync/codegen tax. Best 3 µs assumes the 6.5 µs ready case. Large T gets zero.
- (b)'s realistic savings recover only part of the **MEASURED 3–4.5 µs bubble and 0.8–1 µs barrier**. Best adds early distributed final work but does not claim the systematic A spread. The large-T best of 3 µs is consistent with the global-ready-queue model of about 1.5–2.7 µs at bs256 (`dev/kb/moe_w4a16.md:355`).
- P3/P2/full realistic cases remove only a fraction of tier 1 and do not eliminate attention or GEMM inefficiency. Best cases still fall short of Sonnet's outer **+31.18% tier-1+tier-2 bound, DERIVED** (`IDLE:532`), because that bound requires complete attention/MoE closure, which no measurement supports.

## 8. Boundary prices and partition ranking

### 8.1 Price of each boundary that can remain

`V` is Sonnet's **DERIVED** tier-1 handoff price, not an extra amount to add on top of the kernel's work. `gap` is **MEASURED** (`IDLE:303-320`); negative means the consumer is already resident before the producer ends. Graph launch floors are **0.55–0.59 µs with PDL / 0.66 µs plain, MEASURED** (`ROOF:27`). The gap and V already include whatever launch/wait/tail is visible; adding the floor again would double count.

| edge | remaining cost V, µs | PDL / tail and smem pre-stage |
|---|---|---|
| E0 qkv→attn | 1.0 every shape (`IDLE:288`) | small-T gap −0.37…−0.58; large-T +0.34…+0.50. No dense weight ring. Early K/V issue measured negative (`ROOF:727-754`). |
| E1 attn→o | 0.2–1.5 (`IDLE:289`) | o pre-stages two weight stages; small-T overlap 1.8–3.7 µs at d1/v1. More stages measured negative. |
| E2 o→b1 | 2.5–2.8 at T=16/32; 5.9–10.2 at T≥128 (`IDLE:290`) | output-norm wait remains; no weight stream can hide it. At T≤8 O1 removes the node, so edge is absent. |
| E3 b1→pr | **0** (`IDLE:291`) | pr already pre-stages and overlaps b1 by 2.2–2.4 µs at T=16/32. |
| E3a o→pr, T≤8 | 1.5 (`IDLE:292`) | O1 removed b1; pr pre-stages two stages. |
| E3b pooler→router2, T=32 | 1.5 (`IDLE:293`) | router CL=3 does not get the ordinary CL=1 two-stage pre-stage (`CAND:10499-10500`). |
| E4 router2/pr→route | 3.9–4.0 at T=32; 5.4–6.7 at T≥128 (`IDLE:294-295`) | top-k must see all 256 logits; no next weight prefetch can remove that dependency. |
| E5 pr/route→MoE | 0.3 at T≤16; 0 after the priced route node at T≥32 (`IDLE:296-297`) | MoE enters 0.29–0.35 µs after producer completion, **MEASURED** (`dev/kb/decode_layer.md:338`). Expert ids gate useful W13 issue. |
| E6 MoE→un | 0.6–1.5 (`IDLE:298`) | two-stage pre-stage remains; K8 starts 0.9–1.7 µs early at small T and 4.7–4.8 µs early at T=32. |
| E7 un→b2 | 4.0–4.5 at T≤32; 6.1–8.7 at T≥128 (`IDLE:299`) | two dependent 8192-wide norms; no following weight stream. This is the largest single remaining-edge prize, but prior folds failed. |

At T≥128 the boundaries are plain launches with measured **+0.2…+0.9 µs gaps**, and per-boundary PDL measured noise (`ROOF:610-615`). No pre-staging credit is assumed there unless a custom consumer implements it.

### 8.2 Ranking by expected score versus build risk

Scores are **DERIVED from §7's ESTIMATE savings** and shown `realistic / best`. Effort is **ESTIMATE** and includes validation, not just typing CUDA. Rows are ordered by recommended build order, not by best-case score alone.

| build order / partition | boundaries that remain and their price | estimated decode score | build risk / effort and biggest estimate risk | cheapest falsifying experiment |
|---|---|---:|---|---|
| **1. (a) only: [qkv+attn], rest unchanged** | E0 removed. E1 0.2–1.5, E2/E4 glue prices, E3 0, E5 0.3, E6 0.6–1.5, E7 4.0–8.7; all keep existing pre-stage | **2.1469 / 2.1592** | Medium; **3–5 days**. Risk: q/k/v split-K readiness does not get early enough, or attention traffic slows gate | **H1 handoff probe below**, then q/k/v-ready timestamp probe |
| **2. (b) only: existing chain + barrier-free MoE** | All existing kernel edges E0–E7 stay; internal A→B/final grid barrier removed | **2.1392 / 2.1705** | Medium-high; **5–8 days**. Risk: dynamic A/B scheduling hurts locality and WGS codegen | **M1:** one-slab readiness + single-owner B, with A-priority queue |
| **3. (a)+(b), same kernel count as today minus E0** | Same as (a); no extra boundary between the two independent changes | **2.1637 / 2.2091** | High but sequential; **1–2 weeks**. Risk: each individually passes but combined memory traffic loses | Run H1 and M1 first; no mega-build until both pass |
| **4. P3, three kernels** | E3 b1→pr = 0 with two-stage pre-stage; E6 = 0.6–1.5 with two-stage pre-stage and early K8 start | **2.1699 / 2.2996** | Very high; **3–5 weeks**. Risk: pooler→expert slab pipeline and b2 consume the gains | H1, M1, then a compile-only role-shell occupancy/SASS gate before kernel 1 |
| **5. P2, two kernels** | Only E1 attn→o = 0.2–1.5, with o two-stage pre-stage | **2.1785 / 2.3167** | Extreme; **4–6 weeks**. Risk: nearly the whole post-attention chain shares one code/resource image | Same H1/M1 plus 24-warp role-shell compile and per-stage microbench |
| **6. Full megakernel, one kernel** | No kernel boundaries; internal readiness still pays unmeasured flag/tail costs | **2.1873 / 2.3368** | Highest; **6–10 weeks**. Risk: large-T GEMM/attention regressions and b2 negate the fusion | Do not build first. H1/M1 and a full role-shell compile are the kill gates |
| **7. Today's 9-kernel chain, baseline** | E0–E7; E3b adds a tenth node at T=32. Current v2bw4 already fuses route at T≤16 | **2.1229 / 2.1229** | Existing | None |

P3 is the recommended **larger** partition because its two surviving edges are already cheap and pre-staged. P2/full have higher paper ceilings but require the same risky mechanisms before they earn even their realistic scores. The full best case is still not a 15% promise; the measured evidence does not justify one.

## 9. Cheapest falsifying experiment for (a): H1 epoch handoff versus PDL

### 9.1 Probe already compile-checked locally

Source: `dev/research/megakernel/handoff_probe.cu`. It contains two paths doing the same dummy streaming work:

1. A cooperative 132-CTA kernel: 96 producers stream **28.3 MB, DERIVED** `96×18,432×16 B`; 36 consumers poll a 64-bit epoch counter and then consume the produced words.
2. A 96-CTA producer kernel followed by a 36-CTA PDL consumer, with the same loads and output consumption.

The fused path uses per-CTA epochs and a monotonic 64-bit release counter; no host reset occurs between replays. Both paths use 288 threads and 214 KiB dynamic Smem to reproduce the one-CTA/SM resource envelope, not to make the timing dependent on an unrealistically small allocation.

Compile command (local CPU only; one nvcc at a time):

```bash
dev/tools/nvcc13 -O3 -std=c++17 \
  -gencode=arch=compute_90a,code=sm_90a -cubin -Xptxas -v \
  -Idev/research/megakernel/shim \
  dev/research/megakernel/handoff_probe.cu \
  -o dev/research/megakernel/handoff_probe.cubin
```

The shim only removes glibc's conflicting C23 `rsqrt` declaration, matching the repo's CUDA-13.0 workaround (`problems/decode_layer/rebase/lab/nvcc13_check.py:35-47`). Final local compile is **MEASURED** (`dev/research/megakernel/handoff_probe.ptxas.txt:2-15`): fused 90 regs, PDL producer 92, consumer 74; zero stack, zero spill loads/stores for all three. No GPU, box, or okc run was performed.

### 9.2 Exact measurements and kill rule

On a later approved H200 run, capture each path as a CUDA graph. Before each replay, read a >L2 buffer. Run 20 interleaved reps per process and at least three fresh processes; report medians and A/A spread. Use write-only `%globaltimer` stamps and subtract a stamp/no-stamp A/A, following `dev/kb/infra.md:272-278`.

Measure:

- `H = min(acquire_ns[96..131]) - max(release_ns[0..95])`: the first consumer's post-acquire time after the final producer release.
- `S = max(release_ns_fused[0..95]) - max(release_ns_pdl[0..95])`: producer slowdown from co-resident consumers/polling.
- `T = H + max(0,S)`: total handoff tax.
- Whole-graph fused and PDL spans, plus a 2,000-replay changing-input epoch soak with every consumed checksum checked.

**GO iff T ≤ 1.0 µs; otherwise NO-GO for (a) as designed.** One microsecond leaves at least 1 µs of the realistic 2 µs saving after this tax. Also require fused span ≤ PDL span + 0.5 µs and zero replay mismatches; these are sanity gates, not substitutes for T.

H1 tests only the heterogeneous flag mechanism. Passing it does not prove the q/k/v schedule. The immediate second probe is a q/k/v-only stream-K build that stamps the last q/k/v-ready head and gate completion: **GO only if q/k/v ready ≤ 8.0 µs and gate completion slows by ≤ 0.5 µs at decode 1**. If either fails, stop before writing the attention fusion.

## 10. Prior art and what transfers

- [Hazy Research, “Look Ma, No Bubbles!”](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles): reports >1.5× over SGLang on batch-1 Llama-1B, 13×16 KiB Smem pages, counters, and four-chunk MLP handoff. It also reports about 500 ns per activation load/store latency and 60 ns for an already-passed async barrier. This motivates the page arena and fine-grained flags, but also warns that every edge has a real tax.
- [Mirage Persistent Kernel](https://github.com/mirage-project/mirage/tree/mpk): compiles a task graph into one persistent kernel with worker/scheduler roles and shape-specialized schedules. The relevant lesson is to compile only a few role shells and tune per shape; it is not evidence that one hand-written kernel is best for every T here.
- [MonoMoE / FlashInfer](https://arxiv.org/html/2609.04244v1): an H200 weight-major persistent MoE with one CTA/SM, readiness flags, different up/down CTA group sizes, and eight calculation plus four prefetch/epilogue warps. Its readiness-based down-projection and deferred epilogues directly support (b)'s direction. Its FP8 models and different weight/layout/norm semantics prevent a drop-in here; NVFP4 stays NVFP4 and no FP8 matmul is introduced.
- [TensorRT-LLM DENSEGEMM](https://nvidia.github.io/TensorRT-LLM/1.3.0rc15/blogs/tech_blog/blog24_MoE_as_Dense_GEMM.html): shows both the value and the limit of restructuring. Router/top-k is still staged, and reading all experts is much slower at ≤32 tokens. For this task, densifying experts would explode the byte stream; the useful idea is only to overlap routing with an already-selected weight stream.

## 11. Final recommendation

1. **Build (a) after H1 passes.** It has a concrete new overlap mechanism and a small blast radius.
2. **Build (b) next, independently.** Keep one-owner FP32 W2 accumulation and distributed final tickets; reject it immediately if A reorder or codegen loses.
3. **Compose them, then build P3.** Its remaining boundaries are already covered by PDL/smem pre-staging.
4. **P2 and the full megakernel are conditional research, not the first build.** Start them only if P3 demonstrates that per-token norms and slab readiness really survive graph replay and the role shell compiles without hot-loop regressions.

All designs preserve BF16/NVFP4 weight precision, BF16 activations where required, FP32 accumulation, full-context attention, and fresh-input semantics. No FP8 matmul, sparse attention, lossy prepare, cross-call output cache, or work outside the timed call is proposed.
