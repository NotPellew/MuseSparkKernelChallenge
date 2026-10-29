# B7 on decode: is a stronger lossless code worth building before Nov 4?

Desk estimate, 2026-10-29. No box, no okc, no build. Team NotPellew, `muse_decode_layer`, H200 sm_90a.

**Don't build it.** Realistic score is about **−1.1%** (sensitivity if the new chain hides twice as well: **−0.3%**). Best case, still counting the regressions on qkv / o / the T≤8 unpooler, is about **+0.3%**. The old bf16-lane figure of +0.9% to +1.2% was a different scoreboard and a decoder-free haircut. It does not survive decode's measured stall mix.

A tax-only falsifier (no encoder) can kill the idea in one lab slot. It is not a reason to start the encoder. A pass would still leave the best case near +0.3%, under the bar for a multi-day inner-loop change in the six days before Nov 4.

Labels: **MEASURED** file:line, **DERIVED** arithmetic on those numbers, **ESTIMATE** judgement.

## 1. What is legal, and what the bytes actually are

`prepare()` may repack and compress losslessly. BF16 weights stay BF16 or smaller, losslessly. The router may stay a BF16 hi+lo pair. Dequant inside the kernel is allowed (`problems/decode_layer/TASK.md:102`). A prefix code on the existing 12-bit plane is in that class. T>32 is plain BF16 (`dev/research/kernel_map_2026-10-29.md:40`), so verify 16/32 (T=128/256) gain nothing.

Today, at T≤32, qkv, o, pooler and unpooler are an 8×64 tile of 512 B low bytes + 256 B of 4-bit codes = **1.5 B/value**, escapes ≤ n·k/200 (`kernel_map_2026-10-29.md:36-37`). The kernel rebuilds BF16 with a packed nibble decode, not a bit cursor (`problems/decode_layer/stack/cand_stack8d.py:9467-9472`, `decode8` at `:9560-9567`): two `lop3`, two adds, four `prmt` per 8 weights. About **1–1.5 ALU/weight**, independent across those 8, on fixed 16 B parts (`:9573-9576`).

The code-plane entropy is **MEASURED** offline (`dev/research/ideas/OFFLINE_bf16_B5_B7_2026-10-27.md:134-157`):

| coder | code plane | total bits/value | vs 12 |
|---|---|---|---|
| global canonical prefix, max length 8 | 2.68–2.76 | **10.68–10.76** | **0.890–0.897 (−10.3% to −11.0%)** |
| order-0 floor H(bf16) | — | 10.46 | 0.872 (−12.8%) |

Huffman only reaches that floor with max length 11–12 (`:157-159`). The **−11%** used below is the max-8 code. The **−13%** is the entropy floor, not a code we can decode at the max-8 cost. Best-case bytes and a cheap decoder are not available together. This note still prices −13% as an upper bound on bytes, with the same decoder.

Per-matrix H(code) is 2.62–2.71 and exceptions are 0.01–0.02% (`:138-142`). One global codebook is enough. Router hi+lo is not this plane (B5 was the router idea, separate, and it is not this question).

Weight roofs at 4.8 TB/s (**DERIVED**, `n × 1.5 / 4.8e12`):

| tensor | values | bytes | roof µs | −11% of roof | −13% of roof |
|---|---|---|---|---|---|
| qkv `[2304,8192]` | 18,874,368 | 28,311,552 | 5.898 | 0.649 | 0.767 |
| o `[8192,1024]` | 8,388,608 | 12,582,912 | 2.621 | 0.288 | 0.341 |
| pooler `[4096,8192]` | 33,554,432 | 50,331,648 | 10.486 | 1.153 | 1.363 |
| unpooler, T≤8 slice `[1024,4096]` | 4,194,304 | 6,291,456 | 1.311 | 0.144 | 0.170 |
| unpooler, T≥16 full | 33,554,432 | 50,331,648 | 10.486 | 1.153 | 1.363 |
| router hi+lo `[256,8192]` × 4 B | 2,097,152 | 8,388,608 | 1.748 | 0 | 0 |

ncu's `dram_rd` column is MiB (`h200/results/s8d_ncu/table_met.txt`). qkv reads 27.074 MiB against a 27.000 MiB weight, so the weight is 99.7% of the read. o 12.12 vs 12.00, pr 56.21 vs 56.00 (pooler 48 + router 8), un T1 6.05 vs 6.00, un T16 48.09 vs 48.00. Activations are noise next to W. The compressible share of the fused pr read is 48/56 = 86%.

## 2. Why the earlier 12-bit tests do not say "the decoder is free"

From `dev/kb/bf16_proj.md`. These are not five measurements of a prefix code. They are five losses on the same small-m 12-bit consumer, and the two that touched decode cost went the wrong way.

- **D1 (B-K12-P1, `:180`) NO-GO.** A new m=128 WGMMA grid on real 12-bit planes. Loads only: 2.38 / 2.60 TB/s (pooler / unpooler). Adding today's unpack + escape patch: 2.08 / 2.52 TB/s, **+3.1 / +0.6 µs**. The full kernel's best arm was 42.4 / 28.4 µs against a board of 20.53 / 18.91. The binder was the register-staged plane (8 warps × PF 4 × 1.5 KB = 48 KB in flight per SM), not the unpack. A prefix stream is a less regular load than that plane, so it moves the thing D1 showed was binding, and the unpack itself was already not free.
- **P2 (B-K12-P2, `:181`) NO-GO.** d32 m32w, wait 1 vs the kernel as-is. qkv 17.66 → 17.86 µs (no gain). Pooler 22.34 → **29.89 µs**. Needed >1.9 / 2.2 µs. A small pipeline tweak on the 12-bit path cost the pooler 7.6 µs.
- **m32w (B-22, `:83`) NO-GO.** d32 qkv and pooler dispatched onto the existing m32w plans: 13.84 vs 11.94 µs (+16%) and 18.32 vs 16.14 µs (+13%). Do not retry that dispatch.
- **un32 (B-23, `:84`) CLOSED.** Five-point unpooler d32 sweep. The screen kept the incumbent. Next best was +6%.
- **r128 (B-24, `:85`) CLOSED.** Router m128 S=16 and m256 S=8, not a compression test. The tried launches were 26–51% slower (occupancy 7 and 15). Included because the lane logged it with the other 12-bit consumer rejects: the small-m kernel is easy to slow down and hard to speed up by retuning.

The standing rule (`:152-153`, from `dev/research/BF16_GAP_vs_public_2026-10-27.md:30-60`): compression pays only if the unpack is under **10–14 integer instructions per byte**, and on small matrices that chain is serial and does not hide behind memory stalls. The max-8 code is 3.0–3.7 instructions per compressed byte (`OFFLINE_bf16_B5_B7_2026-10-27.md:172-173`), so it passes the byte budget and still fails the second sentence on these shapes. The KB's own resume line says not to attempt further weight compression on short-K shapes without a profile (`bf16_proj.md:167`). This ncu profile is that evidence, and it points down.

## 3. Per projection and T: how much time is bytes, and what −11% / −13% is worth

### 3.1 Measured picture

Times are nsys exposed µs for T≤16 (`problems/decode_layer/stack/ncu_proj/ANALYSIS.md:35-47`, stack8d, jobs 0646/0647) and the stack8b graph increments for T=32 (`problems/decode_layer/stack/NEXT_LEVERS.md:25-31`, job 0610). They match within ~0.3 µs where both exist. The box clock in that ncu window was **1.75–1.80 GHz**, not 1.98 (`ANALYSIS.md:8-12`). DRAM-bound conclusions barely move with the clock. An ALU tax measured there is ~10% heavier than at 1.98 GHz.

Active DRAM% (**DERIVED**) = ncu `dram_pct × dur / (cyc_max / 1.78 GHz)`, so the fixed ~2 µs ncu pad is taken out. `cyc_max` and `dur` are `table_met.txt`.

| T | kernel | t µs | W roof µs | roof/t | active DRAM | what the extra time is |
|---|---|---|---|---|---|---|
| 1 | qkv | 9.76 | 5.90 | 60% | 63% | +2.3 µs fixed. Top stall `wait` 1.40 (the 12-bit chain). Issue 40%, occ 13%. Grid 96, 36 SMs idle |
| 1 | o | 5.22 | 2.62 | 50% | 39% | +2.2 µs. Latency-bound 12 MB stream, DRAM ~30% elapsed. long_sb 2.59 |
| 1 | pr | 17.30 | 10.49 pooler | 61% of t is the pooler roof | 67% | +5.1 µs, of which the busy-SM tail is 1.97. long_sb 3.78. Router bytes do not shrink |
| 1 | un | 3.78 | 1.31 | 35% | 32% | +2.5 µs ramp. Top stall `barrier`. DRAM 22% elapsed |
| 8 | qkv | 9.92 | 5.90 | 59% | 63% | +2.4 µs, same stall mix as T=1 |
| 8 | o | 5.34 | 2.62 | 49% | 40% | +2.3 µs, same latency-bound stream |
| 8 | pr | 19.33 | 10.49 | 54% | 62% | +7.1 µs. Tail 4.00 µs. DRAM bytes flat vs T=1 (56.2–56.7 MiB) |
| 8 | un | 3.74 | 1.31 | 35% | 31% | +2.4 µs, same ramp |
| 16 | qkv | 10.24 | 5.90 | 58% | 61% | +2.7 µs. `wait` still on top |
| 16 | o | 4.03 | 2.62 | 65% | 47% | +1.0 µs. Still DRAM 35% elapsed, long_sb 3.51 |
| 16 | pr | 19.01 | 10.49 | 55% | 60% | +6.8 µs. Tail 3.73 µs. Mean-SM cycles flat across T |
| 16 | un | 13.65 | 10.49 | 77% | **74%** | +3.2 µs. long_sb 4.76. The only projection that is mostly a stream |
| 32 | qkv | 11.5 | 5.90 | 51% | not measured | **ESTIMATE** same limiter, larger gap (11.5 vs the 7.5 µs single-kernel curve in `NEXT_LEVERS.md:35`) |
| 32 | o | 4.8 | 2.62 | 55% | not measured | same small stream. K=1024 |
| 32 | pooler | 14.5 | 10.49 | 72% | not measured | separate launch. Gap +3.9 µs vs the 10.65 µs map floor (`kernel_map:251`) |
| 32 | router | 5.0 | 1.75, cut 0 | — | not measured | 9 MB in ~5–6 µs ≈ 1.6 TB/s, latency-bound (`kernel_map:253`). B7 does not touch it |
| 32 | un | 13.8 | 10.49 | 76% | not measured | same full matrix as T=16, same gap shape (+3.1 µs vs the 10.70 µs floor) |

Sources for the diagnosis column: `ANALYSIS.md:49-72`. The pr tail and the flat DRAM bytes are **MEASURED** (`:59-63`). qkv's fixed cost was already closed (D-RF-QKSW / QKSK / R1, confirmed here, `:50-54`).

**Roof/t is not the fraction a byte cut gets back.** It is the time those weights would take at 4.8 TB/s, divided by the kernel. Every one of these kernels is above that roof. The over-floor is fixed cost (qkv), a short-stream round trip (o), a routing-CTA tail (pr), or a ramp (un at T≤8). Cutting stored bytes does not remove weights, so it does not shorten the dequant chain, the K-loop trip count, or the routing tail. It only shortens the bus term.

### 3.2 Capture, then the decode tax

**Marginal capture φ (ESTIMATE):** fraction of the roof-cut that becomes wall time if the decoder were free.

| kernel | φ realistic | φ best | why |
|---|---|---|---|
| qkv | 0.25 | 0.40 | Busy SMs are near their DRAM share, but the top stall is `wait`, and +2.3–2.7 µs is closed fixed cost. A shorter code-plane load does not remove a loop trip |
| o | 0.10 | 0.20 | DRAM 30–35% elapsed, K=1024, latency-bound. Fewer bytes per load do not shorten the round trip |
| pr / pooler | 0.50 | 0.70 | long_sb is the top stall and the stream is 50 MB, but the T-dependent tail and ~3 µs of structural gap do not scale. T=32 pooler has no routing tail inside it; that is worth ~0.1 on φ and ~0.01% of score, ignored below |
| un T≤8 | 0.10 | 0.25 | Barrier and ramp. The whole roof is 1.31 µs |
| un T≥16 | 0.65 | 0.85 | Active DRAM 74% at T=16, long_sb dominant. Still +3.2 µs over the roof, so not φ=1 |

Decoder-free µs = φ × (0.11 or 0.13) × roof. That is the whole byte prize.

**Decode tax (ESTIMATE).** The prefix code is 4–5 ops/symbol with a loop-carried cursor (`OFFLINE:173`: peek 8 bits, one LDS, cursor += length). `decode8` is ~1–1.5 ALU/weight and has no cursor. Delta taken as **+3.5 lane-inst/weight**. Issue time if the pipe is full:

`t_issue = n_weights × 3.5 / 32 / (4 sched × 1.78 GHz × n_SM)`

n_SM is the resident set: qkv 96 (grid 96), o 132, pr 128, un T≤8 128, un T≥16 132.

| kernel | issue µs at +3.5 | expose, realistic | tax realistic | expose, best | tax best |
|---|---|---|---|---|---|
| qkv | 3.02 | 0.35 | 1.06 | 0.15 | 0.45 |
| o | 0.98 | 0.50 | 0.49 | 0.25 | 0.24 |
| pooler | 4.03 | 0.25 | 1.01 | 0.10 | 0.40 |
| un T≤8 | 0.50 | 0.45 | 0.23 | 0.20 | 0.10 |
| un T≥16 | 3.91 | 0.20 | 0.78 | 0.08 | 0.31 |

Expose is the fraction of that issue time that does not hide. qkv is high because occ is 13%, the block is 9 warps, and `wait` is already the top stall, so a longer chain extends the limiter. o is high because K is short and long_sb is the load, not a place to hide a post-load cursor. pr and un16 are lower because long_sb is large and the blocks are wider (pr block 544 = 17 warps). Slot count is not the problem: qkv issues at 40%, and 3.0 µs of extra issue fits in the spare slots if the ops were independent. The cursor is not independent. The "2-cycle table path" in the offline note is a throughput claim. A dependent shared-memory lookup is closer to a 20-cycle LDS if the warps run the loop in phase. The expose fractions are the allowance for that, not a measurement.

B7's full-machine budget (132 SM × 4 × 1.98 GHz = 8.36 lane-inst per byte at 4 TB/s, `:167-168`) is why 3.0–3.7 inst/byte looked cheap. Decode's qkv does not have that budget in practice: 96 SMs, the chain already on the critical path, and the same number of weights after the byte cut.

### 3.3 Net µs per kernel

Gross is decoder-free. Net = gross − tax. Same numbers at every T that uses that matrix. The T=32 router adds 0.

| kernel | gross −11% | tax real. | **net real.** | gross −13% at φ best | tax best | **net best** |
|---|---|---|---|---|---|---|
| qkv | 0.16 | 1.06 | **−0.89** | 0.31 | 0.45 | **−0.15** |
| o | 0.03 | 0.49 | **−0.46** | 0.07 | 0.24 | **−0.18** |
| pr / pooler | 0.58 | 1.01 | **−0.43** | 0.95 | 0.40 | **+0.55** |
| un T≤8 | 0.01 | 0.23 | **−0.21** | 0.04 | 0.10 | **−0.06** |
| un T≥16 | 0.75 | 0.78 | **−0.03** | 1.16 | 0.31 | **+0.85** |

Reading the realistic column: the only kernel where the byte prize is even in the same neighborhood as the tax is the full unpooler, and there the net is about zero. qkv, o, the fused pr, and the sliced unpooler get slower. The best column needs the entropy-floor byte cut (which the max-8 code does not reach) together with an expose of 8–15%. Even then qkv and o stay negative, because their gross never clears 0.3 µs.

Per T, realistic / best, summed across the projections that run (**DERIVED** from the table):

| T | kernels | net realistic µs | net best µs |
|---|---|---|---|
| 1 | qkv + o + pr + un slice | −1.99 | +0.16 |
| 8 | same | −1.99 | +0.16 |
| 16 | qkv + o + pr + un full | −1.81 | +1.07 |
| 32 | qkv + o + pooler + un full (router 0) | −1.81 | +1.07 |

## 4. Decode score

Score weights are the stack8b spans (`NEXT_LEVERS.md:9-21`). One µs on both layers of a load:

| load | T | % of decode score per µs |
|---|---|---|
| d1 pair | 1 | 0.217 |
| v1 pair | 8 | 0.164 |
| d16 pair | 16 | 0.108 |
| d32 pair | 32 | 0.083 |
| v16, v32 | 128, 256 | 0 (not the 12-bit path) |

1 µs on all four T≤8 shapes is 0.381%, which is the note's 0.38%. Full-layer shapes run the same projection kernels (`NEXT_LEVERS.md:34`), so a µs saved on a projection counts in the pair.

**Realistic (−11%, φ realistic, expose as in §3.2):**

```
T1:  −1.99 × 0.217 = −0.432%
T8:  −1.99 × 0.164 = −0.326%
T16: −1.81 × 0.108 = −0.195%
T32: −1.81 × 0.083 = −0.150%
sum = −1.10%
```

**Sensitivity, same gross, half the expose:** nets become qkv −0.37, o −0.22, pr +0.07, un8 −0.10, un16 +0.36. Summed, T≤8 is −0.61 µs and T≥16 is −0.15 µs. Score **−0.26%**. Still a loss. This is the "maybe the chain hides better than I think" case. It does not cross zero.

**Best (−13% bytes, φ best, expose best):**

```
T1:  +0.16 × 0.217 = +0.035%
T8:  +0.16 × 0.164 = +0.026%
T16: +1.07 × 0.108 = +0.116%
T32: +1.07 × 0.083 = +0.089%
sum = +0.27%
```

**Decoder-free ceiling**, for comparison with the old note only. Realistic φ at −11%: T≤8 0.78 µs, T≥16 1.52 µs, score **+0.59%**. Best φ at −13%: 1.37 / 2.49 µs, score **+1.00%**. That is the band the bf16 revisit item quotes as +0.9% to +1.2% after a haircut (`bf16_proj.md:115`, source `OFFLINE:182-198`). It was priced on the bf16_proj geomean, where these GEMVs are the whole problem and o was not yet on the 12-bit path. On decode the same µs are a thin slice of a layer whose score is MoE and attention (`kernel_map:311-316`: sk2 was 13.8% of one profile). And the ceiling is before the tax, which is the whole question.

Kernel-map O5's old ceiling was ≤ +1.4% with the explicit caveat that the GEMVs sit 3–6 µs above the byte floor so time may not follow (`kernel_map:384`). This note is that caveat, with the ncu stalls and the decode8 delta filled in. O5 should be treated as closed for decode.

## 5. Build effort and risk

What would have to be written:

- A prepare-time encoder. One global 256-entry codebook, per-lane bit packing, a 4 B/block offset, escapes left as they are. The offline distribution is stable across the four matrices. CPU, untimed, and the 300 s prepare cap (`TASK.md:27`) is not the risk. About half a day, **ESTIMATE**.
- An in-kernel decoder on every `decode8` call (qkv, o, pooler, unpooler, and the fused sk2f path: call sites in `cand_stack8d.py` at `:9942`, `:9966`, `:9985-9988`, `:11191-11192`, `:11761`). The current COMP=1 layout is three aligned 16 B parts per 32 weights per lane, loaded with `ld.global.nc.v4` (`:9519-9529`, `:9573-9576`). A variable-length plane does not fit that. The loader, the prefetch depth, and the K-loop have to change, not just `decode8`. sk2f also streams the router hi+lo, which stays byte-packed, so the fused kernel grows a second load shape.
- Gates so T>32 stays on the plain BF16 path, plus the escape patch still correcting the out-of-window weights exactly.

**ESTIMATE: 4–8 days** to a correct four-projection kernel and a box A/B, after the encoder. Today is 2026-10-29. That is the window through Nov 4, spent on a change whose central estimate is a loss.

Risk, performance first:

- One format. It cannot be turned on only for the full unpooler. qkv runs on every T≤32 shape, and the T≤8 pair is 0.381%/µs. A qkv regression is the expensive direction.
- Registers. The offline note allows +2 regs/lane and a 1 KB smem table (`OFFLINE:225-226`). pr is already at 88–90 regs (`table_met.txt`, occ 23%). Spilling or dropping a CTA/SM on sk2f is a real way to lose the 17–19 µs kernel by more than the 0.6 µs byte prize.
- In-flight bytes. D1's binder was exactly a decoder pipeline that could not keep the plane moving. Replacing aligned `uint4` loads with a bit cursor moves toward that failure, not away from it.
- Correctness risk is the smaller one. The format is lossless and bit-exact against today's BF16, same as the shipped 12-bit path, and prepare can round-trip on the CPU before any launch. Numerics are not why this is a no.

## 6. The falsifier, if a box slot is otherwise idle

Do not write the encoder. In a lab copy of the current sk2, keep the 12-bit loads and `decode8`'s result. Add a loop-carried 32-bit cursor through the K loop and, inside `decode8`, four dependent integer ops per weight (32 per call) whose result is tied to an `asm volatile` output so ptxas cannot delete it, and then canceled so the BF16 fragments do not change. That is the cursor cost without any of the byte saving, which is the right direction to falsify: the saving is at most the roof-cut in §1, and the tax is what this measures.

Time qkv at T=1 and the fused pr at T=1, graph replay, against the unmodified kernel.

- **Kill** if qkv T=1 grows by **≥ 0.3 µs**. That is already half of qkv's entire 0.65 µs roof-cut, and about twice the realistic captured gross (0.16 µs). 0.3 µs on the T=1 and T=8 pairs is 0.11% of decode score from qkv alone, before o, pr, and the sliced unpooler pay the same tax.
- A number under 0.15 µs on qkv and under 0.3 µs on pr would mean the chain hides better than §3.2. It would still not justify the encoder before Nov 4. The best full estimate is +0.27%, the real decoder also changes the load pipeline (which this stub does not), and D1 already showed that part is not free.

## 7. Recommendation

**Don't build.** The −11% byte cut is real and legal. On these four kernels it is worth, decoder-free, about +0.6% of decode in the realistic capture model and about +1.0% if every optimistic capture assumption holds and the code reaches the entropy floor. The inner-loop tax on `decode8`, which is already the top stall on qkv, is larger than that prize on every kernel except the full unpooler, where it ties. Shipped as one format, the realistic score is about −1.1%, and about −0.3% even if the chain hides twice as well as estimated. The best case is about +0.3%.

That is below a multi-day change in this window. The ranked decode levers that are still open are fusion and routing spread, not weight bytes (`NEXT_LEVERS.md`, and `ANALYSIS.md:74-101`). Leave B7 closed on decode unless the falsifier in §6 is essentially free and comes back far under the kill line. Even then, re-price before writing the encoder.
