# Full-q8 attention load path: ceiling, shared memory, and gather designs

**Status: FINAL — all planned measurements through 0481 are included. No design adopted; hard3 unchanged.**
Research only. No production file was changed and no OKC run was made. Base is `problems/attention_decode/rebase/cand_vj_hard3.py`, md5 `8c222e4322b21dd8276caeada0aea432`.

Evidence labels: **MEASURED** means our hardware run, compiler output, or direct source/layout inspection; **ESTIMATED** means arithmetic or an unimplemented design; **CLAIMED** means an interpretation not yet isolated by an experiment.

## 1. Question and starting evidence

The target is `attn_kernel<8,true,0>` on full layers, especially verify-16/32. The paged-KV ceiling also informs q_len1 decode-16/32 full, but the shared-memory inventory and five-stage design below are q8-only; q_len1 needs a separate layout audit before receiving them. The question is why the q8 load-only path streams about 3.87 TB/s when large contiguous reads reach about 4.45 TB/s, and which load-side redesign can close that gap.

MEASURED starting points (H200 job 0341, clocks locked at 1980 MHz; `problems/attention_decode/fullq8/HANDOFF.md`):

| b32 full q8 variant | median |
|---|---:|
| hard3 | 181.30 µs |
| load-only / nocomp | 173.44 µs |
| consumers-only / noload | 135.42 µs |
| no page indices or K/V / noload2 | 135.09 µs |

Thus consumer work adds 7.86 µs to the load-only path, and the load-only path is 95.7% of the complete kernel. At the stated 3.87 TB/s, reaching 4.45 TB/s on identical bytes would make the load path about 150.9 µs; adding the same 7.86 µs gives about 158.7 µs, a 12.4% upper-bound improvement over 181.3 µs (**ESTIMATED**, not an expected candidate gain).

Other measured evidence:

- Two CTAs/SM, each with 384 threads: 256 consumer threads plus 128 producer threads; four K/V stages of 16 KiB each.
- NCU: DRAM 74.7% of peak, issue 53.7%, tensor 27%, LSU 21%. The largest single-instruction stall is the producer's first use of a page index loaded one tile ahead.
- Moving that index prefetch to two or three tiles ahead does not fix it. Job 0365: pf3 is a real loss, and even the load-only arm slows from 0.9193 to 0.9244 of baseline. The index stall is therefore not, by itself, evidence that a deeper index prefetch will help (**MEASURED**).
- Per-row TMA gathers previously lost 2.1× upstream (KB A-28, **MEASURED upstream**, not a new result here).

## 2. Experiment

Artifacts are in `problems/attention_decode/loadpath/`.

`run.py` uses the actual `reference.generate_input` for full TP8, page-size-1, agentic, coherent inputs. Timed kernels read the original randomized page table and each token's full 128 B of K plus 128 B of V. The diagnostic controls are:

- **real**: original random physical pages;
- **sorted**: the same physical pages sorted within each request, isolating order/locality without changing the page set;
- **linear**: contiguous physical pages, an upper-bound control rather than an implementable free repack;
- **LDG**: vector 16 B plain loads with explicit register windows;
- **cp.async**: 16 B asynchronous copies, the production transfer size; four page-index loads are issued independently before their dependent K/V copies so the benchmark does not introduce an artificial serial index chain;
- **bulk**: 128 B `cp.async.bulk` rows, distributed over 64 threads or issued serially by one thread;
- **grouped bulk**: 512 B or 2 KiB copies, legal only for the linear control;
- **depth / CTA sweep**: 1, 2, 4, 5, 6, 8 stages and 1, 2, 4 CTAs/SM;
- **split-grid sweep**: the same keys partitioned over 4× or 8×132 CTAs with natural occupancy;
- **nosink**: removes checksum reads while retaining volatile copies and completion waits;
- **production_base / production_nocomp**: same-process anchors to hard3 and its load-only ablation.

Every checked arm validates a modulo-2^32 sum of every 32-bit K/V word against a PyTorch gather. Timing is CUDA-graph replay after a 512 MiB read flush and a 300 µs gate, with replay overhead measured and subtracted. Arms are interleaved and their order reversed on alternating repetitions. Three independent blocks use fresh processes and page-table seeds. Raw replays and page-table hashes are retained in `results/block*.json`.

Local CUDA-13.0 preflight passed with no spills (`results/preflight.log`), and the local judge-image build passed and was pushed to the box cache (`results/localwarm.log`). These are research streams, not attention implementations and not candidates for submission.

Caveats:

- LDG `depth` is source-level unrolling, not proof of outstanding HBM bytes; the register report and achieved bandwidth must be read together.
- cp.async/bulk window numbers are allocated ring capacity, not measured outstanding bytes.
- The microbench has 128 producer-like threads, not the production kernel's 384 threads. Production anchors measure that difference directly; nosink and NCU arms help isolate checksum/issue effects.
- Split-grid and sorted/linear arms are mechanism bounds. They do not include production merge costs or a legal way to sort fresh page tables outside the timed call.

## 3. H200 microbenchmark results

### Three independent blocks, MEASURED job 0404

Each block is a fresh process and fresh page-table seed, with 15 interleaved cold-L2 graph replays per arm. Every checked arm passed `CHECKSUM_OK` on every shape; every block ended `LOADPATH_RUN_OK`. The box reported 1830 MHz current SM clock and 3201 MHz memory clock at this job, so absolute times are compared primarily within each interleaved process, not assumed comparable to job 0341's clocks. The earlier 12-replay screen (job 0400) agrees with these results.

The table gives median of block medians and the independent-block range. It is not a confidence interval. Full 72-arm data is in `results/summary.md` / `summary.json`; raw replays and page-table hashes are in `results/block{0,1,2}.json`.

B32 q8, 650,275,072 useful K+V bytes in block 0 (other seeds differ slightly):

| arm | time, median [range] | useful TB/s | meaning |
|---|---:|---:|---|
| production base | 181.440 [179.76, 181.58] µs | 3.633 | hard3 anchor |
| production nocomp | 175.552 [173.33, 175.76] µs | 3.755 | load-only anchor |
| cp.async `1_d1_c2` | 240.350 [237.46, 241.74] µs | 2.739 | 32 KiB allocated window/SM |
| cp.async `1_d2_c2` | 238.660 [235.44, 239.06] µs | 2.762 | 64 KiB/SM |
| cp.async `1_d4_c2` | 180.256 [177.36, 180.69] µs | 3.658 | 128 KiB/SM |
| cp.async `1_d5_c2` | 180.736 [178.06, 181.26] µs | 3.647 | 160 KiB/SM; +0.27% time vs d4 |
| cp.async `1_d6_c2` | 180.512 [178.03, 180.72] µs | 3.653 | 192 KiB/SM; +0.14% vs d4 |
| cp.async `1_d8_c1` | 256.256 [252.50, 256.46] µs | 2.575 | one CTA, same 128 KiB/SM as two×d4 |
| cp.async `1_d2_c4` | 175.936 [173.39, 176.62] µs | 3.747 | four CTAs, same 128 KiB/SM as two×d4 |
| cp.async `1_d4_grid8` | 171.392 [169.52, 171.60] µs | 3.846 | three resident CTAs/SM, 192 KiB allocated/SM |
| cp.async `1_d4_nosink` | 177.696 [175.31, 178.13] µs | 3.710 | no checksum reads |
| cp.async `1_d6_nosink` | 177.978 [176.05, 178.29] µs | 3.704 | deeper ring still flat |
| LDG `0_d2_c2` | 212.510 [210.00, 212.82] µs | 3.102 | two CTAs, two-tile unroll |
| LDG `0_d4_c2` | 195.040 [192.27, 195.50] µs | 3.381 | two CTAs, four-tile unroll |
| LDG `0_d2_grid8` | 162.752 [159.76, 163.09] µs | 4.053 | checked best real-pattern arm |
| LDG `0_d2_grid8_nosink` | **162.656 [160.50, 162.90] µs** | **4.053** | same within noise without checksum |
| LDG `0_d4_grid4_nosink` | 163.296 [161.20, 163.92] µs | 4.034 | four-tile unroll / 4× grid |
| LDG `0_d4_grid8_nosink` | 164.448 [161.97, 164.69] µs | 4.013 | four-tile unroll / 8× grid |
| distributed bulk `2_d4_c2` | 411.920 [406.32, 412.16] µs | 1.600 | 64 threads issue 128 B rows |
| serial bulk `tma_single_d4` | 1252.54 [1236.50, 1254.42] µs | 0.526 | one thread issues every row |
| sorted cp.async `sorted_1_d4` | 177.824 [175.95, 178.64] µs | 3.700 | 1.35% faster than real |
| linear cp.async `linear_1_d4` | 166.288 [165.81, 166.91] µs | 3.949 | 7.75% faster than real |
| linear 512 B bulk `linear_3_d4` | 267.104 [264.30, 267.34] µs | 2.468 | larger requests help bulk, still below cp.async |
| linear 2 KiB bulk `linear_4_d4` | 179.168 [175.76, 180.59] µs | 3.679 | still below linear cp.async |

Cross-shape anchors:

| shape | production base | production nocomp | best cp.async grid | best LDG grid |
|---|---:|---:|---:|---:|
| b16 q8 | 98.064 µs | 91.744 µs | 88.272 µs | **82.192 µs** |
| b32 q8 | 181.440 µs | 175.552 µs | 171.392 µs | **162.656 µs** |
| b16 q1 | 85.840 µs | — | 88.208 µs | **81.872 µs** |
| b32 q1 | 166.624 µs | — | 171.392 µs | **163.008 µs** |

The q1 rows show why this investigation does not imply an equally large decode win: best LDG is only 4.6% / 2.2% faster than b16/b32 q1 production, and split-grid cp.async alone is slower than q1 production. Q8 has more headroom, but every production integration cost still has to be measured.

## 4. What is already settled about the 3.87 versus 4.45 TB/s gap

### Little's-law arithmetic

At an assumed loaded latency of 1.5 µs and 132 SMs (**ESTIMATED**, because 1.5 µs is an input assumption, not a new measurement):

| throughput | required bytes in flight per SM |
|---|---:|
| 3.87 TB/s | 43,977 B = 42.95 KiB |
| 4.45 TB/s | 50,568 B = 49.38 KiB |

The current two-CTA, four-stage rings allocate 128 KiB/SM. Therefore capacity alone would be sufficient if the whole ring were kept occupied. **MEASURED verdict:** capacity beyond four stages is not the limit. D5 and D6 are flat/slightly slower on every q8 block, and their replay ranges overlap D4. A stage being consumed has already completed, so only the other stages can remain outstanding; allocated window size is not actual bytes in flight. More independent CTA/LDG streams does help, which is the useful form of concurrency here.

### NCU cross-check, MEASURED job 0405

Block-0 useful K+V bytes are 650.275 MB. Every real-pattern NCU arm reads about 660.5 MB from DRAM; the extra 1.57% is metadata/page-table traffic, common to the arms. No arm showed LG-throttle or MIO-throttle stalls.

| arm | duration | DRAM read | DRAM TB/s | issue active |
|---|---:|---:|---:|---:|
| LDG real `0_d2_grid8` | 162.14 µs | 660.582 MB | **4.074** | 14.22% |
| cp.async real `1_d4_c2` | 179.52 µs | 660.503 MB | 3.679 | 14.62% |
| cp.async real `1_d5_c2` | 180.83 µs | 660.507 MB | 3.653 | 14.64% |
| cp.async sorted `sorted_1_d4` | 178.05 µs | 660.508 MB | 3.710 | 14.77% |
| cp.async linear `linear_1_d4` | 169.15 µs | 660.518 MB | 3.905 | 15.68% |
| distributed bulk real `2_d4_c2` | 407.42 µs | 660.520 MB | 1.621 | 16.06% |
| bulk linear 2 KiB `linear_4_d4` | 178.37 µs | 660.496 MB | 3.703 | 11.33% |

Raw exports are `results/ncu_*.csv`, summarized in `results/ncu_summary.json`.

### L2 sectors and overfetch

Job-0341 production NCU reads 20,771,711 L2 sectors × 32 B = **664,694,752 B** and **665,009,408 B** from DRAM, a 0.047% difference. Job-0405 microbenchmark arms likewise have essentially identical L2-read-sector and DRAM byte counts. There is no large cold-L2 amplification and no sector-remapping prize that can explain the bandwidth gap (**MEASURED**).

### Producer issue rate

The microbenchmark issue rates are only 14–16%, with zero LG/MIO throttle; production's whole-kernel issue rate is 53.7%, also not saturation (**MEASURED**). Removing checksum work does not change best LDG (162.752 checked versus 162.656 nosink, within noise), and removing it from cp.async gives only about 1.4% (**MEASURED**). Therefore producer/checksum instruction issue is not the main 3.87→4.45 gap. Serial bulk is slow because of its exposed dependent issue path, not because bulk wins when distributed.

### Page order, contiguity, and the actual pattern ceiling

- Sorting the same physical page set changes cp.async from 3.658 to 3.700 TB/s, about 1% (**MEASURED**). DRAM page/bank ordering is therefore not the main gap.
- Making pages physically contiguous reaches 3.949 TB/s with cp.async, a 7.75% time improvement (**MEASURED**). The 128 B gather/contiguity penalty is real, but linear is a diagnostic, not a legal free repack of fresh inputs.
- The best real-pattern arm is split-grid LDG at 4.053 TB/s, independently confirmed by NCU at 4.074 TB/s (**MEASURED**). This, not 4.45 TB/s, is the achievable ceiling measured for the actual access pattern in this experiment.
- **Matched-kernel proof (job 0418, 30 reps):** the identical LDG/grid/nosink arm runs 160.56 µs on real pages, 160.77 µs on sorted pages, and 150.45 µs on linear pages: **4.066 / 4.060 / 4.339 TB/s**. Thus sorting has no effect, while physical contiguity explains essentially all remaining distance to the 4.45 TB/s bulk-copy reference (itself only 2.5% above linear LDG).
- Split-grid cp.async reaches 3.846 TB/s, about 95% of that pattern ceiling. Only split-grid LDG reaches it; 128 B bulk, larger linear bulk, deeper rings, and one-CTA rings do not.

### Arbitrary multi-row TMA gather

A compile-only PTX probe of `cp.async.bulk.tensor.2d...tile::gather4` fails on sm_90a:

```text
Feature '.tile::gather4 with destination state space as .shared::cluster' not supported on .target 'sm_90a'
```

This is **MEASURED** (`gather4_probe.cu`, `results/gather4_sm90.log`). Arbitrary four-page TMA gather is not available on the judge GPU. Grouping multiple rows into one larger 1-D bulk request is useful only for physically consecutive source rows, which random page-size-1 production tables almost never provide.

## 5. Exact flat-q8 shared-memory inventory

MEASURED by host-compiling an exact copy of the active `Smem<8,true>` declaration (`smem_layout.cpp`, `results/smem_layout.txt`). Offsets below are for the four-stage base. `STAGE_BYTES=8192`; K and V each have four stages.

| field | offset | bytes | role in the active flat-q8 path |
|---|---:|---:|---|
| `k` | 0 | 32,768 | four FP8 K stages |
| `v` | 32,768 | 32,768 | four FP8 V stages |
| `mbar[8]` | 65,536 | 64 | unused: non-producer TMA mode is off |
| `pbar[4]` | 65,600 | 32 | unused: q8 page-table TMA is off |
| `pgc` | 65,632 | 4 | unused: page-index continuation is off |
| `dbgn` | 65,636 | 4 | debug only, off |
| `vidx` | 65,640 | 4 | W0 weighted partition, off in hard3 |
| `pidx[4][80]` | 65,664 | 1,280 | unused q8 page-index ring |
| `full[8]` | 66,944 | 64 | active stage-full barriers |
| `empty[8]` | 67,008 | 64 | active stage-empty barriers |
| `vtf[2]` | 67,072 | 16 | unused: producer transpose is off |
| `vte[2]` | 67,088 | 16 | unused: producer transpose is off |
| `qdone` | 67,104 | 8 | unused: producer transpose is off |
| `claim[2]` | 67,112 | 8 | unused: F2 is off |
| `nxt[4][2]` | 67,120 | 32 | unused: F2 is off |
| `idx[8*64]` | 67,152 | 2,048 | unused: non-producer page-index staging |
| `kvq` | 69,632 | 18,432 | raw-Q staging, then 2 heads × double-buffered Vᵀ (4×4,608 B) |
| `q8s` | 88,064 | 8,192 | persistent per-segment E4M3 Q, two heads |
| `kvst` | 96,256 | 4,096 | transient raw new K/V, BF16 |
| `gst` | 100,352 | 4,096 | cluster gate staging; flat path never uses it |
| `kn` | 104,448 | 1,024 | quantized new K, needed by new-row patches |
| `vn` | 105,472 | 1,024 | quantized new V, needed by new-row patches |
| `cs` | 106,496 | 1,024 | transient RoPE cosine |
| `sn` | 107,520 | 1,024 | transient RoPE sine |
| `ifreq[32]` | 108,544 | 128 | transient RoPE frequencies |
| `scl[4]` | 108,672 | 16 | K/V scales |
| `cloc[8]` | 108,688 | 64 | new-token cache rows |
| `flag` | 108,752 | 4 | finalization |
| `sense` | 108,756 | 4 | cooperative barrier epoch |
| `cum[513]` | 108,760 | 2,052 | flat request prefix sums |
| `seg[64][3]` | 110,812 | 768 | flat segment list |
| `nseg` | 111,580 | 4 | segment count |
| `fcs`, `fce` | 111,584 | 8 | flat CTA key range |
| `pseg[64][3]` | 111,592 | 768 | unused: dynamic chunks off |
| `pnseg`, `pchunk` | 112,360 | 8 | unused: dynamic chunks off |
| `dq[16][4]` | 112,368 | 256 | unused: dynamic chunks off |
| `dqf[16]` | 112,624 | 128 | unused: dynamic chunks off |
| `dqe[16]` | 112,752 | 128 | unused: dynamic chunks off |
| internal alignment/tail padding | — | 1,236 | alignment to 128/1024 B |
| **`sizeof(Smem)`** | — | **113,664** | |
| launch base-alignment allowance | — | 1,024 | host launches `sizeof(Smem)+1024` |
| **launch allocation / CTA** | — | **114,688 B = 112 KiB** | two CTAs = 224 KiB/SM |

### Five-stage budget

MEASURED layout arithmetic (`results/smem_layout5.txt`): five stages changes `sizeof(Smem)` to 131,072 B and launch allocation to **132,096 B = 129 KiB**. K/V add 16,384 B and the unused `idx` declaration adds 512 B. Two such CTAs need 258 KiB, so fitting the 228 KiB/SM budget requires **15,360 B reclaimed per CTA**.

### Lowest-risk way to fit it

Direct source-use inspection plus host-layout measurements gives this design (**MEASURED layout; ESTIMATED implementation safety until compiled and runtime-tested**):

1. **Compile away flat-unused fields: 10,240 B net.** This removes the unused TMA/page-index, PTR/F2/dynamic-queue, debug/W0, `idx`, `gst`, and associated arrays listed above. Control five-stage launch allocation: 121,856 B (`results/layout_trim_control.txt`).
2. **Union `q8s` with a 6,272 B prologue-transient struct containing `kvst`, `cs`, `sn`, and `ifreq`: another 6,144 B net launch reduction.** In the flat producer path QDIRECT is false. Raw new-K/V is consumed at source lines 2673–2729 and RoPE is last read there; consumers write `q8s` later at lines 2942–2970. The loop waits for all WGMMAs before the next segment, so these lifetimes do not overlap. Unlike a full-only deletion of RoPE arrays, this union also preserves sliding-layer support.
3. **Result: 114,688 B `sizeof`, 115,712 B launch allocation per CTA.** Two CTAs use 231,424 B = 226 KiB, leaving 2 KiB/SM. The measured host layout is `results/layout_trim_qunion.txt`.

This fits five stages **without removing the Vᵀ double buffer or moving Q back to registers**. It adds 1,024 B per CTA over the current four-stage launch rather than 17,408 B.

### Other reclamation options, ranked by attractiveness

- **Single Vᵀ buffer per head: 9,216 B field savings, ESTIMATED medium risk/effort.** `PVSPLIT=1` already waits for PV at the tile end, so a single buffer is plausible. It is not a drop-in shrink: raw Q staging needs 16,384 B, while two Vᵀ head buffers need only 9,216 B. Q would need two staging passes or another overlay. It is unnecessary once the qunion trim fits five stages.
- **Move Q back to registers: 8,192 B, ESTIMATED high risk.** QSS exists because it saves eight live registers per consumer; current 104-register consumers are already near their limit. Likely spills or lost occupancy.
- **Reload quantized `kn`/`vn` on rare new-row tiles: 2,048 B, ESTIMATED small traffic but medium implementation risk.** These values are otherwise needed throughout segment boundaries. Not needed for the five-stage fit.
- **One CTA/SM with a deeper ring:** the unmodified layout fits ten stages at 216,064 B launch; twelve does not fit. With the 16,384 B net trim, eleven stages is estimated to fit at 217,088 B. This halves the number of independent producer warpgroups per SM and overlaps with the already-rejected F2 direction, so it must win the `1_d8_c1` versus `2×d4` microbenchmark before implementation.
- **Smaller page-index rings:** irrelevant to the active flat-q8 path: its indices are already in producer registers and the 1,280 B `pidx` TMA ring is unused. Removing that unused storage is part of the 10,240 B trim.

## 6. Alternative gather designs and integration costs

MEASURED verdicts against the 4.053 TB/s real-pattern ceiling:

| design | result | verdict |
|---|---|---|
| split-grid LDG | 4.053 TB/s; NCU 4.074 TB/s | only arm that reaches the measured real-pattern ceiling; production integration remains an upper bound |
| split-grid cp.async | 3.846 TB/s | closest cp.async arm, about 95% of ceiling |
| distributed 128 B bulk | 1.600 TB/s | rejected; not an issue-rate fix |
| serial 128 B bulk | 0.526 TB/s | strongly rejected |
| grouped 512 B / 2 KiB bulk | 2.468 / 3.679 TB/s, linear only | rejected; still below cp.async and unavailable for random rows |
| arbitrary four-row TMA gather | sm_90a ptxas rejects `tile::gather4` | unavailable |
| one CTA with eight stages | 2.575 TB/s versus 3.658 for two×d4 | rejected |
| five/six stages | d5 +0.27%, d6 +0.14% time versus d4 | no gain; do not implement for speed |

A split-grid microbenchmark win is only an upper bound. Production CTAs also hold Q, Vᵀ, and merge state. The 0422 occupancy control makes this explicit: ordinary cp.async d4 is 177.09 µs, an 8× grid with the same two resident CTAs is 178.48 µs, and the faster three-resident-CTA arm (167.98 µs) exists only without production storage. D2/qunion/single-VT variants are 193.54–231.17 µs and still do not produce a fourth resident CTA (**MEASURED**).

## 7. Full-kernel follow-up: where the remaining time goes

### Ablation costs, MEASURED job 0438

All legal arms passed the reference; nocomp/noload/nored/nofin are intentionally wrong timing ablations. `nored` removes workspace reductions; `nofin` additionally removes the flat grid-wide finalize.

| quantity | b16 q8 | b32 q8 |
|---|---:|---:|
| production base | 98.192 µs | 181.520 µs |
| load-only nocomp | 91.952 µs | 174.848 µs |
| consumers-only noload | 75.168 µs | 135.504 µs |
| base − nocomp: exposed compute | **6.240 µs** | **6.672 µs** |
| base − nored: reductions + memory effects | 4.448 µs | 3.920 µs |
| nored − nofin: grid barrier + finalization | 3.728 µs | 4.384 µs |
| base − nofin: total merge/finalize | **8.176 µs** | **8.304 µs** |

Thus the full-versus-load-only gap is not one mechanism: exposed softmax/MMA/transpose costs about 6–7 µs, and merge/finalize costs about 8 µs. Consumer work is already mostly overlapped: noload is only 76–75% of the full time, while nocomp is 94–96%.

### Tail and prologue, MEASURED per-CTA timestamps

- B32 grid-barrier wait averages **13.279 µs** and reaches 28.256 µs; final output work averages only 1.346 µs. The slowest CTA reaches the finalize 10.016 µs after the median. B16 averages 10.668 µs wait, 1.071 µs final work, and has an 8.032 µs slowest-CTA tail.
- This is scheduler imbalance: b32 low-index CTAs average 19.792 µs of grid wait versus 6.767 µs for high-index CTAs. High-index CTAs reach the finalize much later.
- One-replay FPRO separates the prologue: actual Q staging is **0.768 µs**, partition 1.024 µs, segment-list construction 1.664 µs, Q pass 0.608 µs, and first-tile wait 0.736 µs on b32. Page-index removal is within noise and deeper page-index prefetch was already rejected. Q loading is not the main residual cost. Five-replay FPRO differences are not used because those stamps are first-replay-only.
- Reduction issue itself is about 0.70 µs; the larger reduction cost includes global memory traffic and interference.

### Grid and assignment experiments

MEASURED full-kernel outcomes, not microbenchmark extrapolations:

| arm | b16 q8 | b32 q8 | verdict |
|---|---:|---:|---|
| base | 98.192 µs | 181.520 µs | — |
| grid4 | 110.144 µs | 194.592 µs | +12.2% / +7.2% time; rejected |
| grid6 | 116.528 µs | 201.568 µs | +18.7% / +11.0%; rejected |
| swaphalf | 99.872 µs | 184.288 µs | +1.7% / +1.5%; rejected |
| grid4swap | 110.368 µs | 195.376 µs | rejected |

Above 264 CTAs the grid-wide finalize cannot stay resident, so these arms also switch to per-request last-CTA merges; they are not pure load redistribution. B32/B16 q1 grids also lose 2.7–8.6%. SEGK=900 changes b32 by only −0.34% with A/A +0.23%, b16 by −0.06% with A/A −0.57%, and its tail is worse; it has no robust win. The dynamic-chunk scheduler is rejected before timing: q8 has 222 spill stores / 512 spill loads, or 212 / 368 with UNR8=1 (**MEASURED preflight**).

### How much load gap survives compute overlap?

The cp.async split-grid gain does **not** survive: every full-grid arm is slower. The only remaining load-side upside is the LDG upper bound: nocomp minus best LDG is 12.896 µs on b32 q8 and 9.552 µs on b16 q8. Holding all other costs fixed would bound a whole-kernel win at 7.1% and 9.7%, respectively; these are **ESTIMATED ceilings, not expected candidate gains**, and no production-occupancy LDG implementation has demonstrated them. On b32 q1, best LDG is only 2.2% faster than production before integration.

## 8. Ranked designs

**Final: no candidate qualifies; hard3 remains unchanged.** No independent blocks were spent on uniformly negative screens. Yield is monotonically worse: b16 99.328/99.456/102.304/112.128 µs at 32/64/128/256 ns versus 98.656 base, and b32 183.408/185.392/191.104/208.976 µs versus 180.896 base. Yield128's b32 tail grows to 23.104 µs (**MEASURED 0461**).

Same-grid merge strategies are also neutral-to-worse (**MEASURED 0481, every arm reference-checked**):

| arm | b16 q8 | b32 q8 | interpretation |
|---|---:|---:|---|
| base | 97.520 µs | 180.592 µs | — |
| base2 (A/A) | 97.952 µs | 181.424 µs | A/A is +0.44% / +0.46% |
| nc2 | 97.808 µs | 181.312 µs | no win beyond A/A |
| nc4 | 97.520 µs | 181.440 µs | no win beyond A/A |
| last CTA, nc1 | 98.752 µs | 181.952 µs | slower |
| last CTA, nc2 | 101.840 µs | 185.472 µs | slower |
| last CTA, nc4 | 105.952 µs | 188.656 µs | strongly slower |

Per-shape outcomes and remaining research ceilings. “No robust win” means no adopted gain, not proof that every small screen delta is exactly zero. Ceiling columns are non-additive **ESTIMATES**, not candidate predictions:

| scored shape | best measured alternative | merge/finalize ceiling | slowest-CTA tail ceiling | LDG load-path ceiling |
|---|---|---:|---:|---:|
| verify 16 full (b16 q8) | no robust win | 8.3% | 8.2% | 9.7% |
| verify 32 full (b32 q8) | no robust win | 4.6% | 5.5% | 7.1% |
| decode 16 full (b16 q1) | grid alternatives lose | — | — | 4.6% |
| decode 32 full (b32 q1) | grid alternatives lose | — | — | 2.2% |

Ranked by research value, expected gain, risk, and effort:

1. **Keep hard3 / no production change — 0% measured gain, low risk, zero effort.** Every cheap mechanism that reaches beyond baseline in isolation either loses in the full kernel or is neutral within A/A.
2. **A materially different scheduler/merge design — ESTIMATED ceilings of 4.6–8.3% on verify, high risk/effort.** This is the only remaining large structural target. Dynamic chunks spill, yielding loses, last-CTA finalization loses, and SEGK has no robust win, so a new mechanism is required rather than another knob sweep.
3. **Production-feasible split-grid LDG — ESTIMATED ceilings 9.7% / 7.1% on verify 16/32 and 4.6% / 2.2% on decode 16/32, very high risk/effort.** It is the only real-pattern arm reaching 4.05 TB/s, but no production-occupancy LDG→shared implementation or merge-cost validation exists. These are not expected realized gains.
4. **Q/prologue specialization — ESTIMATED small, medium risk/effort.** Actual Q staging is only 0.768 µs on b32; partition and segment-list construction total 2.688 µs. Q loading is not a large lever, and page-index prefetch is already refuted.
5. **Five stages, larger grids, TMA row gathers, dynamic spilling builds, and yield — rejected, no expected gain.** Five stages fits at 115,712 B/CTA but is flat; the others lose or are unavailable on sm_90a.

Any future adoption still requires full correctness, changing-input replay soak, sanitizers, and independent paired A/B blocks. Microbenchmark throughput alone is not a production speedup.

## 9. Reproduction and raw evidence

```sh
OKC_MEM=11G OKC_NOLOCK=1 dev/gpurun .venv/bin/python \
  dev/tools/preflight.py problems/attention_decode/loadpath/bench.py --jobs 1
bash dev/tools/localwarm.sh problems/attention_decode/loadpath/warm.py \
  problems/attention_decode/loadpath/bench.py
bash h200/devbox_ensure.sh
bash h200/remote_dev.sh sync --host okc-h200p problems/attention_decode/loadpath
bash h200/remote_dev.sh queue --host okc-h200p --timeout 900 --label loadpath -- \
  python3 problems/attention_decode/loadpath/run.py --block 0 --production
```

Jobs: **0400-loadpath_screen**, **0404-loadpath_blocks**, **0405-loadpath_ncu**, **0418-loadpath_ldg_linear**, **0422-loadpath_occ**, **0438-loadpath_deep2**, **0447-loadpath_assign**, **0461-loadpath_yield**, **0481-loadpath_merge2**. Raw timing, NCU, layout, and per-CTA profile files are under `problems/attention_decode/loadpath/results/`; see `summary.md`, `ncu_summary.json`, `deep_summary.json`, `deep_profile0_profile.json`, `yield_block0.json`, and `merge_block0.json`. The 0432/0463 entries were harness failures corrected before the successful 0438/0481 measurements.
