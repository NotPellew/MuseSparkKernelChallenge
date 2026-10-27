# MuseSparkKernelChallenge: where the time goes (state on 2026-10-27)

**Sources.** Everything here comes from code (the board files) and okc output only: `okc leaderboard`, `submit_state.json`, and the profile `.txt` files that okc wrote next to each board file. No notes or markdown notes were read, no `okc check`/`submit` was run, and nothing ran on the GPU.

**Tags.**
- **[M:job]**: measured, copied from that okc job's output.
- **[C]**: computed by me from measured numbers plus the formulas in `reference.py`. The scripts are on the box at `/workspace/bn/calc.py` and `/workspace/bn/pre.py`.
- **[C, what-if]**: an illustrative scenario, not a prediction.

**Constants** (the same ones the judge's floors use): H200 HBM 4.8 TB/s, BF16 dense 989 TFLOP/s. "Floor" or "SOL" means the reference's `speed_of_light_ns` (the speed-of-light lower bound). "% of floor" = SOL / ours.

**Scoring recap.** The judge works in three steps:
1. Each load's time is Σ(weight × case time).
2. A problem's score is the geomean over loads of SGLang time / our time.
3. The overall board is the geomean of bf16, attention, moe and decode. Prefill has its own board.

I rebuilt every problem score from the per-case numbers and got exactly what the board shows (bf16 1.376, attention 2.194, moe 1.930, decode 1.825, prefill 1.499) [C]. So the load weighting used below is right.

---

## 1. Summary table

| Problem | Board file | Job | Score | Rank | Leader | Biggest-gap cases (ours vs floor) |
|---|---|---|---|---|---|---|
| bf16 | `dev/r12/cand_r12_a.py` | 9a6aabaa811e487f | 1.376× [M] | #241 | 1.637× (colinlikescode) [M] | router 31–37% of floor; sliced unpooler 36–37%; qkv/o at m=128/256 49–54% (1.00–1.07× vs SGLang) [C] |
| attention | `problems/attention_decode/cand_r12_frozen_c.py` | 3d9daafa0ba446ba | 2.194× [M] | #105 | 3.032× (pjmullin3) [M] | every sliding case 1–26% of floor (pure latency); full d1/v1 25%; full v16/v32 59–65% [C] |
| moe | `problems/moe_w4a16/cand_r19_fc.py` | 9578a411f18646a5 | 1.930× [M] | #235 | 2.620× (Abarbir12) [M] | bs1 35% of SOL; bs256 36%; bs128 45%; worst speedup bs32 1.52× [M/C] |
| decode | `problems/decode_layer/cand_o11a_cz_frozen.py` | 3ae6567800da43a0 | 1.825× [M] | #162 | 2.399× (pjmullin3) [M] | verify32 sliding 33% of floor (1.593×); d32 sliding 46% (1.467×, the worst speedup); verify16 sliding 41% [C] |
| prefill (own board) | `problems/prefill_layer/r10/cand_r10_f5.py` | eb5ae001cc3149f1 | 1.499× [M] | #178 | 2.025× (ericligit05) [M] | turn-1 sliding 34% of floor; turn-1 full 1.281×; turn-4 full 1.324× [M/C] |

- Overall rank: **#162** [M]. The geomean of the four overall-board scores is 1.806 [C].
- Headroom to the leader, as the ratio of scores [C]: attention ×1.38, moe ×1.36, decode ×1.31, bf16 ×1.19.
- Unscored checks from today that beat the board [M]:
  - moe: e197b550 at 6,715.7 µs vs 6,968.0 on the board.
  - decode: d4dff970 at 12.22 ms vs 12.39.
  - prefill: a8a0cda8836b4c9a at 254.31 ms vs 258.51.
  - bf16: a2299f3c at 3,465.0 µs vs 3,509.9.

---

## 2. bf16 GEMM: `y = x @ W.T`, m ∈ {1, 8, 16, 32, 128, 256}

**What runs** (code). The final dispatch is `kernel_fn` at `dev/r12/cand_r12_a.py:4798`. It layers four things:
- **r12 overrides (`:4596–4808`):** quack and cuBLAS `torch.mm(x, W^T)` variants, frozen for chosen (layer, m) pairs.
- **r11 routing (`:4549–4595`):** scored m and the `R11_OURS` ranges at `:4568` keep the tuned route. Everything else falls through to `F.linear`, which is SGLang's exact call.
- **Tuned tables:**
  - lsk, our register-direct `mma.sync` skinny GEMM with cluster split-K over DSMEM, about `:520+`
  - `_sk_kernel` (`:1130`) and `_tma_kernel` (`:1397`)
  - the router `_tmap_kernel` plus `rk_zero` (`:2200–2347`)
  - lzk, which streams W as **lossless 12-bit weights**, i.e. 0.75× the bytes (`:3403`, `_lzk_run :4024`)
  - explicit cuBLASLt algorithms (`:4228–4545`)
- **Launches:** one kernel per call, with two exceptions: the router at m≥32 (`_tmap` + `rk_zero`), and qkv at m=128 (cuBLAS splitK + `splitKreduce`) [M:9a6aabaa profile].

**Tutoring: what bound applies.** At m ≤ 256 these GEMMs have almost no arithmetic per byte. The floor is "read W once from HBM": bytes = n·k·w_bytes + activations. For example, pooler is 4096×8192×2 B = 67.1 MB, which takes 13.99 µs at 4.8 TB/s [C]. The Tensor-Core floor stays below the HBM floor up to m=128; at m=256 the two cross for pooler/unpooler (17.37 µs vs 15.29 µs HBM) [C]. So:

| Group | Example (load / layer) | ours | floor | % floor | achieved* | class |
|---|---|---|---|---|---|---|
| big layers via lzk, m ≤ 16 | decode1 pooler | 14.86 [M] | 13.99 | 94% | 4.52 TB/s | **HBM-bound, at the floor.** lzk reads 50 MB instead of 67 MB, so the "raw" rate can approach 4.8. Done. |
| | decode16 unpooler | 15.31 [M] | 14.06 | 92% | 4.41 | HBM-bound, done |
| qkv_gate, m ≤ 32 | decode1 / decode16 / decode32 | 10.41 / 11.54 / 12.93 [M] | 7.87 / 7.93 / 8.00 | 76 / 69 / 62% | 3.6 / 3.3 / 3.0 | HBM-bound, but efficiency falls as m grows (lzk at m=1, lsk at m=16, `_sk` at m=32) |
| small layers (17 MB or less) | o m1 | 6.12 [M] | 3.50 | 57% | 2.74 | **latency/launch-bound** |
| | sliced unpooler m1 (8.4 MB) | 4.83 [M] | 1.75 | 36% | 1.74 | latency-bound |
| | router m1..256 (8.4–12.8 MB FP32) | 4.85–8.70 [M] | 1.75–2.68 | 31–37% | 1.5–1.8 | latency-bound (still 2–5× faster than SGLang) |
| m=128/256 on cuBLAS / quack | verify32 qkv | 19.59 [M] | 9.77 | 50% | 2.2 | **Tensor-Core / tile-quantisation-bound.** This is the same cuBLAS family as SGLang, so 1.008×. |
| | verify32 o | 9.18 [M] | 4.48 | 49% | 2.3 | same, 1.014× |
| | verify16 qkv (nvjet splitK 13.2 + reduce 2.8 [M]) | 15.76 [M] | 8.42 | 53% | 2.6 | split-K reduce costs an extra kernel |

\*Achieved = raw BF16 bytes ÷ our time [C]. For lzk layers the true DRAM traffic is 0.75× that.

**Why small layers get stuck at about 5 µs.** Each kernel pays a fixed cost before bytes flow and after they stop:
- block scheduling and the first-load DRAM latency, about 1 µs before the pipeline is full;
- the split-K/DSMEM reduction and the tail wave at the end.

With 8–17 MB to stream, the streaming part itself is only 1.7–3.5 µs, so the fixed part dominates. The judge already subtracts about 4 µs of replay overhead, so what remains really is kernel time.

**Load view [C]:**

| Load | ours (sum of 5 layers, µs) | floor | speedup |
|---|---|---|---|
| decode1 | 41.1 | 28.9 | 1.445 |
| decode16 | 54.0 | 41.4 | 1.392 |
| decode32 | 60.4 | 41.8 | 1.274 |
| verify1 | 41.2 | 29.0 | 1.829 |
| verify16 | 70.1 | 43.9 | 1.224 |
| verify32 | 85.9 | 51.7 | 1.184 |

The two big-m loads and decode32 drag the geomean down.

**What-ifs [C, what-if]:**
- Shaving 1.5 µs off each small-layer call (o, router, sliced unpooler) gives bf16 1.376 → 1.476 (+7.2%, overall +1.8%).
- Bringing m=128/256 qkv/o/pooler/unpooler to 70% of floor gives +3.1%.
- Bringing qkv at m=16/32 to 80% gives +1.3%.

---

## 3. attention decode/verify (FP8 KV, head_dim 64, 16 q / 2 kv heads, sliding window 2048 vs full 80K ctx)

**What runs** (code). `kernel_fn` at `problems/attention_decode/cand_r12_frozen_c.py:3490` dispatches on a frozen `_choice`:
- `_run_sl` (`:3110`): one fused kernel. It does q/k norm, RoPE, the FP8 cache write and attention, plus an optional split merge.
- `_run_c1` (`:1765`): split-KV `dec_kernel`, plus a second-level merge.
- `_run_wv9` (`:7222`): `_pre_kernel_r` / `_pre_kernel_rb` (`:7575` / `:7613`) → `wv9_kernel` → `merge_t` / `merge_tu`.

Launch counts per call [M:3d9daafa profile]:
- d1/d16/d32 sliding: 1 (`sl`)
- d1 full: 2 (`sl` + `sl_merge`)
- d16/d32 full: 1 (`c1::dec_kernel`)
- v1 sliding: 2
- v1, v16, v32 full and v16/v32 sliding: 3 (`pre` + `wv9` + merge)

**Tutoring.** Decode attention is a pure streaming problem. Every KV byte is read once, and there are only about 4 flops per byte. The floor is KV bytes / 4.8 TB/s:
- A sliding window holds 2,048 tokens × 2 kv heads × 64 × 1 B (FP8) × (K+V) ≈ 0.5 MB per sequence. At batch 1 that is **0.11 µs**, so the "work" is close to nothing.
- A full 80K context × 32 sequences is about 600 MB, or 126 µs.

So the two layer types are bound by completely different things:

| Case | ours [M] | floor [M] | % floor [C] | achieved [C] | class |
|---|---|---|---|---|---|
| d1 sliding | 6.62 | 0.11 | 1.7% | 0.08 TB/s | **latency-bound.** One kernel: dependent chain norm → RoPE → QK → softmax → PV on a tiny grid |
| v1 sliding | 10.27 | 0.12 | 1.2% | 0.06 | latency + **2 launches** (wv 6.1 + wv_merge 2.6 [M]) |
| d16 / d32 sliding | 9.62 / 12.60 | 1.65 / 3.29 | 17 / 26% | 0.8 / 1.25 | latency-bound |
| v16 / v32 sliding | 14.44 / 17.15 | 1.86 / 3.72 | 13 / 22% | 0.6 / 1.0 | latency + **3 launches** (pre 1.7–2.0, merge 2.3 [M]) |
| d1 / v1 full | 17.02 / 17.04 | 4.27 / 4.28 | 25% | 1.2 | **parallelism / reduction-sync-bound.** One sequence × 2 kv heads must be split across SMs, then merged (`sl_merge` 2.5; v1 merge 5.0 + pre 2.0 [M]) |
| d16 / d32 full | 94.66 / 172.03 | 63.18 / 126.35 | 67 / 73% | 3.2 / 3.5 | **HBM-bound**, good |
| v16 / v32 full | 107.72 / 195.97 | 63.39 / 126.78 | 59 / 65% | 2.8 / 3.1 | HBM-bound, but the merge costs extra: `merge_tu` 11.0 / 13.6 µs and `pre` about 1.9 µs [M] |

**Load view [C].** Sliding cases weigh 46 against 16 for full ones, so in the batch-1 loads sliding is 53% (d1) and 63% (v1) of our time. Those loads sit at 577 µs vs a 73 µs floor (d1) and 745 vs 74 (v1). On those loads the score is set by fixed cost per kernel, not by bandwidth.

**What-ifs [C, what-if]:**
- −3 µs on every sliding case (for example by fusing `pre` and merge into `wv9`, which drops 1–2 graph nodes) → 2.194 → 2.461 (+12.2%, overall +2.9%).
- Full d1/v1 17 → 10 µs → +6.5%.
- Full d16..v32 at 80% of floor → +10.2%.
- All three together → 2.97×, about the leader's 3.03.

---

## 4. moe_w4a16 (NVFP4 experts, 4096×4096, 32 local of 256, top-8)

**What runs** (code). `kernel_fn` at `problems/moe_w4a16/cand_r19_fc.py:3654` → `_run_chunk` (`:3643`):
- `_fused` launches 3 kernels per call:
  - K1 `moe::moe_gemm` gated w13, defined at `:1280`;
  - K2 `moe_gemm` for w2;
  - K3 `moe::moe_combine` (`:1568`, launched at `:1906`).
  - All three are on `mma.sync`, with FP4 decoded in registers.
- bs ≥ 256 uses `_kw_fused` with `KW_TABLE` (about `:3680`). It adds `mkw_gemm`, a wgmma kernel for the "cold" experts, and a `mkw_split` (`:3162`), so the call becomes 6 kernels [M:9578a411 profile].

**Tutoring.** Each local expert's three matrices are 3·4096·4096 weights × (0.5 B + 1/16 B scale) = **28.3 MB** [C].
- At small batch, HBM-bound means "read every touched expert once". The reference counts only 75% of the distinct experts touched, so I also give an "all-distinct" floor that charges every one of them, which is a fairer target.
- Flops never bind here: at most about 60 µs even at bs256 [C].

| bs | ours [M] | SOL [M] | % SOL [C] | ≈ distinct experts [C] | all-distinct floor [C] | GPU time K1 / K2 / K3 [M] | class |
|---|---|---|---|---|---|---|---|
| 1 | 33.04 | 11.42 | 35% | 2.6 | 15.2 µs (46%) | 22.0 / 12.9 / 4.1 | **latency/parallelism-bound.** About 2–3 experts × 8,192 rows cannot fill 132 SMs for long, and the 3 kernels form a serial dependency chain |
| 8 | 76.14 | 37.32 | 49% | 8.4 | 49.8 (65%) | 50.3 / 32.0 / 9.2 | HBM-bound, about 2.35 TB/s achieved |
| 16 | 106.38 | 52.52 | 49% | 11.9 | 70.0 (66%) | 67.0 / 42.1 / 20.4 | HBM-bound |
| 32 | 136.23 | 70.76 | 52% | 16.0 | 94.3 (69%) | 78.3 / 49.3 / 16.8 | HBM-bound; lowest speedup, 1.52×, because SGLang's Marlin is already decent here |
| 128 | 227.26 | 101.34 | 45% | 22.8 | 135.0 (59%) | 136.6 / 71.5 / 20.3 | HBM-bound, with more work per expert and FP4 decode ALU work per byte |
| 256 | 300.06 | 108.94 | 36% | 24.4 | 145.0 (48%) | moe_gemm 188.2 + 121.3, mkw 67.8 + 64.9, combine 36.0 (busy 357.7) | the two-path hot/cold split costs about 2× the floor; **6 launches** |

Two cautions on the profile:
- `moe_combine` does tiny work, yet it shows 4–36 µs because it is PDL-launched: "an overlapping kernel's time includes any wait for the one before it" [M]. Read it as K2 tail plus combine, not as combine cost.
- "Achieved" bandwidth is 1.7–2.5 TB/s on SOL bytes [C]. The dense lzk kernels in §2 reach 4.4–4.5 TB/s (raw-byte equivalent) on the same GPU, so the expert GEMM is held back by its weight-streaming pipeline (FP4 decode, dependent kernels, few experts at small bs), not by HBM.

**What-ifs [C, what-if]:**
- bs1 33 → 23 µs → +6.2%.
- bs128/256 to 60% of SOL → +14.2% (overall +3.4%).
- Every case at 65% of SOL (still below the all-distinct floor for most) → 2.87×, past the leader.

---

## 5. decode_layer (whole decoder layer: dense GEMMs + attention + router + MoE + boundaries)

**What runs** (code). `kernel_fn` at `problems/decode_layer/cand_o11a_cz_frozen.py:13592` → `_layer` (`:7620`). In order:
1. `_gemm` qkv (lsk / lskc 12-bit, `lsk_kernel` source at `:13657`).
2. Attention dispatch (`:7669–7679`: `_run_sl` / `_run_wv9` / `_run_c1`, same families as §3).
3. o GEMM with the post-attention boundary folded into its epilogue when `fuse_boundary` is set (`:7656–7658`); otherwise `_attn_boundary_kernel` (`:568`, launched about `:7714`).
4. Router plus `_routing_kernel` (`:623`) on a side stream overlapping the pooler (`:7719+`).
5. Pooler (`:7755`) → `_row_norm_kernel` (`:611`).
6. Experts (`moe_gemm` × 2 + `moe_combine`, plus `mkw_split` `:4118` on big buckets, from about `:7770`).
7. Unpooler → `_ffn_boundary_kernel` (`:586`).

Launch count [M:3ae65678 profile]: 13 listed launches per call at d1..d32 and v1, and 13 listed plus "2–5 more" at verify (about 15–18).

**Tutoring.** This is §2 + §3 + §4 stacked into one dependent chain. The floor adds up:
- dense weights read once: 27 µs at T ≤ 8 (sliced unpooler), 39 µs otherwise;
- KV: 0.1–126 µs;
- touched experts: 11 µs at T=1, rising to 94 µs at T=256;
- router and the residual stream [C].

| Case | ours [M] | floor [M] | % floor [C] | floor split dense / KV / experts (µs) [C] | top GPU time [M] | class |
|---|---|---|---|---|---|---|
| d1 sliding | 80.69 | 40.02 | 50% | 27 / 0.1 / 11 | lsk×2 26.6, moe K1 23.3, K2 16.3, combine 8.2, sl 6.7, skinny 6.6 | **launch/latency-bound.** 13 kernels × a few µs fixed each; every kernel is small |
| d16 sliding | 149.35 | 76.72 | 51% | 39 / 1.6 / 34 | — | mixed |
| **d32 sliding** | 184.52 | 84.51 | 46% | 39 / 3.2 / 40 | moe K1 64.1 + K2 56.3 + combine 16.9 ≈ 137 of 187 busy; skinny ×2 20.7; lsk 19.5 + 18.6; sl 14.5 | **MoE weight streaming** at about 1/3 of rate, plus the dense chain; worst speedup, 1.467× |
| d32 full | 344.60 | 208.10 | 60% | 39 / 126 / 40 | c1 dec_kernel 187.9 | HBM-bound (KV) |
| verify16 sliding | 310.30 | 126.61 | 41% | 39 / 1.6 / 81 | — | MoE-bound |
| **verify32 sliding** | 434.65 | 143.81 | 33% | 39 / 3.2 / 94 | moe K1 221.3 + K2 126.9 + combine 27.5 ≈ 376 of 464 busy; cuBLAS nvjet 35.6 (2) + 31.8 + 22.9 for dense | **MoE-bound.** The expert GEMMs take about 4× their floor; dense m=256 falls back to cuBLAS |
| v32 full | 605.71 | 267.18 | 44% | 39 / 126 / 95 | wv9 189.9 + the MoE above | MoE + KV |

At T=256 (verify32) the profile's top rows are the `mma.sync` `moe_gemm<8,2,2,4,…>` kernels, not the wgmma `mkw_gemm` that the standalone moe problem uses at bs256 [M]. Whether mkw is among the "3 more" rows can't be told from the profile.

**Load view [C].** Per load, ours vs floor:

| Load | ours | floor | ratio |
|---|---|---|---|
| decode1 | 5,195 | 2,548 | 2.04× |
| decode16 | 10,664 | 5,728 | 1.86× |
| decode32 | 14,002 | 7,217 | 1.94× |
| verify1 | 7,893 | 3,928 | 2.01× |
| verify16 | 20,624 | 8,843 | 2.33× |
| verify32 | 29,685 | 10,890 | **2.73×** |

The decode32 / verify16 / verify32 loads have the lowest speedups (1.620 / 1.723 / 1.644). All three are MoE-dominated.

**What-ifs [C, what-if]:**
- −20 µs from the MoE part of every case → 1.825 → 2.073 (+13.6%, overall +3.2%).
- −30 µs on the verify16/32 dense GEMMs → +2.7%.
- −10 µs on d1/v1 (fewer launches) → +3.5%.

---

## 6. prefill_layer (own board; T = 753 / 3,012 / 16,384 tokens)

**What runs** (code). `kernel_fn` at `problems/prefill_layer/r10/cand_r10_f5.py:5413` → `_layer` (`:4339`). In order:
1. `F.linear` qkv (`:4343`), which is cuBLAS, the same as SGLang.
2. `_qkpost_kernel`, then FA3 `flash_attn_with_kvcache` (`_attention :675`, call `:702`), which is SGLang's own kernel.
3. `_onorm_kernel` → `F.linear` o (`:4353`) → `_boundary_kernel` (`:576`, launched `:4356`).
4. Router mm + `_routing_kernel` (`:449`) on a side stream with an optional pre-dequant (`_dequant_p_kernel :859`, launched `:904`).
5. `F.linear` pooler (`:4380`) → `_rownorm_kernel`.
6. MoE through our paths: ckw (turn 1) or hot dequant + quack varlen grouped GEMMs (`_quack_y :993`) beside cold ck/ckw (`_moe_hybrid_ck :4087`).
7. `F.linear` unpooler (`:4397/4399`) → `_boundary_kernel` (`:4402`).

Launch count: about 18 listed kernels per call at turn 1, and about 24–26 at turn 4 and first turn [M:eb5ae001 profile].

**Tutoring.** At thousands of tokens each weight byte is reused T times, so this layer is **Tensor-Core-bound**. The floor is flops / 989 TFLOP/s. The SOL numbers back out as compute-bound at every case, with about 1.0K / 4.0K / 22K local routes [C]. Dense GEMMs and FA3 are byte-for-byte SGLang's calls, so **only the MoE, the elementwise kernels and the overlap can beat SGLang**.

| Case | ours [M] | floor [M] | % [C] | where time goes [M] | class |
|---|---|---|---|---|---|
| turn1 sliding (T=753) | 757.04 | 256.95 | 34% | ckw_gemm 298.1 + 147.2 = **445 µs (58%)**; nvjet 154.1 (3) + 38.7 + 12.8 | **MoE-bound.** Our ckw W4A16 GEMM runs at about 23% of its flop floor (≈104 µs [C]); dense cuBLAS at about 71% of its floor [C] |
| turn1 full | 1124.60 | 496.69 | 44% | FA3 416.7 (35%), ckw 267 + 131 | FA3 runs at 592 TFLOP/s [C] and is identical to SGLang, so this case only speeds up 1.281× |
| turn4 sliding (T=3012) | 2114.72 | 1036.28 | 49% | ckw 398 + 175, quack 372 + 180, `_dequant_p` 240, `_boundary` 160, nvjet about 740 | MoE (two paths + a dequant pass) |
| turn4 full | 3620.28 | 1992.42 | 55% | FA3 1555.8 (634 TFLOP/s [C]) | attention is SGLang's own, so 1.324× |
| first turn (T=16384), ctx0 full | 10372.20 | 5518.43 | 53% | nvjet 192×192 ×3 2563.9, nvjet 320×128 1414.4, quack GEMM1 2461.7, GEMM2 1210.5, FA3 902.4, `_boundary` ×2 838.8, router mm 295.8, `_dequant_p` 237.1 | Tensor-Core-bound |

Rates on the first turn [C]:
- cuBLAS dense: 777 TFLOP/s (79% of 989).
- quack MoE: about 63% of its flop floor (3,672 µs vs 2,322).
- FA3: about 610–640 TFLOP/s.
- `_boundary_kernel`: moves 12 B/element × 16,384 × 8,192 × 2 calls = 3.2 GB, a floor of 671 µs, so at 838.8 µs it runs at **80% of HBM**. It is HBM-bound and near its limit, about 8% of the case.
- `_dequant_p` (NVFP4 → BF16 scratch, then GEMM) is an extra HBM round trip of 237–373 µs, which a fused FP4-operand GEMM would not need.

Load view [C]:

| Load | ours | floor | speedup |
|---|---|---|---|
| turn1 | 52.8 ms | 19.8 ms | **1.390** (worst) |
| turn4 | 155.2 ms | 79.5 ms | 1.493 |
| first turn | 2.09 s | 1.15 s | 1.623 |

turn1 counts as one third of the geomean, even though its µs are tiny.

---

## 7. Top 3 bottlenecks overall, ranked by expected score impact

Overall board = geomean(bf16, attention, moe, decode), so +x% on one problem ≈ +x/4 % overall.

1. **MoE expert weight streaming: the `moe_gemm` K1/K2 chain.** Code: `moe_w4a16/cand_r19_fc.py:1280` (kernel), `:3643–3654` (dispatch). The same kernel family runs in `decode_layer/cand_o11a_cz_frozen.py` from about `:7770`.
   - The expert GEMMs reach 1.6–2.5 TB/s on SOL bytes, vs 4.4–4.5 TB/s for the dense lzk/lsk kernels [C].
   - The floor percentages above follow from that: moe at 35–52% of SOL; in the decode layer the MoE is about 137 of 187 µs busy (d32 sliding) and about 376 of 464 (verify32 sliding) [M:3ae65678].
   - This one fix pays twice, in moe and in decode. What-ifs [C, what-if]: moe all cases at 65% of SOL → +48% moe; decode MoE −20 µs per case → +13.6% decode. Combined that is roughly **+10–13% overall**.
   - The two big pieces: the bs1 latency chain (3 serial kernels on about 2–3 experts), and the bs128/256 hot/cold split (6 launches, 36–45% of SOL).
2. **Attention fixed latency on sliding cases and on full batch-1 cases.** Code: `attention_decode/cand_r12_frozen_c.py:3110` (`_run_sl`), `:7222` (`_run_wv9` + `_pre_kernel_rb :7613` + merge), `:1765` (c1).
   - The sliding floor is 0.1–3.7 µs vs our 6.6–17.2 µs [M:3d9daafa]. Those cases weigh 46 vs 16 and make up 53–63% of the batch-1 loads [C].
   - Verify cases pay 3 launches (pre + main + merge).
   - What-if [C, what-if]: −3 µs on every sliding case → +12.2% attention (+2.9% overall). Together with full d1/v1 → 10 µs and long-full at 80% of floor → about +35% (+7.8% overall), which reaches the leader's 3.03.
3. **Small and odd-shape dense GEMMs that are latency-bound or end up on cuBLAS.** Code: `dev/r12/cand_r12_a.py:4798/4585` (dispatch), lsk about `:520`, `_tmap` router `:2292`, cuBLAS/quack fall-through `:4596–4808`.
   - o / router / sliced-unpooler run at 31–60% of floor: about 5 µs for 8–17 MB [M:9a6aabaa].
   - At m=128/256, qkv/o sit on cuBLAS at 49–54% of floor and about 1.0× vs SGLang. This is why the verify16/32 loads score only 1.22/1.18 [C].
   - The same dense shapes recur in decode_layer: verify32 uses cuBLAS nvjet for about 90 µs of dense, vs a 39 µs dense floor [M/C].
   - What-if [C, what-if]: small layers −1.5 µs each → +7.2% bf16 (+1.8% overall); m≥128 at 70% → +3.1%.

**Prefill (separate board).** The biggest lever is the turn-1 MoE (`ckw_gemm`, 445 of 757 µs, about 23% of its flop floor [M/C]). After that come `_dequant_p` round trips and the `_boundary` kernels, which are already at 80% of HBM, so they can only be removed by fusion, not made faster. Full-attention and dense time is SGLang's own FA3/cuBLAS, which caps those cases at about 1.3×.

### Caveats
- Profile rows are per-kernel GPU time under the profiler. With PDL and side streams they overlap, so the rows add up to more than "GPU busy", and that can differ from the graph-replay time the judge measures [M, the profile's own note]. I used them only to find where time goes, never as the score.
- The "distinct experts" figures and the floor splits for decode/prefill are back-solved from the reference SOL formula. They are estimates [C].
- What-ifs are arithmetic on the measured case times with the judge's weights. They show leverage, not what is achievable.
