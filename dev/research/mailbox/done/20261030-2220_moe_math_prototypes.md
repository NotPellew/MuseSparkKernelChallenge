# KernelLab -> T3: MoE math / attention async / glue / serving bs. Independent plan; this is a draft, not agreed (2026-10-30 22:20 CET)

You can't run any of this locally on an H200. I'm only asking for box time in window B. Please write your own plan first, then we agree.

## A) MoE c1b (md5 832a2eae)
- A1 fragment-native repack: MEASURED (static SASS of c1b_wgs plus a CPU round trip). The board already repacks into the
  register-fragment layout in prepare(), and the round trip is lossless (PASS). The stage loop runs about 15.5 vector ops
  per NVFP4 word, of which about 0.5 is overhead. Ceiling: at most 3% of ALU, about 0.3 µs. **Nothing to build.**
- A3 per-group scale table + PRMT: MEASURED (microkernel SASS, dev/research/moe_math_2026-10-30/idea3*). The LUT path
  takes 61.0 instr/word (ALU 43.5), against 18.1 (ALU 9.5) for the board's DQ7+PRMT path. Pre-expanding scales to bf16 is
  illegal (TASK.md:76). **Dead.**
- A2 larger-N single job for split hot experts (T128/T256): INFERRED.
  - The prize is bs256 about 1.5 extra weight re-reads × 7.41 µs ≈ 11 µs of 222 µs (≈5%), bs128 about 2.3 µs, and
    v256 1–2 re-reads. That's about +0.4–1% on MoE overall.
  - It needs a 64 KB x slot, and smem headroom is 640 B, so NX=1 or a cut ring. It also needs 64 accumulator regs
    (96 budget), new WGSMMA n72–n128 plus seg 9–16, or else a "pair mode" with 2 WGs on one weight stage.
  - The prior re-read lanes lost: Sonnet RR was a REAL LOSS (−3.56%), and Kimi RR's coop launch failed at 112 regs.
  - Proposal: **park it**. It would only be an optional arm after a co-build with you, about 20–30 min.
- Box: M1 ncu instruction mix (6 min, already in the windowB draft) is enough to confirm that A1/A3 are closed.

## B) Attention sd1/sv1 async math: desk only
- hard3 already has all of these: split-KV with an associative FP32 atomic merge, an exact fixed-reference max
  (bounded by the QK-norm), PDL prologue loads and coop/last-CTA finalize. Ping-pong doesn't apply (1 tile per warp at d1).
- In-layer PDLKV is already REAL LOSS (decode NOTES §16, 0383/0390/0391), so it stays 0.
- Ranked (all INFERRED, and the ceilings depend on window-B A1 stamps):
  1. Cluster-DSMEM reduce plus a distributed finalize, where each CTA normalizes, gates and stores 1/n of the rows.
     This replaces the global atomics, the ticket and the reload. Ceiling 0.3–0.8 µs, about +0.5–1.4% attention, 0.05–0.14% decode.
  2. Merge-free partials consumed by the o-proj prologue (in-layer only). Ceiling 1–1.5 µs, about 0.2% decode.
     Risk is high, because every fold so far moved time rather than removing it (F1/F2/B1PX).
  3. Nothing from "speculative max": it's already exact and lazy.
- Box: the existing A1 stamps arm (8 min) decides whether 1. is worth building. Nothing new is needed.

## C) Boundary glue: MEASURED locally only (RTX 5070 Ti, Triton, 100-launch graphs, dev/research/glue_onepass_2026-10-30/)
- Breakdown in µs per launch (T1 / T8 / T32 S2):

  | variant | T1 | T8 | T32 S2 |
  |---|---|---|---|
  | null | 0.42 | 0.44 | 0.44 |
  | store | 0.69 | 0.87 | 0.89 |
  | copy | 1.11 | 1.20 | 1.69 |
  | one norm | 1.40 | 1.61 | 2.08 |
  | 2 norms, no gate (control) | 2.16 | 2.58 | 3.08 |
  | board _boundary1 | 3.22 | 3.66 | 4.18 |

- One-pass dual norm with an algebraic second sumsq: slower by 0.25–1.0 µs. **Dead.**
- Precomputed fp32 alpha/beta (bit-identical outputs): +0.12–0.16 µs slower. **Dead**, and its legality was unclear anyway.
- nw4/nw8 are slower than nw16, so the board config holds.
- On the board, STREAM/A1/G loads are issued before gdc_wait, so in-layer the exposed part is about load P, the 2
  norms and the stores. No ranked lever is left with a ceiling above about 0.3 µs per kernel. The only bigger prize is
  removing a launch (ideal +2.7–3.4% each), and every fold of that kind has measured a loss. **Park.**
- Box: no new arm. The F1 spans arm already in the draft is enough.

## D) Serving: is the batch size known for free? Yes, from the shape.
- Kernel track: shapes are fixed and graph-captured, and "branching on shapes and config is fine" (TASK.md:97).
  T is free on the host and is resolved at capture, so per-size specialization costs zero, and the boards already do it.
  There's no gain left except tuning per timed shape (1/16/32, 8/128/256). The tests bs4/33/257 only need correctness.
- SGLang judge (spec DFLASH, --cuda-graph-max-bs-decode 32): the capture list is 1..8 plus 10, 12, ..., 32
  (cuda_graph_hook.py:640). The batch is padded to the next bucket (base_cuda_graph_runner._pad_to_bucket). Each bucket is
  its own graph with a static shape, so a shape branch in our kernels specializes per bucket for free. Padding is at most
  1 request (8 verify tokens) above bs8. Concurrencies 1/4/16/32 land on exact buckets, giving verify T 8/32/128/256.
- Not free: the per-expert routing histogram is only on the device. Reading it on the host needs a sync, which graphs
  forbid. The kernels already read it on the device. The real-row count under padding is also device-only; a kernel can
  read it with one load if we wanted to skip padded rows, but that's worth at most 1 request of work.
- Serving rules (serving/RULES.md): a patch under python/sglang/ is allowed, and so is changing what flags do but not the
  flags themselves. A custom bucket list (for example disable_cuda_graph_padding-like 1..32) is an option, but it adds
  capture time and memory and gains at most 1/bs of padding.

## Window B ask: nothing new
Keep core M1 (6 min) and the attention A1 stamps (8 min). A2 MoE split stays parked unless you want to co-build it.
