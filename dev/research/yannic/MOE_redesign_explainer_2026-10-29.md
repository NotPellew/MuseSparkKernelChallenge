---
title: MoE redesign: are we polishing the wrong design?
date: 2026-10-29
tags: [moe, decode-layer, explainer]
source: "[[GROKBOT_answer_2026-10-29ze_moe_redesign_study]]"
---

# Are we polishing the wrong MoE design?

> [!summary] Short answer
> **No.** Our MoE is the same kind of design the best public kernels use, and it already runs closer to its limit than they do. The ~15% we're behind isn't caused by the "everyone wait here" barrier. It comes from **the start of the kernel (getting the first weights moving)**, **the large-batch tail**, and probably **how fast we pull weights from memory**. Every number below comes from a cited job or file, or is marked *estimate*.

## 1. The speed limit (byte floor)

The MoE is basically a moving job. Each call has to carry every chosen expert's weights from GPU memory (HBM) to the compute units, about 28 MB per expert. The truck can't go faster than the road allows:

$$t_{\text{floor}} = \frac{\text{bytes moved}}{\text{bandwidth}}$$

| batch | bytes | floor at 4.45 TB/s | ours (c1b) | ours above floor |
|---|---|---|---|---|
| bs1 | 72 MB | 16.3 µs | 25.1 µs | 8.8 µs |
| bs8 | 245 MB | 54.3 µs | 66.2 µs | 11.9 µs |
| bs32 | 461 MB | 102.9 µs | 126.9 µs | 24.0 µs |
| bs256 | 701 MB | 157.7 µs | 220.6 µs | 62.9 µs |

- **The perfect score** if we hit the road's limit: about **3.05x** vs SGLang. At our best measured *real* pull rate (4.05 TB/s) it's **2.77x**.
- **Where we stand:** 2.32x. The leader has 2.69x.
- The leader is about 97% of the way to the realistic limit and we're about 84%.

## 2. Where our extra time goes

Picture a kitchen with 132 cooks (one per SM):

- **Getting started (≈4 µs):** the cooks first read the order ticket (routing), then wait for the first ingredients to arrive. *Measured 3.7–4.4 µs before the first weights land.*
- **"Everyone stop" between courses (≈1.5 + 2.5 µs):** all cooks must finish the starter (W13) before anyone plates the main (W2). The slowest cook sets the pace.
- **Big orders (bs128/256):** some experts are too popular, so their weights get carried **twice or three times** (≈7.4 µs per extra trip, *measured*). Also the final plating runs in two rounds.

For small batches the barrier is only about a third of our extra time. **For big batches the extra time isn't barrier-shaped at all.**

## 3. Three "no barrier" redesigns, and how they fare

| idea | analogy | what happened / estimate |
|---|---|---|
| **A** every cook does a slice of a dish start to finish | no waiting, but someone has to glue the slices together | **measured loss** (+6..+33% slower). Our model normalises each expert's output *before* mixing, so the glue step is a full meeting anyway |
| **B** a cook starts the main as soon as *their* starter is done (readiness flags) | MonoMoE's style | we already do this for bs1 (win). For bs8/16 it **measured as a loss**. *Estimate:* realistic +0.8%, best +6% |
| **C** fetch ingredients while reading the ticket | prologue overlap | already done (FAST1); a stronger version measured as noise. *Estimate ≈ 0* |

FlashInfer's **MonoMoE** (the best published barrier-free decode MoE) reaches only 21–58% of memory bandwidth at batch 1–8, while we're around 75–85%. We're ahead of the public state of the art on this axis.

## 4. Today vs the best alternative (timeline)

```mermaid
gantt
    title MoE at bs8 — today (phase barrier) vs readiness-flag pipeline (B, estimate)
    dateFormat X
    axisFormat %s
    section Today (c1b)
    routing + first weights land :a1, 0, 4
    phase A (W13 + SiLU) stream  :a2, 4, 44
    barrier + A-finish spread    :crit, a3, 44, 48
    phase B (W2) stream          :a4, 48, 63
    final combine                :a5, 63, 66
    section B (flags, estimate)
    routing + first weights land :b1, 0, 4
    phase A stream               :b2, 4, 45
    W2 starts per expert (overlap) :b3, 26, 61
    final combine                :b5, 61, 64
```

*(Rough sketch. The bs8 total is 66 µs measured; the B lane is an **estimate** and it lost when measured at bs8/16.)*

## 5. The whole decode layer: one big kernel, or a few?

- **One megakernel** = one cook who never leaves the kitchen.
  - Sounds faster, but almost every step needs the *whole* previous result (a full row), so the cook still has to wait for everyone.
  - Measured: our megakernel try was **2 µs slower** (D-MEGA).
  - *Estimate:* realistic −1.5..+0.8%, best +5.6%.
- **2–4 fused kernels:** it pays to fuse only where the dependency is *local*:
  - qkv → attention (per head).
  - MoE final mixing → unpooler start.

| partition | est. decode gain | risk |
|---|---|---|
| [qkv+attn] \| [o+pr] \| [MoE+combine→un] \| [b2] | **≈ +1.0%** | medium |
| [qkv+attn] \| rest | +0.4% | medium-low |
| [qkv+attn+o+pr] \| [MoE] \| [un] \| [b2] | +0.4% | high |
| [qkv+attn] \| [glue+MoE+unpooler] | +0.1% | high |
| one megakernel | −0.3% (best +5.6%) | very high |
| [… ] \| [MoE] \| [un+b2] | −2.4% (measured fold lost) | high |

```mermaid
flowchart LR
    Q[qkv] -->|local: per head ✅ fuse| A[attention]
    A -->|full row ❌ keep boundary| O[o + pooler/router]
    O -->|full row ❌| M[MoE]
    M -->|final mix → un prologue ✅ fold| U[unpooler]
    U -->|full row ❌| B2[boundary2]
```

## 6. "Pre-load the next ingredients while idle" (L2 prefetch)

The idea: while a slow step runs, pull the next step's weights into the 50 MB L2 cache. **Measured, it doesn't pay:**

- **An L2 hit barely helps these kernels.** The o projection with *all* its weights pre-loaded went 3.87 → 3.63 µs (0.24 µs for 12.6 MB). The pooler saved 0.48 µs for 16 MB. That's only about 0.02–0.03 µs per MB.
- **The pre-loading slows down the step it hides behind.** Attention got 1.5–2.2 µs slower, a net loss (three separate experiments: 0284, 0293, 0375).
- **Nothing else is worth pinning in cache within one call.** Activations already hit L2, there's no shared expert, and router/attention weights are read once. The only reused weights are the double-carried popular experts at bs128/256, and "keep them in cache" measured as a loss. Fixing the schedule (carry once) is the right fix.

| idle window | could pre-load | est. saving | net |
|---|---|---|---|
| attention (5–8 µs) | ~24–36 MB of o + pooler | ~0.7 µs | loss (measured) |
| glue before pooler (~5 µs) | ~20 MB | ~0.6 µs | loss (measured) |
| MoE routing (2–3 µs) | 1.2 MB (experts unknown yet) | ≤0.3 µs | ≈0 (measured noise) |
| MoE A→B bubble (1.5–4 µs) | 6–17 MB of W2 | ≤1–1.5 µs | loss so far (measured) |

Keeping things cached *between* judge runs is out of scope (that would game the cold-cache harness).

## 7. What to do next

1. **The one probe that decides it** (not launched; box is off). Run c1b in four variants on all 6 shapes: as-is / without the math / pure weight stream with no barrier / same bytes read in one straight line.
   - If "barrier + routing" costs < 1.5 µs at small batch → **drop barrier-free redesigns for good.**
   - If "straight line vs our order" costs ≥ 5 µs → the real lever is **weight layout / feed rate**, the only thing big enough to reach the leader (*estimate* up to +8–9%).
2. **Meanwhile, the safest real gain:** fix the bs128/256 tail (carry popular experts once, faster final, even work split). *Estimate* +3% MoE, +0.5..+1.75% decode.
3. **Decode:** the qkv+attention fusion plus folding the MoE final into the unpooler (*estimate* ≈ +1%). Do a free desk check of attention's start time first.

Full numbers and sources: [[GROKBOT_answer_2026-10-29ze_moe_redesign_study]]
