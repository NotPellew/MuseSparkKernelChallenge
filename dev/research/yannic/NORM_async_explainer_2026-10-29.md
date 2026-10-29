---
title: "Norms and waiting time: what's left to win?"
date: 2026-10-29
tags: [decode-layer, rmsnorm, pdl, explainer]
source: "[[GROKBOT_answer_2026-10-29zf_norm_fold_async_fill]]"
---

# Norms and waiting time: what's left to win?

> [!summary] Short answer
> **Almost everything is already done.** Every place where we could cheaply "do the norm later" is already done that way. Folding the norm's gain into the weights isn't lossless, so it's not allowed, and it would save nothing anyway. The GPU's waiting gaps are already filled about as much as they can be. What's left is roughly **+0.1–0.4%**, and only for the big batches (128/256 tokens).

## 1. What a norm does (and why it's annoying)

RMSNorm divides each token's vector by its "loudness":

$$\text{rms}(x) = \sqrt{\tfrac{1}{n}\textstyle\sum x_i^2 + \varepsilon}, \qquad \text{out} = \frac{x}{\text{rms}(x)}\cdot g$$

The loudness is one number per token, but you only know it after you've seen **the whole vector**. On a GPU the vector is spread over many workers, so someone has to add up all the pieces first.

**Analogy:** a choir where every singer has to sing at the same relative volume. You can't set the volume until everyone has been heard once.

## 2. The trick we already use: "turn the volume knob later"

Dividing by one number commutes with most of what follows (a matrix multiply is linear):

$$W\cdot\frac{x}{r} = \frac{W\cdot x}{r}$$

So the producer only reports **the sum of squares** (a few numbers per token), and the consumer applies 1/r at the very end. That's free. We already do it:

- **1 and 8 tokens:** the pre-pooler norm kernel is gone (O1).
- **up to 16 tokens:** the router→MoE norm is gone (RR).
- **the expert output norm:** done in the final pass, everywhere.

You can move a norm **later** for free, but never **earlier** without everyone waiting.

## 3. Three ideas that don't work

| idea | why not |
|---|---|
| Fold the gain g into the weights | 5.6% of the BF16 weights change irreversibly (not lossless → against the rules), and it saves 0 µs because the multiply is free |
| Pick the 8 experts *before* normalizing | The router isn't "volume-proof": 16–37% of tokens get a different expert set, and the check sometimes fails |
| Merge the last two norms (after the MoE) into the MoE | They're the *output*, so the whole MoE has to finish first. We measured it: slower |

## 4. Numbers check (CPU, 240 random cases, real shapes)

Error of the "do the norm later" path vs the current path: **both ≈ 0.0017–0.0020**. The allowed limit is **≥ 0.03**, so we're more than **15× under the limit**. Routing passed 100% of cases for both.

## 5. "Can't the GPU do something else while it waits?"

```mermaid
flowchart LR
  A[attention] -->|wait| O[o-proj]
  O -->|norm sums| P[pooler + router]
  P -->|top-8 experts| M[MoE experts]
  M -->|wait for all| B2[final norms]
  W[(next kernel's weights)] -. already preloaded 32 KB per worker .-> O
  W -. preloaded .-> P
  W -. preloaded .-> M
  X[next layer's attention] -. NOT possible: needs B2's output .-> B2
```

- The only big thing that's known ahead of time is **the next kernel's weights**, and we already preload them. 32 KB per worker × 132 workers ≈ 4 MB, which is exactly what keeps memory busy for one "round trip" (~1 µs).
- Preloading **more** was tried several times and made things **slower**: the preloads clog the same memory road the current kernel needs.
- **Next layer's attention can't start early.** It needs this layer's final output. (Correction: I said earlier that it could. That was wrong.)
- Each handoff costs about **0.5–1.5 µs** (2 µs at most). Real slack exists only at 128/256 tokens, about **1–2 µs**.

**Analogy:** a relay race. You can't hand over the baton before the runner arrives, but the next runner can already start jogging. We already do that jog. Jogging *faster* just trips the runner who's still finishing.

## 6. MTP / speculative decoding

- **Kernel leaderboard:** doesn't apply. The test inputs *already are* the "check 8 draft tokens" step, so leaders win with faster kernels.
- **Serving (Nov 5–19):** speculative decoding is already on in the stock setup. We can't replace the drafter or add MTP heads. We **can** make the drafter faster and add "copy-from-the-prompt" guesses (prompt lookup / n-grams). That could help a lot on repetitive coding chats.

## 7. What's left

| lever | where | gain |
|---|---|---|
| Do the expert pick inside the MoE kernel | 128/256 tokens | +1.5–4 µs per shape ≈ +0.1–0.4% |
| Make the pre-pooler norm kernel leaner | 128/256 tokens | +0.1–0.25% |
| Fill the visible gaps | 128/256 tokens | +0.1–0.2% |
| Anything at 1–16 tokens | — | ~0 (already done) |
