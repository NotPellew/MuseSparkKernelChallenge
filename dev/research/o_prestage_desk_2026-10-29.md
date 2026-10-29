# Attention → o pre-stage: one-page desk bound

2026-10-29. Source/profile analysis only; no builds, GPU jobs, or `okc check`. Board file: `problems/decode_layer/np2rr_v2b/cand_v2bw4.py` (7e60888d).

## Verdict

**NO-GO for a build.** Pre-staging immutable weights into the o kernel's **own SMEM**, inside its existing pipeline, is materially different from the closed side-prefetch family. It still does not clear **+0.2% decode** except at the extreme optimistic estimate. A future GO needs measured in-chain evidence of **≥1.9 µs saved on every T128/T256 call**.

## Dispatch and current edge

| T | Dispatch and kernel evidence |
|---|---|
| 128 | `dense()` takes v18 at `cand_v2bw4.py:13074-13075`; `run_olayer` handles non-256 o at `:16048-16049` and claims 65–224 tokens at `:15071-15082`. Judge profile: `ol_projection<128,128,4,3,1,1,1>`, **7.2/7.0 µs** sliding/full (`cand_v2bw4.72eeacf87bc548ee.txt:144,157`). |
| 256 | The same path reaches `run_v10_tune` at `:16046-16047`, configured at `:15608`. Judge profile: `rl_early_projection<256,64,5,7,1,1,1>`, **8.6/8.8 µs** (`:171,184`). |

These are our own kernels, not cuBLASLt/nvjet or small-M sk2/lsk. Pinned cuBLASLt at `:13076-13080` is for pr, not o. The kernel-map CSV has no verify q_len=8 rows, so the v2bw4 judge profiles are decisive.

`_pdl(T)` stops at 32 (`cand_v2bw4.py:300-304`); ol/rl use plain launches (`:14986`, `:15571`). Job 0296 measured verify-32 as **16 FULL / 0 programmatic edges** (`dev/research/NEWCUDA_H200_RESULTS_2026-10-28.md:23`). Their `load(i)` currently combines W and activation X in one barrier (`:14886-14895`, `:15468-15477`), with no `griddepcontrol.wait`.

## Why this is not the closed family

- **D-PFA** prefetched o + pooler data into L2 during attention and lost **+2–6 µs on every scored shape** (`dev/kb/decode_layer.md:97`).
- **D-RF-PF2** enlarged sk2's PDL window / L2 self-prefetch and lost **0.84–4.84%**, with qkv and latency-bound glue hurt by extra DRAM traffic (`dev/kb/decode_layer.md:322`).

The proposed design instead **splits the existing ol/rl loader**: initial immutable `tw` stages go into the kernel's own SMEM before `griddepcontrol.wait`; every `tx` TMA and other activation-dependent read stays after it. It reuses the same ring and **the same weight bytes**, with no side kernel and no additional DRAM traffic. Cold-L2 does not invalidate that in-replay overlap.

Initial W footprints are ol T128: 4 stages × 16 KiB = **64 KiB**, and rl T256: 5 × 8 KiB = **40 KiB**.

**M-K3BUG constraint:** activation loads above the wait previously caused a silent Marlin fallback (`dev/kb/moe_w4a16.md:159`). Any implementation must SASS-check that no activation load sits above the wait.

## Estimated gain and score bound

The KB's o-at-T256 REVISIT gives **≤1–2 µs ESTIMATED overlap** (`dev/kb/decode_layer.md:373`); Astra gives **0.5–1.5 µs**, central 1.0 (`dev/research/ext_survey/attn_gemv_astra.md:13`). These are estimates, not measured wins, and are not additive to a separate early-trigger gain.

Using `72eeacf87bc548ee`:

- verify 16 load = 46·251.02 + 16·335.08 = **16,908.20 µs**.
- verify 32 load = 46·328.30 + 16·496.22 = **23,041.32 µs**.
- Saving `s` µs on all four calls changes decode by about `s·(62/16908.20 + 62/23041.32)/6` = **0.10596% per µs**. The other v2bw4 profile gives 0.10972%.

| Saving on every affected call | Decode gain across both profiles |
|---:|---:|
| 1.0 µs | +0.106% to +0.110% |
| 1.5 µs | +0.159% to +0.165% |
| 2.0 µs | +0.212% to +0.219% |

The required saving is **1.82–1.89 µs on every affected call**. The documented range crosses +0.2% only at its extreme end, not robustly enough to justify a build. Reconsider only with an in-chain measurement of that bound, correct activation ordering, and no nearby regression.
