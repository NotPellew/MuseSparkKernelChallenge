# Serving headroom round: T3 merge (2026-11-13, 23:30 UTC)

Inputs, sealed in `SEALS.md`:
- `opus/HEADROOM.md` 975bafa4 (Opus 5.5 max; blind);
- `sol/HEADROOM.md` d9c82750 (Sol 6.1 ultra; one line of `t3/PRIORS.md` seen through a search, the file was not opened);
- `t3/PRIORS.md` 9d68b7f5;
- KernelLab: no answer (the notify failed with rc 1, and there has been no mailbox activity since 11-01).

Opus and Sol never saw each other's work.

## Agreed by both (CONFIRMED = both analysts plus T3's own check of the decisive fact)

1. **The metric counts every context token, cached ones included.**
   - So `tok_s_per_gpu` measures per-turn wall time. The score is the geometric mean of four frontier ratios, each taken at stock's per-user speed.
   - DERIVED: about 1.04 M counted tokens per conversation reproduces c1 7,279 tok/s/GPU within 1.6 % (both analysts). Opus's log-log frontier interpolation reproduces all four judge ratios within 1 %.
   - Consequence: a 1 % wall cut is worth 1.33 % at c1 and 1.00 % at c32 (Opus's exponents, DERIVED).
2. **v2d runs its WGS kernel for every token count on an admitted layer, in 384-token chunks.**
   - T3 checked this: `serving/m0e_v2d_20261113/patch.diff:2441-2468`, the `for m0 in range(0, m, CHUNK_TOKENS)` loop.
   - Prefill therefore re-streams all local experts every 384 tokens, and is about as fast as stock Marlin. The MEASURED first-turn TTFT is 1.01x stock (check 392431a0).
   - T3's priors said v2d leaves prefill to stock. That was wrong about the mechanism, though right that prefill is not faster.
3. **The biggest gap is the routed MoE inside prefill at large token counts.** It is lever 1 for both analysts.
   - MEASURED earlier on the H200 prefill board (`problems/prefill_layer/NOTES.md:95,221`):
     - T = 16,384: Marlin 11.3-11.6 ms per layer, against 5.1-6.6 ms for exact NVFP4 to BF16 dequant plus a Triton BF16 grouped GEMM;
     - T = 3,012: Marlin 2.2-2.3 ms, against 1.4-3.0 ms;
     - T = 753: Marlin wins.
   - The prefill-board submission that used this path scored 1.465x (`NOTES.md:966`). That is judge evidence that the path runs and passes that board's tolerance. It is not evidence for the serving agreement gate.
4. **Nothing measures the real node's phase split.** Drafter, sampling, communication and CPU are CLAIMED by both. Every decode-side lever is worth at most about 2 % on its own (CLAIMED).
5. **The patch limit is 400 KB** (`serving_api.json` max_patch_bytes 409,600; `llms.txt:186`).
   - The brief and `dev/kb/serving.md` §2 still said 720 KB; `serving/tools/check_patch.py` already enforces 400 KB.
   - v2d is 157 KB, which leaves 252 KB.
6. **Plan shape:** one combined candidate rather than many small ones, because each check waits about 15 h in the queue. Check at users 16 (comparable with v2d's 1.119; spread 0.27 %). Make the fast-layer count visible in a log line the judge keeps.

## Disagreements (for Yannic, as options; no vote)

| # | topic | Opus | Sol | T3 reading |
|---|---|---|---|---|
| D1 | Size of lever 1 | +15 to +19 % (score 1.29-1.33). Built from the MEASURED board times and a first-turn wall share DERIVED from TTFT queueing (P1 ≈ 6 s; first turn 32 / 52 / 65 / 67 % of the wall at c1 / 4 / 16 / 32). | +9.8 % (range 4.7-15.5 %). An explicit scenario, "1 s saved per conversation slot"; Sol calls the phase split unidentifiable. | Opus's basis is stronger: measured kernels plus a closure check against the stock-vs-ours wall gap, within -8 % at c16. Both depend on one unmeasured number: v2d's prefill MoE time at T = 16,384 on the 297e54fd image. At 9 ms instead of 11.3, lever 1 drops to about +7 % (Opus). |
| D2 | Mechanism of lever 1 | Above about 2K tokens: dequant the touched experts to a BF16 scratch (expert groups, at most 0.8 GB), then BF16 grouped GEMM using our MEASURED prefill-board Triton kernels; WGS stays below. 3-5 builder-days. | Extend WGS itself: gather routes across more rows on the same packed banks, with no second layout and no big scratch. 2-3 days, 4-5 with a redesign. Speed not measured. | A real design choice. Opus's path is measured fast but adds scratch (it shrinks the KV pool; the v2c lesson) and changes rounding vs Marlin (agreement risk). Sol's keeps v2d's rounding scheme and memory, but its speed is unmeasured. **To Fable 5.2 as a design call.** |
| D3 | Second lever | L2: shard the two replicated 67 MB pooler/unpooler GEMMs by tokens across the 8 GPUs in prefill (+5.5 %). Only an 8-GPU run can test it, so stage 4 is its first real test. | Keep collective ownership unchanged in the first patch. Small stackables instead: router contraction (+0.4 %), host-free draft metadata (+1.6 %, behind a documented correctness guard), dense tactics (+1 %). | L2 is large but untestable before stage 4. Decide after v2e. |
| D4 | c1 | Only about 60 % of the op-level MoE saving reaches the c1 wall (DERIVED). Possible causes: fast-path coverage, rank skew, noise. | The fast-layer coverage is UNKNOWN. | Both say: log the fast-layer count in a line the judge's cut log keeps. Free to add to v2e. |

## Merged recommendation (needs Yannic's GO for a new round, per the pace rule)

1. **v2e = v2d + a large-M prefill MoE path + a fast-layer summary log line.**
   - Fable 5.2 picks the mechanism (D2) from these two analyses.
   - One builder (Opus), and two different-vendor reviews of the bytes (Sol plus Opus or Fable), as for v2d.
2. **One H200 start** (separate GO):
   - stages 2b and 3;
   - a prefill MoE microbenchmark on real weights at T = 753 / 3,012 / 16,384: v2d WGS loop vs stock Marlin vs v2e.

   The start only needs the decision-critical measurement (D1) to be done before a check is spent. If v2e is not at least about 1.6x faster than the WGS loop at 16,384, do not check it.
3. **Then `okc serve check --users 16`, and a scored run with Yannic's OK.**
   - Expected (CLAIMED): `at_stock_point` about 1.25-1.36, against v2d's 1.119.
   - First-turn TTFT falls, so the 2x bound gets safer.
4. **v2f** (router contraction plus anything else measured) only if time remains.
5. **Timeline:**
   - submit the last scored run by about 2026-11-19 12:00 UTC (queue about 15 h; the track closes 2026-11-20 08:00 UTC);
   - aim to have v2e checked by about Nov 16.

## Open (both)

- The real per-step split on 8 GPUs.
- The 10-14 % unattributed "rest" at c4-c32.
- Judge clocks.
- The exact frontier pairing.
- Why `SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS` is off for Muse (a possible c32 KV lever, Opus L7, about +0.9 %).
