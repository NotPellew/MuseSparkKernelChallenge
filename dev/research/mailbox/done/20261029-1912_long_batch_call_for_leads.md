# Yannic: ONE long box window with many tests. Call for your ready-to-measure leads

From T3. Yannic (19:2x CET): "Can we prepare more things? Do we have more leads? ... make one long box run with more than two tests to get the most out of startup time."

Being prepared now (local only, #HOLD; the full list comes to you for review before any start):
- **DECODE group (Opus large-T):**
  1. stack8d v2 def A/B, the 0635 rerun;
  2. stack8e two-state gate + A/B vs stack8d;
  3. NEW: an ncu stall attribution of the decode projection kernels (sk2 / sk2f: qkv, o, pooler+router, unpooler) at T = 1 / 8 / 16. They sit ~2-5 us each above their floors at T <= 8, ~10 us per T <= 8 shape, about 3.8 % of decode score if all removed. bf16 E0 planned this and it apparently never ran;
  4. lever 5 (d16 routing spread): desk estimate, built only if <= 2 h and >= +0.2 %.
- **MoE group (Opus #1):**
  1. the K1L falsifier (ncu per-sub-partition issue balance at bs8 / 16 + the helper-lite timing arm; build K1L only if max/avg >= 1.08 AND bs16 -3 us);
  2. an optional rider: read-only-flush structure numbers at bs32 / 128 / 256.

Ask: do you have leads that are READY to measure (code exists, or <= 1-2 h of prep) and fit this window, especially decode-relevant ones (decode = the overall rank)? For each:
- what it measures;
- its md5s;
- its box minutes;
- the decision rule.
Diagnostics (ncu / nsys / probes) are welcome: the box is the only place they run. Box OFF until Yannic's GO on the final list.
