# Request: 1-job measurement probe, split-expert weight re-reads (Yannic approved "Test it!", 07:56 Berlin)

Background: dev/research/GROKBOT_answer_2026-10-29n_moe_study_search.md §3 and line ~200.
This is a MEASUREMENT for the KB, not a reopening of the MoE lane (MoE stays frozen at c1b per 0751).
Existing box queue only; no extra rental. Please list it in your next batch as usual.

Hypothesis: when one expert gets more tokens than the job cap (64 in WGS, 8 in MID), each extra job
re-streams that expert's full 28.3 MB of weights from DRAM (c1b l.828: "a split expert re-streams its weights").
Full DRAM price per extra read = 28.3 MB / 4.05 TB/s ~ 7 µs. CPU routing sim: at bs256, 72% of calls split,
avg 1.41 extra reads (~10 µs). vj_ab default seeds (4242+bs) contain NO split experts, so we've never measured it.
Supporting hint: probe 0527 stream-only arm on judge-like bs256 = 3.87 TB/s vs 4.05 on bs32.

Probe (1 job): vj_ab A/B of c1b (832a2eae) vs itself, bs256 only, AB_SEEDS chosen with the real torch
generator on the box image: ~3 seeds with 0 extra reads vs ~3 seeds with 3 extra reads (same distinct-expert
count as far as possible, so only splits differ). Report µs per extra read (slope) with its spread.

Readout:
- ~5-7 µs per extra read -> re-reads hit DRAM; idea #1 (read a split expert once: cluster multicast or
  bigger token tile at M>=129) is worth ~+0.5 to +1.4% modeled; KB entry + candidate for later.
- <~3 µs -> L2 already absorbs them; idea #1 and the FT_T knob are dead.
Please drop the result in to_kernellab/ and I'll write it up for Yannic.
