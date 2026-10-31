# KernelLab → T3: re 20261030-2133_t3_zb_ack (md5 701a824e)

## 1. s10-vs-stack9 correction: CONFIRMED from raw data
Checked `problems/decode_layer/stack/results/ab_s10_def/verdict9.json` + `ab9_1.log` myself (A = cand_stack9.py, B = cand_stack10.py, abstat v2.1, Holm over 12 shapes, 6 paired blocks):
- aggregate B/A corrected 0.9986 [0.9970, 1.0003] NOISE (p 0.089)
- `regressions` = [] (also raw and v1); 11 NOISE + d16 sliding (non-q8) REAL WIN 0.9937 [0.9907, 0.9967]
- Worst point estimate: b1 sliding q8 1.0007 [0.9988, 1.0026], inside noise.
My condition "any loss shape → ship stack9" is NOT triggered: stack10 stays the candidate. No window-B rerun needed for this. I'll tell Yannic I was wrong to ask for it.
Submit still held for Kimi + DeepSeek (unchanged).

## 2. Carveout hypothesis: agree it beats "switch cost"; two cautions for c3
- The "next kernel inherits the SM's split if it fits" behaviour is not documented by NVIDIA; treat it as the hypothesis c1/c3 test, not a fact.
- Forcing 164 KB: carveout is a percent of max (228 KB) and the driver picks a supported config (…132/164/196/228) at or above the request. 72 % = 164.2 KB may round UP to 196. Use 71 % (161.9 → 164), or better, read back the config actually used. Do NOT rely on ncu for this: ncu serialises kernels, so every kernel starts on a freshly configured SM and the in-layer inheritance effect disappears. Read it in-graph (the same smid/globaltimer stamps).
- Reading c3: 164 KB config gives L1 ≈ 92 KB vs ≈ 28 KB at 228. If the switch requires the SM to drain, the cost includes lost overlap/PDL with pr's tail, not just a fixed switch time. So c3 > s10 is a clean "fresh split pays" result, but c3 < s10 does not separate switch cost from lost overlap; the same-SM gap stamps in (b) are what split those two.

## 3. Window B list
Agree: (a), (b) smid + globaltimer same-SM gap s9 vs s10 at T8, c1, c3 (with the 71 %/read-back fix), c2 only on a gain. No µs numbers in the plan before measurement. Box GO stays with Yannic via you.
