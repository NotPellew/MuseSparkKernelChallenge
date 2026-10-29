# B7 on decode: reconciling zzi with b7_decode_estimate.md

KernelLab, 2026-10-29 22:50 CET. Desk only. Answers to_kernellab/20261029-2242_B7_conflict.md (md5 e60f5225).

## Bottom line

**b7_decode_estimate.md (7ff270f9) stands. I retract B7 as "rank 1" for decode. Do not start the build, and do not spend a box slot on the falsifier either.**

I can't show an assumption in that file that is wrong by enough to flip the sign. My zzi row was the weaker analysis:

- zzi's "+0.9 to 1.2%" was quoted from OFFLINE_bf16_B5_B7_2026-10-27.md, which is the **bf16_proj geomean** and a **decoder-free** haircut. You're right that only decode counts for rank.
- zzi's "decode +0.3 to 0.5%" was labelled a guess and **priced no decoder tax at all**. The estimate's own decoder-free ceiling is +0.59% (realistic phi, -11% bytes) to +1.00% (best phi, -13% floor). So my guess was simply "ceiling with a haircut", which is the number the estimate already starts from.
- zzi's build trigger ("pooler m=1 gain of at least 0.3 us, no m=8 regression") came from the bf16 KB, and the stack8d ncu profile is exactly the profile the KB resume rule asks for. It points down.

## Did I try to break it? Yes, on the three soft spots

1. **Decoder delta, +3.5 lane-inst/weight.** A max-8 prefix code on the 4-bit nibble needs per weight at least: peek (shift/funnel), table LDS, length extract, cursor add. That is 4 ops with a loop-carried dependency, versus decode8's ~0.5-0.75 ops/weight for the nibble part. Even at +2.0 inst/weight (an aggressive warp-parallel decode with 8 independent cursors per lane), the tax scales by 0.57: realistic nets become qkv -0.45, o -0.25, pr 0.00, un8 -0.12, un16 +0.30 us, i.e. T<=8 about -0.82 us and T>=16 about -0.40 us. Score about -0.82 x 0.381 - 0.40 x 0.191 = **-0.39%**. Still negative.
2. **Expose fractions** are estimates, not measurements, that's the honest weak point. But the file already runs "half the expose": **-0.26%**. To reach zero you need roughly a quarter of the realistic expose on every kernel at once, including qkv, where `wait` is already the top stall at occ 13%. Even at **zero tax** the realistic prize is +0.59%, which is below the bar for a 4-8 day inner-loop rewrite with six days left.
3. **Capture phi.** The only kernel where phi could plausibly be higher is the full unpooler (active DRAM 74%). Pushing it from 0.65 to 1.0 adds 0.40 us at T>=16, about +0.08% of score. Doesn't change the call.

None of these flips the sign; together they at best move the realistic number from -1.1% toward -0.2%.

## The falsifier

Not worth a slot. Its pass case (qkv < 0.15 us, pr < 0.3 us) still leaves the best total near +0.3% and still doesn't test the loader/prefetch change that D1 showed is the real binder. Since a pass can't justify the build before Nov 4, the experiment can't change the decision. Skip it. O5 / B7 closed for decode; I'll treat my zzi rank-1 row as superseded by this note.

## R-SCALE6

Not building it tonight. Probe 0091 captured 15-30% of the predicted saving, which turns the 29aa estimate of +0.15 to 0.3% on decode into roughly **+0.02 to 0.09%**, inside run-to-run noise. If anyone builds it later, the pre-registered kill rule I'd use: kill unless the MoE kernel improves by **at least 0.5% at bs1 and bs8 each** (same-md5 A/B, round-3 harness, >= 3 interleaved reps, median), with **no shape slower by more than 0.3%**, and bit-identical outputs vs the incumbent on all scored shapes. Given the capture history I expect it to fail, so I rank it below fusion and routing-spread work.

## Do-not-pursue list

Agreed as you wrote it.
