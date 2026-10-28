# k-softmax — K-01 (narrowed) / K-17: exp2 instruction-throughput floor in a vjeux-shaped tile loop

**Hypothesis.** The decode consumer is ~83% softmax in cycles (W1). The polynomial exp2 is a *measured negative*
twice (`dev/research/ideas/SECOND_crosscut_2026-10-27.md:405`: +3/+6% slower in wv8; vjeux's own `OKC_EXPPOLY`
comment "measured slower: issue-bound"), so the end-to-end patch is not re-run. What is still open is the pure
instruction floor: how expensive is one exponential on each path on an H200, and how much of a tile the rescale
scaffolding is — that decides whether an exp-bound kernel exists at all (prefill's long shapes are reported at ~60%
of the MUFU bound, `dev/research/hypotheses_prefill_layer.md:13`) and closes K-17.

**What is measured.** A tile loop shaped like the vjeux consumer (8 scores/thread/tile, 7 `fmax`, one rescale per
tile, `fmaf(s, scale, -d)` before the exp), FP32, in registers, no DRAM traffic: identity floor, `ex2.approx.ftz`,
`__expf`, polynomial 100/25/50% on the FMA pipe, and `ex2` with a per-element rescale (K-17). The scores no longer
derive from the accumulator, so the loop has realistic ILP instead of an artificial RAW chain, and the variants are
replayed **interleaved** with variant 1 captured twice as an A/A control. The polynomial clamps at −126, not the
published −127: at exactly −127 the published expression returns NaN (`bits(p) + (j << 23)` borrows into the sign
bit), and the run asserts that no edge (−126, −126.5, −127, −130, −200, −inf) is NaN or negative. Reports
ps/element, Gexp/s, ratio to the identity floor, and accuracy vs `2**x` in float64 (1M points plus those edges).
Output: `h200/results/spec/k-softmax/softmax.{json,md}`.

**What result changes our plan.** If a mix (poly 25/50%) beats plain `ex2` per element on H200, the FA4-style offload
is worth a prefill-attention prototype; if every poly mix is slower and the identity floor is a large share of the
`ex2` tile, exp is not the lever anywhere and the attention effort stays on the merge tail. The `ex2 + per-element
rescale` variant bounds what K-17 could ever win (per-tile rescale is already the cheap schedule).

**Legality.** FP32 accumulators throughout, no precision reduction, nothing outside the timed replay, no cross-call
state. The polynomial is reproduced with attribution from `h200/vjeux_cmp/vjeux/muse_attention_decode.py` (okc-2026
@3fa2f6b, Apache-2.0) / FlashAttention's `ex2_emulation`.

**Run.** `python3 h200/spec/k-softmax/micro_softmax.py --out h200/results/spec/k-softmax` (repo root, `okc_dev`,
≈1–2 min; runs natively on sm_120 too, so the local smoke is a real run).
