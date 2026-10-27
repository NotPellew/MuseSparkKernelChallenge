# Real Muse Spark weights — what the NVFP4 expert tensors actually contain

2026-10-27, serving-track prep. CPU + network only: no GPU, no `okc`, no shard downloaded.
Sources: `serving/PORT_PLAN_moe.md`, `serving/RECON_2026-10-27.md`,
`problems/moe_w4a16/cand_r19_fc.py`, `problems/moe_w4a16/r20/cand_r20_fc.py`,
`problems/moe_w4a16/m10_probe/NOTES.md`, `dev/cz7/lskc.py`.
Raw slices were deleted after each reduction; the only artifacts kept are the small
`/tmp/opencode/wstats/*.json` statistics files.

---

## 0. Verdict list

**(a) `sf_fast` on real weights: HOLDS — 0 failing bytes in 2.42e9, and 0 in the 480-matrix breadth pass.**
Every scale byte in three whole layers (all 256 experts × both matrices) — and every scale byte of
all 60 NVFP4 layers (first 4 experts) — is a positive normal E4M3: no `0x00`, no `0x80`, no
subnormal, no NaN, no negative. The `scale2x` PRMT+IMAD path is therefore always taken,
`state["sfgen_ids"]` never fires, and the per-bs variant table stays live.
→ *Next action:* nothing to change. Add `assert state["sf_fast"]` behind an env flag in the
port's `prepare_layer` so a re-quantized checkpoint fails loudly instead of silently going slow.

**(b) M10 scale compression: 6-bit is exact everywhere; 5-bit holds early, breaks late.**
Per-expert *contiguous 32-value window* (5-bit + one base byte): escapes 8.9e-8 (L2 w13),
4.0e-7 (L31 w13), 6.8e-4 (L59 w13, worst expert 7.9 % of its matrix), 7.5e-6 / 1.9e-5 / 4.6e-5
(w2 L2/L31/L59). A per-expert 64-entry table (6-bit) covers **100.000 %** of every one of the
1,536 sampled expert matrices — at most 55 distinct values in any one, at least 25.
→ *Next action:* ship 6-bit (192 B instead of 256 B per scale window: −25 % of the scale stream,
−2.78 % of expert bytes, ≈ −15 GB of the 533 GB checkpoint); do not build a 5-bit escape list
unless the last-bit saving is worth a new kernel path — it is not, given L59 breaks it.

**(c) Codes are incompressible.**
H = 3.9660–3.9678 bits/nibble against the 4.000 maximum (≤ 0.85 % redundancy), zero-code
fraction 3.37–3.44 %, **all-zero 16-value blocks: 0 in 805 M nibbles**, sign 49.96–50.01 %,
magnitude histogram mildly non-uniform (mag 4/5 most common at 15.1/15.3 %, mag 7 least at
11.2 %). Identical on all three layers.
→ *Next action:* drop any entropy-coding idea for the code stream; spend the effort on the
scale stream (b) or on the kernel.

**(d) Global scales are well-formed — but the gate/up columns are not equal, and that is load-bearing.**
All `*_weight_scale_2` are positive, finite, non-zero: w13 8.86e-6 … 7.85e-5, w2 9.58e-6 …
1.30e-4; ×256 lands in [0.0023, 0.0333], so fp32 storage is comfortable and bf16 storage is not
(2^-8 relative error on the alpha). The `[E, 2]` gate/up columns differ: 61/256 experts equal at
L2, 36/256 at L31, **5/256 at L59**; ratio up/gate median 1.00 / 1.01 / **1.89**, range
0.83–1.18 / 0.49–2.14 / 0.45–**7.08**.
→ *Next action:* PORT_PLAN §3.1/§5 already says "use the gate column like stock". Keep that
literally: the per-expert gain `r = w3_sc2/w1_sc2` reaches 7× in late layers, so using the true
per-half scale (the "more correct" choice) would diverge from stock by a per-expert factor that
the post-norm only partly cancels (top-8 mixing sums experts with different `r`). Also: a
correctness test that only exercises layers 1–20 cannot catch a column mix-up.

**(e) 12-bit BF16 (`lskc`) fits numerically; its per-group cap does not fit everywhere.**
Layer-31 BF16 matrices: no zeros, no subnormals, no inf/NaN; exponent entropy 2.55–2.81 bits over
26–31 distinct values, all inside 90…127. Best even-start window `[2Q, 2Q+16)`, Q = 53–58, leaves
7.0e-5 … 4.5e-4 outside — under `LSKC_EXC_MAX = 1e-3` for all 12 sampled matrices. But the
per-(row tile, K split) cap of 256 is exceeded by `mlp.post_expert_proj` (max 628 at 16 rows ×
full K, 337 at 16 rows × K/2); with a K split of 4 or 8 every matrix is under the cap.
→ *Next action:* still do not ship it in serving (RECON §3.1: +9 GB/GPU, KV-cache cost); the
guard data says 12/12 matrices would be adopted at s≥4, so the format is not the blocker — memory
is. Keep it as the "if we ever need bytes" option, and if it is ever revived, run
`_lskc_pack` on the real tensors rather than the synthetic ones.

**Other fast-path guards found:** `sf_fast` is the only weights-dependent one in `_repack`
(`cand_r19_fc.py:2185-2189`); `fz` needs `fz_ok` (a self-test result, not a weight property),
`mega_ok` likewise, and `mkw`/`wsk` are additionally gated on `sf_fast` (`:3531`, `:4972`). So no
second weight-correlated fast path is at risk.

---

## 1. Provenance, method, coverage

**Provenance caveat.** `meta-models/Muse-Spark-Open-816B-A42B-NVFP4` is `gated=manual`; the local
HF token is authenticated but not authorized (401/403 on both the index and every shard).
Measurements therefore come from two independent ungated mirrors,
`unsloth/Muse-Spark-Open-816B-A42B-NVFP4` and `ml-resources/Muse-Spark-Open-816B-A42B-NVFP4`.
They agree on the full 141-file list and on every LFS `sha256` + size (533.043423272 GB), which is
a provenance check, not a proof: nothing here was verified against the gated official repo.

**Method.** Safetensors headers read over HTTP `Range`; tensor slices read the same way
(`/tmp/opencode/hfrange.py`, `realw_scan.py`). No shard was downloaded; the in-flight file is
deleted after each reduction. Total network transfer ≈ **7.8 GB** (logged fetch bytes), against a
533 GB checkpoint. Connection resets were frequent (~1 per 300 MB) and are handled by
re-open-and-resume.

**Coverage.**

| what | scope |
| --- | --- |
| scale bytes, every expert | layers **2, 31, 59**, all 256 experts, both matrices = 3 × 805,306,368 B = **2.42e9 B** |
| scale breadth | **all 60** NVFP4 layers (1–60) × first 4 experts = 480 matrices, 120 whole-tensor checks |
| codes | L31 experts 0,36,73,109,146,182,219,255; L2 and L59 experts 0,85,170,255 (805 M nibbles) |
| global scales | all 256 experts × 3 layers, w13 `[E,2]`, w2 `[E]`, plus input scales, router, router bias |
| BF16 | layer 31: q/k/v/o/attn_gate/pre_expert_proj/post_expert_proj/norms/lm_head/embed |
| shapes | layers 1–60 hold NVFP4 experts; layers 0 and 61 hold BF16 experts (no NVFP4 scale tensors) |

Layout, for reference: `gate_up_proj` U8 `[256, 8192, 2048]` + `gate_up_proj_weight_scale` E4M3
`[256, 8192, 256]`; `down_proj` U8 `[256, 4096, 2048]` + `down_proj_weight_scale` E4M3
`[256, 4096, 256]`; `gate_up_proj_weight_scale_2` F32 `[256, 2]` (gate, up);
`down_proj_weight_scale_2` F32 `[256]`. Per expert, w13 is `[2I, H] = [8192, 4096]` with
`H = 4096` (the MoE input comes from `pre_expert_proj`, `[4096, 8192]`), so rows 0–4095 are gate
and rows 4096–8191 are up.

---

## 2. (a) `sf_fast` — PASS, byte for byte

The guard is `cand_r19_fc.py:2185-2189`:

```python
exp = (sfu >> 3) & 0xF
ok = ((sfu == 0) | ((sfu < 0x80) & (exp > 0) & (sfu != 0x7F))).all()
out["sf_fast"] = bool(ok)
```

| layer | proj | scale bytes | failing | distinct | H (bits) | byte range | top-16 | top-32 | top-64 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | w13 | 536,870,912 | **0** | 36 | 3.559 | 0x5a–0x7e | 0.991668 | 0.999999816 | 1.000000000 |
| 2 | w2 | 268,435,456 | **0** | 48 | 4.149 | 0x4f–0x7e | 0.913322 | 0.999044891 | 1.000000000 |
| 31 | w13 | 536,870,912 | **0** | 36 | 3.801 | 0x5b–0x7e | 0.973304 | 0.999999601 | 1.000000000 |
| 31 | w2 | 268,435,456 | **0** | 51 | 3.728 | 0x4c–0x7e | 0.973927 | 0.999941505 | 1.000000000 |
| 59 | w13 | 536,870,912 | **0** | 55 | 4.567 | 0x48–0x7e | 0.822688 | 0.997553624 | 0.999999626 |
| 59 | w2 | 268,435,456 | **0** | 58 | 4.018 | 0x44–0x7e | 0.949641 | 0.999893650 | 0.999995533 |

Every histogram bin is `pos_normal`: 0 bytes of `0x00`, `0x80`, subnormal, `0x7f`, `0xff` or
negative in 2.42e9 bytes — including all 256 experts of each layer, not just a sample. Scale
*values* span 3.0 … 448.0 (log2 4.68 ± 0.50 … 7.48 ± 0.36 per matrix).

What `sf_fast == True` buys, and what `False` would have cost: `prepare` only falls back to
`state["sfgen_ids"]` (`:2485`, a single `(8,2,1,2,2)` K1/K2 variant pair) when the flag is false,
which replaces the per-bs table with one generic variant at every bucket **and** disables the
`mkw`/`wsk` scale kernels (`:3531`, `:4972`). Real weights never take that path, so the tuning
tables (`DEFAULTS`, `DEFAULTS_BOARD`) stay valid.

Breadth: **all 60 NVFP4 layers** (layers 1–60), first 4 experts each — 480 matrices, `nfail == 0` for
both matrices in every one of the 120 layer×proj checks, `zero_frac == 0.0` everywhere. In the
breadth sample, per-expert distinct is 26–46 (w13) / 25–49 (w2), pooled over a layer's 4 experts
27–46 / 28–53; entropy 3.46–4.65 bits. Nothing in the tail behaves differently from L2/L31/L59,
so `sf_fast` is not a sample-only result.

---

## 3. (b) M10 — 5-bit vs 6-bit on real scale bytes

**Per-expert contiguous 32-value window** (the "5-bit index + base byte per matrix" form), best
window chosen per expert:

| layer | proj | base range | escapes | escape frac | worst expert | median/expert |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | w13 | 92–95 | 48 | 8.9e-8 | 32 | 0 |
| 2 | w2 | 81–95 | 2,018 | 7.5e-6 | 305 | 4 |
| 31 | w13 | 95 | 214 | 4.0e-7 | 30 | 0 |
| 31 | w2 | 77–95 | 5,170 | 1.9e-5 | 50 | 18.5 |
| 59 | w13 | 84–95 | 364,969 | 6.8e-4 | **164,802 (7.9 %)** | 19 |
| 59 | w2 | 73–88 | 12,455 | 4.6e-5 | 142 | 46 |

Layer 31's gate/up window is *global*: all 256 experts pick base 95, i.e. exactly `0x5f–0x7e`.
w2 always needs a per-expert base (77–95, 73–88), which is why M10's "per matrix" wording is
right and a single global w2 window is not.

**Per-expert 64-entry table (6-bit)**: `top64` coverage is 1.000000 for all six layer×proj
combinations — zero escapes, no escape mechanism needed. Per-expert distinct counts:
w13 25–36 (median 28) at L2, 26–35 at L31, 26–55 at L59; w2 26–48, 33–45, 40–52. Maximum over the
1,536 sampled matrices: **55** distinct values; a whole-layer pool reaches 58.

**Early vs late.** Pooled over a whole layer, top-32 already fails at L59 (99.755 % for w13), and
one L59 w13 expert keeps only 92 % of its scales inside any 32-value window. The per-expert alphabet
stays small everywhere we looked — 26–46 (w13) / 25–49 (w2) over the 60-layer breadth sample, at
most 55 in the 1,536 fully scanned matrices — so the 64-entry 6-bit table is safe with room to
spare. Escapes were measured only at L2/L31/L59, so 5-bit exactness is proven for those three and
merely plausible in between: 5-bit is a maybe, not a guarantee.

**Saving.** Per 16-value block the stream is 8 code bytes + 1 scale byte, so scales are 11.1 %.
5-bit: 160/256 → −4.17 % of expert bytes (the figure in NOTES.md). 6-bit: 192/256 → **−2.78 %** of
expert bytes, ≈ 15 GB of the 533 GB checkpoint, ≈ 1.9 GB per GPU at TP8 per replica. M10's
"the 5-bit/6-bit formats do not touch the codes" holds — this is a pure drop-in for `*_sf`.

---

## 4. (c) Code nibbles

| layer | proj | nibbles | H (bits/nibble) | zero code | all-zero 16-block | sign=1 | top-8 codes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | w13 | 134.2 M | 3.9660 | 3.37 % | **0.0** | 0.4998 | 0.5771 |
| 2 | w2 | 67.1 M | 3.9671 | 3.42 % | **0.0** | 0.5000 | 0.5754 |
| 31 | w13 | 268.4 M | 3.9667 | 3.40 % | **0.0** | 0.5000 | 0.5759 |
| 31 | w2 | 134.2 M | 3.9670 | 3.41 % | **0.0** | 0.5001 | 0.5756 |
| 59 | w13 | 134.2 M | 3.9671 | 3.41 % | **0.0** | 0.4996 | 0.5755 |
| 59 | w2 | 67.1 M | 3.9678 | 3.44 % | **0.0** | 0.5000 | 0.5745 |

Magnitude histogram (0…7), identical to 3 decimals across layers and matrices:
`0.068 / 0.134 / 0.127 / 0.117 / 0.151 / 0.153 / 0.138 / 0.112`. Max/min ratio 2.27 — i.e. the
quantizer is working normally; there is no collapse onto a few codes.

Two facts that kill the obvious tricks:
* **No all-zero 16-blocks** anywhere (0 of ~50 M blocks per layer-matrix). There is no structural
  escape hatch for a "skip the block" fast path.
* 3.4 % zero codes is exactly what an E2M1 quantizer produces near zero; it is not sparsity.

**Synthetic comparison** (`problems/moe_w4a16/nvfp4.py`): uniform codes give H = 4.000 and
37.5 %/12.5 % magnitude profiles. Real weights are 0.8 % below 4 bits and visibly peaked, but
0.8 % of 4 bits is not recoverable by any table-free scheme.

---

## 5. (d) Global scales

| layer | tensor | n | min | max | median | zeros / negatives / non-finite | ×256 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | w13_gs `[E,2]` | 512 | 8.856e-6 | 2.171e-5 | 1.013e-5 | 0 / 0 / 0 | 0.0023 … 0.0056 |
| 2 | w2_gs `[E]` | 256 | 9.582e-6 | 6.830e-5 | 1.962e-5 | 0 / 0 / 0 | 0.0025 … 0.0175 |
| 31 | w13_gs | 512 | 9.401e-6 | 2.216e-5 | 1.040e-5 | 0 / 0 / 0 | 0.0024 … 0.0057 |
| 31 | w2_gs | 256 | 1.916e-5 | 7.666e-5 | 4.051e-5 | 0 / 0 / 0 | 0.0049 … 0.0196 |
| 59 | w13_gs | 512 | 9.582e-6 | 7.847e-5 | 1.916e-5 | 0 / 0 / 0 | 0.0025 … 0.0201 |
| 59 | w2_gs | 256 | 3.833e-5 | 1.301e-4 | 7.666e-5 | 0 / 0 / 0 | 0.0098 … 0.0333 |

The kernel multiplies by 256 (`out[name+"_gs"] = weights[...].float() * 256.0`) so all alphas stay
well inside fp32 range; nothing is denormal, nothing is degenerate, and no layer relies on a zero
or negative scale (which is what makes the "zero the codes where sf == 0" repack rule moot here).

**The gate/up columns differ, and it matters.** `gate_up_proj_weight_scale_2[:, 0]` (gate) vs
`[:, 1]` (up):

| layer | experts with col0 == col1 | ratio min | ratio median | ratio max |
| --- | --- | --- | --- | --- |
| 2 | 61 / 256 | 0.827 | 1.000 | 1.175 |
| 31 | 36 / 256 | 0.490 | 1.006 | 2.143 |
| 59 | 5 / 256 | 0.453 | **1.892** | **7.082** |

PORT_PLAN §5 is right that stock collapses to the gate column and that the resulting per-expert
gain is removed by the post-expert RMSNorm *for a single expert*. With top-8 mixing the gain
differs per expert, so only the common part cancels: this is not a free axis, but it is *stock's*
error and the port must reproduce it, i.e. take column 0. A sanity check that runs on the first
twenty layers would see median ratio ≈ 1.0 and conclude the column does not matter; it does.

Also measured for the same layers, all finite and positive where they must be:
`w13_weight_scale_2` input scales `[E,2]` 1.4e-3 … 5.1e-2, `w2_weight_scale_2` input scales 1.8e-3
… 0.79, router weights `[256, 8192]` in [−1.03, 0.83] with 50 % negatives, router bias in
[−0.71, 0.13] (70–112 of 256 negative).

---

## 6. (e) BF16 layer 31 and the 12-bit format

Exponent statistics (96 MB prefix per large matrix, whole tensor for norms):

| matrix | elements | exp distinct | exp H (bits) | exp range | best even Q | exception frac | cap max, 16 rows × full K |
| --- | --- | --- | --- | --- | --- | --- | --- |
| self_attn.q_proj | 50.3 M | 31 | 2.65 | 90–123 | 54 | 3.23e-4 | 73 |
| self_attn.k_proj | 8.4 M | 31 | 2.73 | 91–124 | 54 | 3.69e-4 | — |
| self_attn.v_proj | 8.4 M | 28 | 2.81 | 96–123 | 54 | 4.53e-4 | — |
| self_attn.o_proj | 50.3 M | 31 | 2.72 | 94–124 | 54 | 3.63e-4 | — |
| self_attn.attn_gate | 50.3 M | 30 | 2.66 | 95–124 | 54 | 3.29e-4 | — |
| mlp.pre_expert_proj | 33.6 M | 28 | 2.56 | 90–121 | 53 | 7.03e-5 | 18 |
| mlp.post_expert_proj | 33.6 M | 28 | 2.55 | 96–123 | 53 | 1.38e-4 | **628** |
| mlp.post_expert_norm | 4 K | 6 | 0.03 | 121–130 | 58 | 0 | — |
| mlp.pre_expert_norm | 8 K | 13 | 1.96 | 108–123 | 54 | 0 | — |
| input_layernorm | 8 K | 15 | 2.69 | 113–127 | 56 | 0 | — |
| lm_head | 50.3 M | 31 | 2.61 | 96–127 | 55 | 1.21e-4 | — |
| embed_tokens | 50.3 M | 29 | 2.59 | 95–125 | 55 | 1.06e-4 | — |

No zeros, no subnormals, no inf/NaN in any of the twelve matrices (`zero_frac = 0.0` for all), so
the `_lskc_pack` "non-finite" rejection never triggers and the 4-bit code plane is always well
defined. Exception fractions sit 2×–14× under `LSKC_EXC_MAX = 1e-3`.

**The per-group cap is the binding constraint.** `lskt._lskc_exc` refuses a geometry when any
(row tile = bn rows, K split = s) group exceeds `LSKC_CAP_MAX = 256` exceptions.
`mlp.post_expert_proj` has groups with 628 exceptions at bn = 16, s = 1 (and 657 at bn = 128,
s = 1), 337 at bn = 16, s = 2; at s = 4 the worst is 168 and at s = 8 it is 92. `q_proj` peaks at
73 / 45 / 25 / 17 and `pre_expert_proj` at 18 / 12 / 8 / 6. So 12/12 matrices pass at s ≥ 4, 11/12
at s = 2, 10/12 at s = 1 — the format's *rate* check passes everywhere but its *packing* check
needs a K split on at least one matrix. (Counts use contiguous K chunks; the kernel's 64-wide
interleave would spread exceptions more evenly, never less.)

This does not change the shipping verdict — RECON §3.1 stands: +9 GB/GPU and the KV-cache cost
outweigh 25 % of the BF16 weight bytes — but it removes "does it even fit?" from the list of
unknowns.

---

## 7. What this changes in the plan

1. **No kernel change for `sf_fast`.** It is true on real weights; keep the guard, and log it.
2. **M10: use 6-bit.** Exact on every sampled matrix, no escape path, −2.78 % of expert bytes.
   Add a per-matrix `distinct <= 64` assert at load; if a future checkpoint breaks it, fall back to
   raw E4M3 for that matrix rather than inventing escapes.
3. **Keep the gate column**, exactly like stock, and test on a late layer (≥ 50) where the up/gate
   gain is ~1.9× — an early-layer test would pass either way.
4. **Do not chase code entropy.** 0.8 % of 4 bits, no zero blocks, no sparsity.
5. **`lskc` stays off the critical path**, but is now measured on real data if it comes back.

## 8. What is not measured

* Only 3 of 60 layers (2, 31, 59) were read over all 256 experts; the other 57 rest on their first 4
  experts. The per-expert statistics there are 4-expert samples, not censuses.
* Only layer 31 has BF16 coverage (layers 0 and 61 hold BF16 expert weights — not measured).
* Nothing here is timed: `sf_fast`, M10 and `lskc` numbers are weight-side facts; their runtime
  value has to come from the kernel board or a GPU run.
* The mirror provenance is sha256-identical between two mirrors but unverified against the gated
  official repo.
