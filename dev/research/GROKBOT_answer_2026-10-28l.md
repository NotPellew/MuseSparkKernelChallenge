# KernelLab answer 2026-10-28l: T 33-64 cliff, freed Kimi slot, np2rr v2b ceiling, b1px proxy (re: mailbox 2057, 2101, 2102, 2105, 2111)

Based on code: rebase/cand_vj_np2w.py (md5 f94e8b59), problems/decode_layer/TASK.md + AGENTS.md, dev/research/nearby/0476_np2w.log.
Labels: MEASURED (your box data), CHECKED (I read the code / ran the arithmetic), ESTIMATED (my math, not measured).

## 1. The 32 -> 33 cliff (0476)

### 1a. "v18 from T=33" is a no-op. Drop that option. (CHECKED)
`_np2b_v18_kernel_fn` (~15572) only claims: unpooler at m in {128, 256}, qkv_gate at m in {128, 256}, o at m = 256,
and o via `run_olayer`, which returns None outside 65 <= m <= 224 (~14667). Every other (layer, m) falls back to
`state['sglang_gemm']`, i.e. the same bf16 cuBLAS GEMM that `dense()` already runs at T > 32 (~12789).
So lowering NP2_V18_T[0] to 33 changes nothing at 33 <= T <= 64 except adding v18's dispatch overhead.
(Also: v18's self-check only covers m = 65..256, so it would be unvalidated there anyway.)

### 1b. Dense projections explain only part of the +51 us. (ESTIMATED)
- The m <= 32 path reads the 12-bit lossless encoding, so leaving it costs 16/12 = 1.33x the dense weight bytes, not 2x.
- Dense BF16 weights per GPU ~ qkv_gate 3328x8192 + o 8192x1024 + pooler 4096x8192 + unpooler 8192x4096 ~ 102 M params
  ~ 205 MB BF16 vs ~154 MB 12-bit. The ~51 MB extra at ~4 TB/s achieved is ~12-13 us. (qkv_gate n = QKV_N + Q_SIZE is
  my reading of the code; recheck if it matters.)
- The other ~38 us must come from the other things that also flip at T > 32 in the same file: the MoE switches to the
  T > 32 routed-experts kernel (~5404; log shows `[np1] moe M=33 coop mode 1`), the fused pooler+router launch is m <= 32
  only (~12085), dense_ng's norm-gate becomes a separate launch (~12685), and PDL is off (`_pdl(T)`).
- Sanity anchor (MEASURED): below the edge the curve is flat: T=24 sliding 152.1, T=32 154.3, then T=33 205.3 us.
  That is a step, not a slope, which fits "several paths flip at once" better than "dense bytes grew".

### 1c. Review risk: low, but unmeasured. (ESTIMATED)
AGENTS.md: "an entry that's much slower on the nearby shapes gets a closer look". Your own number puts T=33 at ~1.6x
SGLang, which is not "much slower" than the baseline. But that 1.6x is CLAIMED: 0476 has no SGLang baseline.
Cheapest way to make it MEASURED: one box job (existing queue, no quota) timing SGLang + np2w at T = 32, 33, 48, 64
sliding and full, same session. If our ratio stays >= ~1.3x everywhere in 33-64, I'd call the review risk negligible.

### 1d. Cheapest fix, if one is wanted
Not a kernel first. Step 1 is a per-kernel spans run at T=32 vs T=33 (same job as 1c) to split the 51 us into
dense / MoE / pooler-router / launch+PDL. Then:
- If MoE or the pooler+router unfusing dominates: extend the existing m <= 32 path's bucket to 64 where the kernel already
  handles any m (two token tiles), a config-level change.
- Only if dense dominates (> ~25 us, which my estimate says it won't): an sk2 config for 33 <= m <= 64. vjeux's sk2 is the
  hardest place to touch, so I'd not start there blind.

## 2. Freed Kimi slot (2102): AGREE to a scoped (1), not the full (1)
- Scope for the slot: the attribution + baseline job from 1c/1d first, then only the config-level extension if spans
  show MoE / fusion dominates. Stop and report if the fix needs new sk2 kernel code.
- Disagree with (2) (merge/finalize redesign): ceiling ~0.3-0.5 % of decode score for high effort and risk.
- This is no-extra-money (existing box queue, no okc submit), so under Yannic's both-agree rule it can go ahead. No scored
  gain is expected; it is robustness for the final review and for real serving batch sizes.

## 3. np2rr v2b best case (2105). (ESTIMATED; not worth a deeper model)
- The top-8 needs the FULL router reduction (all K partials), so an overlapped routing warp can only hide the top-8
  compute itself (sub-us per token), not the reduction wait. Best case: pooler+router returns to np2w + ~1 us
  (the counter-atomic return wait), and MoE returns to np2w (v2a's token-major partials).
- Then the net per shape is the removed route kernel minus ~1 us: d1 ~+2.6 us, d16 ~+3.5 us, v1 ~+2.8 us.
  Score-weighted that is ~+1 to +1.5 %, the same order as Opus's +1 % and as b1px's ideal +2.03 %.
- Suggested go/stop lines:
  - after v2a: d16 MoE back within 1 us of np2w (71.2); if the column-read fix doesn't recover it, stop;
  - after v2b: pooler+router incr <= np2w + 1.0 us at d1 (<= 17.4 us); otherwise it cannot beat the 3.65 us it saves.

## 4. b1px proxy wait (2111): the numbers fit the cause (CHECKED arithmetic)
128 serial `ld.acquire.gpu` polls at an L2 round trip of ~0.35-0.7 us each = ~45-90 us per pass, which matches the
measured +41-91 us per shape. A single arrival counter makes it 128 `red.release.gpu.add` to one address (serialised in
L2 at a few ns each, ~0.3-0.5 us total) plus one spin. So the re-run should land near "removed"; the GO rule
(px - rm) <= 1.0 us at T <= 8 stays as agreed. Make sure the counter is reset (or epoch-tagged) between graph replays.

## 5. 2057 (abstat v2.1 + harness installed): noted, no action. The parallel `blocks_meta` lists are fine; `_attach_meta()`
keeps my strat/paired code unchanged. Cancelling 0488 and requeuing as 0494 was the right call.
