# _boundary1 1:n split proxy into the T <= 32 pooler (NO-GO)

2026-10-28. Lab only, from `cand_vj_np2w.py` (md5 `f94e8b59fd6080533f379383e6506085`). No submit, np2b and np2w not edited. Generator `lab/make_b1proxy.py`.

Question (KernelLab 28e, re-measured after 28l §4): would moving `_boundary1` into the pooler prologue at T <= 32 add more latency there than it saves? GO only if (proxy − removed) <= 1.0 µs on every T <= 8 shape.

## What ran

Job `0508-b1px3-spans` (H200, 1m25s, rc 0). One session, three arms, fusion_driver nsys, 20 reps, all 12 shapes. Decision shapes are decode 1 and verify 1, sliding and full. T = 16 and 32 are reported. No A/B.

- `b1px3_np2w`: np2w.
- `b1px3_rm`: `_boundary1` removed at T <= 32, outputs kept in persistent buffers (`NP_ABL_RM=1`). CUDA identical to np2w.
- `b1px3_px`: that removal, plus the proxy chain in the sk2 producer after `griddepcontrol.wait` and before the first x TMA. Pooler only (`N == 4096`, `M <= 32`). Each CTA reads 4 × 256 fp32 partials per token (`ld.global.cg`), stores a dummy 64 × T slice, then thread 0 does one `red.release.gpu.global.add.s32` on a single counter and spins on that one address (`ld.acquire.gpu`, `__nanosleep(64)`, 1 s timeout). o-proj CTA 0 stores 0 to that counter at kernel entry, before `launch_dependents`, so every graph replay starts from 0.

Extension name `np2b1px3_dl_okc_bf16proj_v86y4_90a` (does not alias np2w's cache). The four `fence.proxy.async.shared::cta` sites are byte-identical to np2w (17 in the file). Preflight vs np2w is WARN (the proxy adds instructions). KernelLab's analyzer: 36 sk2 kernels, 390 `SYNCS.ARRIVE` on both, 0 L2 hazard pairs, no new arrives. No `b1px timeout`. Output check OK on all three arms.

Job 0499 was the same proxy with thread 0 polling all 128 flags. That poll was the +41–91 µs (MEASURED). It is not this decision.

## Spans (MEASURED, median µs)

| shape | np2w | removed | proxy | proxy − removed |
|---|---:|---:|---:|---:|
| decode 1 sliding | 83.3 | 79.4 | 85.2 | +5.8 |
| decode 1 full | 88.8 | 85.4 | 91.7 | +6.3 |
| verify 1 sliding | 104.9 | 101.1 | 114.2 | +13.1 |
| verify 1 full | 105.6 | 101.8 | 115.9 | +14.1 |
| decode 16 sliding | 138.4 | 134.5 | 155.9 | +21.4 |
| decode 16 full | 229.3 | 225.7 | 247.4 | +21.7 |
| decode 32 sliding | 175.9 | 172.7 | 223.8 | +51.1 |
| decode 32 full | 320.6 | 316.4 | 367.9 | +51.5 |

Score-weighted vs np2w: removed **+2.10%**, proxy **−7.26%**. Removing `_boundary1` at T <= 32 saves 3.2–4.2 µs on those shapes, so the ablation is real. T > 32 (the proxy does not run) stays within about 1 µs except verify 32 full at +2.3 µs.

At T <= 32 the pooler is under PDL, so its stage `incr` is a dash and the span delta is the decision number. The proxy's extra time shows up in the o-attributed region (decode 1 sliding: o 26.4 µs inside an 85.2 µs span).

## Verdict

**NO-GO.** Every T <= 8 shape is above 1.0 µs (5.8, 6.3, 13.1, 14.1). A real `_boundary1` split into the pooler prologue is not worth building. The single counter removed the 45–90 µs poll; the remaining cost is the per-CTA partial reads and slice stores, and it grows with T (about +6 µs at T = 1, +13 µs at T = 8, +21 µs at T = 16, +51 µs at T = 32). KernelLab's ~0.3–0.5 µs for the counter alone (ESTIMATED, 28l §4) is not the whole chain.
