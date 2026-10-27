# Audit of Gemini-written KB files — 2026-10-27

## Scope and method

Audited `attention_decode.md`, `bf16_proj.md`, `prefill_layer.md`, `serving.md`, `infra.md`, and the non-MoE/non-decode snapshots `agents/{opus_attention,grok_attention_robustness,grok_bf16,prefill_round}.md`. MoE and decode-layer KB files were not edited.

Reviewed every Current State row, every REVISIT and Do-not-retry item, and every conflict in scope. All ADOPTED/REJECTED ledger rows with numbers were checked; this exceeded the required 30% sample. Sources included the cited NOTES/research files, live leaderboards, and `okc status <job> --json`. No check, submit, withdraw, GPU, or git-mutating command was used.

Error rates below are `erroneous original items / original items reviewed`. Substantive errors (wrong number, verdict, status, scope, or next action) are separated from citation-only errors. There are **no remaining `[audit: UNSOURCED]` items**: every retained number has a source; agent estimates are labelled as estimates. Corrections and additions are tagged inline in the KB.

## `dev/kb/attention_decode.md`

### Checked and error rates

| Section | Reviewed | Errors | Error rate |
|---|---:|---:|---:|
| Current State | 8 rows/items | 5 substantive | 62.5% |
| TRIED ledger | 30/30 rows | 13 substantive + 12 citation-only | 83.3% total; 43.3% substantive |
| Do not retry | 6 items | 1 substantive + 3 citation-only | 66.7% total; 16.7% substantive |
| REVISIT | 5 items | 5 substantive | 100% |

Also corrected two overstatements in Lessons and the stale robustness handoff.

### Substantive corrections

- Current row: F-c12 / `3d9daafa0ba446ba` / 2.1942× / rank 111 → **F-d / `fe834b0689e44541` / 2.2469× [2.213, 2.281] / 1676.25 µs / rank 98**. F-d's MD5 is `94581c47df3299fac5728c75ef339f17`; Yannic submitted with no withdraw. Source: job `fe834b0689e44541`, live leaderboard, `NOTES.md:670`.
- F-d candidate/review/lane state: “check only, Kimi pending, swap/withdraw decision pending” → **double-clean, submitted, active robust row; c12-vs-d question moot**. Source: `NOTES.md:670`, live leaderboard.
- A-07: 1.7374× and barrier-fixed file → 1.739× for the pre-fix `cand_r3_frozen.py`; the sync twin separately measured 1.747×. Source: `problems/attention_decode/NOTES.md:1086-1089`.
- A-08: 1.796× → 1.7915×. Source: job `b3dde664e8a7471f`.
- A-09: 1.815× → 1.8142×. Source: job `a653b762ad924f83`.
- A-11: full-v1 21.23 µs for check `4f2b5307` → 20.99 µs. Source: `problems/attention_decode/NOTES.md:1632-1635`.
- A-12: `24a9dd62` treated as check ID and ~2.02× → check `bfec3e8ce5f444aa`, MD5 `24a9dd62`, 1.9431×. Source: job `bfec3e8ce5f444aa`, NOTES:1801-1824.
- A-13: `4a8212c5` treated as check ID and ~2.04× → check `c94d30f8ae544244`, MD5 `4a8212c5`, 1.9850×. Source: job `c94d30f8ae544244`, NOTES:1826-1842.
- A-16: `3e2ad1a0` treated as check ID and 2.12× → check `fb6a462aa5a0408a`, MD5 `3e2ad1a0`, 2.1082×. Source: job `fb6a462aa5a0408a`.
- A-17 CI: [2.122, 2.128] → [2.096, 2.160]. Source: job `6a40ca411b9549c4`.
- A-20/A-24: F-c12 active / F-d check-only → F-c12 prior row, F-d active at 2.2469×. Source: jobs `3d9daafa0ba446ba`, `fe834b0689e44541`.
- A-21: SW “NEUTRAL, offset by jitter” → ADOPTED on sd1/sd16/sd32/full d1 in F-c12 and inherited by F-d. Source: `problems/attention_decode/NOTES.md:370-376,419-424,464-471`.
- A-25 and the NOFC do-not-retry item: “REFUTED; creates a race; 0% win” → **DISPUTED**: R11-3 measured full v16/v32 ×1.014/×1.010, while Astra found formal safety AMBIGUOUS and explicitly no demonstrated race. Keep the conservative fence only pending new evidence. Source: `dev/research/ASTRA_wv9_fence.md:5-7,122-135`, `problems/attention_decode/NOTES.md:875-891`.
- A-26/P-14-style revisit condition: unconditional “sm_100+” → require new hardware/SASS evidence. Source: `problems/attention_decode/NOTES.md:736-737`.
- REVISIT W1: +2%–4% and “62%–93% of shape time” → +1% freeze bar with Opus's ~25% estimated chance; full verify is about 61%–65% above its DRAM floor. Source: `problems/attention_decode/NOTES.md:241-257`.
- REVISIT W2: +0.4%–0.9% and rerun `b9674da0` → old hoist is closed; only a materially different redesign remains, with no established gain. Source: `problems/attention_decode/NOTES.md:278-299`.
- REVISIT SW: already shipped → replaced by deferred full-d1 cross-cluster in-kernel merge, up to roughly +1.3% if the entire ~3 µs tail is recovered (Opus estimate). Source: NOTES:211-214,348-356,419-424.
- REVISIT W3: +1.0%–1.5% decode → **at most +0.13%**; t1f attention 0.931 but layer 1.0018, t16s attention 0.960 but layer 1.0061. Source: `problems/decode_layer/NOTES.md:189-204`, `problems/attention_decode/NOTES.md:301-303`.
- REVISIT A3: “unexplained driver gap, run O4” → dropped; it was the documented warm-L2/cold-DRAM effect. Replaced with the deferred sliding-d1 final merge, at most +0.5% (Opus estimate). Source: `NOTES.md:578`, `problems/attention_decode/NOTES.md:348-351`.
- F-c12 nearby-risk lesson: “current heuristics collapse / high-risk framing” → F-c12 was faster than SGLang on every measured nearby shape (worst 1.144×), and active F-d resolves the robustness concern. AGENTS only promises a closer look when an entry is much slower nearby. Source: `problems/attention_decode/NOTES.md:21-40`, `AGENTS.md:34`, job `fe834b0689e44541`.
- PTX lesson: “NOFC proven racy and certain to fail under contention” → conservative fence retained, but no demonstrated race and no unconditional safety proof. Source: `dev/research/ASTRA_wv9_fence.md:5-7`.

### Citation-only corrections

- A-01…A-06: stale NOTES pointers → NOTES:1467-1469, 1516-1520, 1321/1424-1430, 1374-1376, 1310, 1246-1249 respectively.
- A-22/A-23: NOTES:179/184 → actual lab results at NOTES:370-374 and 377-380.
- A-27…A-30: nonexistent BACKLOG lines 115/120/118/119 → BACKLOG:79, 89/97, 60, 34 respectively.

### Added items

- Do not retry: W2 page-table prefetch, measured slower on all four shapes (sv1 ×1.0773, sv2 ×1.0813, sv1p64 ×1.0766, sv1kv ×1.1047). Source: `problems/attention_decode/NOTES.md:278-299`.
- Do not retry: SL NS=1 with push/DSMEM, invalid on real sm_90a. Source: NOTES:381-387.
- REVISIT: NOFC memory-model clarification, gated on new formal/vendor evidence rather than forbidden absolutely. Source: ASTRA:5-7,122-135.

## `dev/kb/bf16_proj.md`

### Checked and error rates

| Section | Reviewed | Errors | Error rate |
|---|---:|---:|---:|
| Current State | 8 rows/items | 1 citation-only | 12.5% |
| TRIED ledger | 20/20 rows | 5 substantive + 5 citation-only | 50% total; 25% substantive |
| Do not retry | 7 items | 4 substantive | 57.1% |
| REVISIT | 5 items | 5 substantive | 100% |

### Substantive corrections

- B-11: added pooler128 sibling ratio 1.6591 beside qkv128 ratio 1.7337; scope narrowed to these descriptors. Source: `dev/r12/NOTES.md:345-365`, check `9085c5444b1a463d`.
- B-13/B-15/B-17/B-19: removed unsupported mechanisms and over-broad verdicts. First-writer, BN=128/S=2 WGMMA, G=132/split-K=2 stream-K, and the pooler hint scheme are refuted **as built**, not every design in their classes. Source: BACKLOG:19,21,25,27 and `dev/research/BF16_GAP_vs_public_2026-10-27.md:300-344`.
- Do-not-retry scopes narrowed identically; small-m WGMMA and a zero-spill/different-geometry redesign remain open.
- REVISIT E0: direct +5%–8% → diagnostic expected to enable 1–2 board points through E2/E4 (DeepSeek estimate). Source: `dev/research/BF16_GAP_vs_public_2026-10-27.md:259-276`.
- REVISIT B7: unlabelled +0.9%–1.5% and more CPU simulation → +0.9%–1.2% after decode cost (Kimi estimate), then local codec plus H200 A/B; do not build chunk-local rANS. Source: `dev/research/ideas/OFFLINE_bf16_B5_B7_2026-10-27.md:182-214`.
- REVISIT B3/B2: closed, not future work. qkv128 no-reduce ratio 1.7337; pooler128 sibling ratio 1.6591; pooler tile15 is already the frozen winner. Source: `dev/r12/NOTES.md:345-365`.
- REVISIT X1: already measured in O6; no route won ≥3%, best flashinfer pooler256 +2.0%. Source: `NOTES.md:596`.

### Citation-only corrections

- Active row and B-10: `NOTES.md:589` and `dev/r12/NOTES.md:450` → `NOTES.md:588` and `dev/r12/NOTES.md:237-250`.
- B-14/B-20: BACKLOG:126 → BACKLOG:92-93/101.
- B-16/B-18: BACKLOG:35/37 → BACKLOG:26/28.

### Added items

- Do not retry: Lab-2 no-reduce qkv128/pooler128 descriptors and the already-run O6 in-image BF16 GEMM probe. Sources: `dev/r12/NOTES.md:345-365`, `NOTES.md:596`.
- REVISIT E2 small-m WGMMA/TMA (+1.2%–2.2% if it lands; DeepSeek estimate), E3 router m=8/16 on `_tmap` (+0.4%–0.5%), E4 x-multicast/wider row block (+0.4%–0.8%), E5 two measured LT near-misses (+0.24% ride-along), and E6 per-slice router partials + last-arriver reduction (+0.5%, low confidence). Source: `dev/research/BF16_GAP_vs_public_2026-10-27.md:259-344`.

## `dev/kb/prefill_layer.md`

### Checked and error rates

| Section | Reviewed | Errors | Error rate |
|---|---:|---:|---:|
| Current State | 9 rows/items | 1 substantive + 2 citation-only | 33.3% total; 11.1% substantive |
| TRIED ledger | 16/16 rows | 3 substantive + 8 citation-only | 68.8% total; 18.8% substantive |
| Do not retry | 5 items | 2 substantive | 40% |
| REVISIT | 5 items | 5 substantive | 100% |

### Substantive corrections

- Current r11 lab row: “pure judge noise” → delta is consistent with noise and is not a kernel gain. Source: job `a8a0cda8836b4c9a`, `problems/prefill_layer/NOTES.md:1`.
- P-07: pseudo-ID `r8_lab4` and 1.41× → check `a6f249477a20417f`, 1.4061×. Source: job `a6f249477a20417f`, NOTES:606-617.
- P-14: unconditional sm_100+ revisit → require new hardware/SASS evidence; no-max remains invalid. Source: `dev/research/ideas/VERIFY_prefill_2026-10-27.md:43-68`.
- P-15 and do-not-retry TMA: vague “slower/misalignment” → all four variants slower (221/345 µs vs 201/312 µs); ring was not the limiter. Source: `problems/prefill_layer/NOTES.md:841-846,899-901`.
- No-max: added the FP32 score-loss problem and fixed the nonexistent verifier path. Source: `dev/research/ideas/VERIFY_prefill_2026-10-27.md:59-66`.
- REVISIT P5: +0.4%–0.8% and a quick check → about +0.4% only if the t1-full QKV call reaches its floor; required cuBLASLt machinery does not yet exist, so H200 heuristic enumeration and graph A/B come first. Source: `problems/prefill_layer/NOTES.md:25`, verifier:123,157.
- REVISIT P2: labelled +1%–2% as DeepSeek estimate corrected/retained by Grok; H200 micro must win ≥25%. Source: verifier:122,156.
- REVISIT P4: +3%–6% → about +2.9% if 16K MoE really falls 20%; 492 TF is not a certain like-for-like deficit because route counts/distributions differ. Source: verifier:120,159.
- REVISIT P6: retained DeepSeek's disputed 0–2.7% but added Grok's corrected 0–0.5%; read an existing nsys only, no speculative build/check. Source: BACKLOG:72, verifier:124.
- REVISIT P7 general dense dispatch sweep: dropped by verifier; only P5's QKV leg survives. Replaced with optional P8 `_wsum`→K2 epilogue H200 micro, +0.7% at best (Grok estimate), not a judge-check candidate. Source: verifier:125,170-171.

### Citation-only corrections

- P-01/P-02/P-05/P-06: stale problem NOTES pointers → NOTES:79-89, 91-105, 52-54, 50 respectively.
- P-03/P-04/P-10/P-16: stale noise-ledger pointers → NOISE:219,220,223,221-225/239-241 respectively.
- Current r8/r6 rows: NOTES:45 and NOISE:205 → NOTES:50 and NOISE:221.

### Added items

- Do not retry: boundary recompute (`rc`), `.L2::cache_hint`/`createpolicy` (illegal instruction), 16K token pre-gather, hand-written dense GEMM in the already-optimized 660–790 TF regime, boundary streaming hints, and persistent whole-layer megakernel. Sources: `dev/research/ideas/IDEAS_prefill_2026-10-27.md:646-660`, `dev/research/ideas/VERIFY_prefill_2026-10-27.md:107-109,123`, BACKLOG:75-80.
- REVISIT: optional P8 `_wsum` epilogue micro as described above.

## `dev/kb/serving.md`

### Checked and error rates

- Current Prepared Artifacts: **0/6 errors**; all six rows match `PREP_STATUS.md`, `PORT_PLAN_moe.md`, and `H200_COMMANDS.md`.
- Track/rules/porting/open-risk review: 4 substantive errors plus 1 citation-only error.
- No TRIED, REVISIT, or Do-not-retry sections exist.

### Corrections

- Close date: ambiguous “November 18/19” attributed to `serving/RULES.md` → explicit **unresolved conflict**. Live `GET /api/v1/serving` says `2026-11-20T00:00:00-08:00` and live `llms.txt` says November 19 at 23:59 PT; terms §3 says November 18 at 11:59 PM PT and allows timing changes; `serving/RULES.md` has no date. Plan to November 18 without assuming resolution. Source: live API, live `llms.txt`, terms.pdf §3, RECON:56-62.
- Check-run citation: RECON:43 → RECON:56-57; live API confirms c=16, 1 rep, 2 conversations/slot, 8 rescore, 35 minutes.
- Attention serving impact: “1.8×–2.1× on verify shapes” → recon's full-layer 1.19×–1.27× and sliding 1.05×–1.09× estimates; overall board score does not transfer. Source: `serving/RECON_2026-10-27.md:372-376`.
- Attention candidate: F-c12 → active robust F-d `cand_r12_frozen_d.py`, job `fe834b0689e44541`.
- Output-match fallback: “maintained as insurance” → planned, not yet built. Source: RECON:528-530, `serving/PREP_STATUS.md:188-201`.

### Added items

None beyond the explicit deadline-conflict record.

## `dev/kb/infra.md`

### Checked and error rates

- Competition/board rules: 3 substantive corrections and 1 added conflict. Other operational sections: 1 citation-only correction. No TRIED, REVISIT, Current State, or Do-not-retry sections exist here.

### Corrections

- “Overall leaderboard equals decode_layer rank” → observed alignment only (176/200 exact), not a published identity; porting remains the operational priority. Source: BACKLOG:96,100, `NOTES.md:576`.
- “Held-out data with fresh random seeds” → held-out data; fresh-seed wording was not in the cited AGENTS protocol. Source: `AGENTS.md:24-34`.
- “Nearby slowdowns face disqualification” → positions come from scored shapes; much-slower nearby entries get a closer look, not automatic disqualification. Source: `AGENTS.md:34`.
- Sanitizer citation `dev/research/REVIEW_grok_r12b.md` → `problems/attention_decode/REVIEW_grok_r12b.md`.

### Added items

- Serving close-date conflict with the exact live API/`llms.txt`/terms/`RULES.md` distinctions above. Organizer confirmation is required before relying on November 19.

## `dev/kb/agents/grok_attention_robustness.md`

### Checked and error rates

- Final Numbers: 3/3 groups had an error (noise wording, context mismatch, stale review).
- Open Next Steps: 2/2 stale.
- Added the missing active scored row.

### Corrections

- Added active run `fe834b0689e44541` = 2.2469× [2.213, 2.281], rank 98, no withdraw.
- “Pure judge noise” → inside the 2% noise band, not proof of regression. Source: job `9f588870fd924da1`, NOISE:34-40.
- sv48 “was 1.144× before” → earlier value was at ctx40k, not a same-context A/B. Source: `problems/attention_decode/NOTES.md:28,40`.
- Kimi pending → DeepSeek + Kimi double-clean. Source: `NOTES.md:670`.
- Open review/swap steps → completed; port F-d robustness fixes to decode; no withdrawal decision remains.

## `dev/kb/agents/opus_attention.md`

### Checked and error rates

- Decisions: 1 substantive + 1 citation-only across 4 items.
- Final Numbers: 1 stale-current annotation across 3 items.
- Open Next Steps: 1/3 items stale; Dead Ends 0/4 errors.

### Corrections

- NOFC “Astra proved removal is racy” → deferred pending evidence; formal question ambiguous, no demonstrated race, small diagnostic win. Source: ASTRA:5-7, NOTES:875-891.
- PW citation: NOTES:179 → actual results at NOTES:370-374.
- F-c12 board result annotated as later superseded by F-d 2.2469× / `fe834b0689e44541`.
- W2 next check → do not rerun; all four measured shapes lost. Source: `problems/attention_decode/NOTES.md:278-299`.

## `dev/kb/agents/grok_bf16.md`

### Checked and error rates

- Decisions: 1 substantive/citation issue across 3 items.
- Dead Ends: 2/5 items wrong or over-broad.
- Final Numbers: 2/6 items misdescribed; Open Next Steps 0/3 errors.

### Corrections

- WGMMA/stream-K summary: stale source and vague 1.5×–7× → B6 4.7×/7.6× and U2 1.50×–3.27×, scoped to measured designs. Source: BACKLOG:21,27.
- “Compressed qkv/unpooler at m=32, both 1.87×–5.82×” → qkv m=32 1.87×–5.82×, unpooler m=1/8 1.87×–4.43×. Source: `dev/r12/NOTES.md:774-776`.
- L2 hints narrowed to the measured pooler scheme and actual x-traffic evidence. Source: BACKLOG:25.
- Lab 2 “pinned pooler algorithms” → screened and rejected no-reduce siblings (1.7337/1.6591). Lab 3 is the check that confirmed the installed pooler route. Source: `dev/r12/NOTES.md:247-252,345-365`.

## `dev/kb/agents/prefill_round.md`

### Checked and error rates

- What Was Done: 1 wrong score.
- Decisions: 1/3 invalid citations.
- Final Numbers: 1/5 overstated noise attribution.
- Dead Ends and Open Next Steps: no errors found.

### Corrections

- `cand_r9_f2.py` 1.43× → **1.4102×**, check `921000ff885942a4`.
- Verifier path `dev/research/VERIFY_prefill_2026-10-27.md` → `dev/research/ideas/VERIFY_prefill_2026-10-27.md:59-66`.
- r11 “delta is judge node noise” → consistent with noise, not evidence of a kernel gain. Source: job `a8a0cda8836b4c9a`, `problems/prefill_layer/NOTES.md:1`.

## Decisions for Yannic / orchestrator

1. **Serving deadline remains unresolved.** Terms §3 says November 18 at 23:59 PT; live API and `llms.txt` say November 19 at 23:59 PT; `serving/RULES.md` is silent. Plan to November 18, but obtain organizer confirmation before relying on November 19.
2. **No attention swap/withdraw decision remains.** F-d is already the robust board row at 2.2469× (`fe834b0689e44541`), submitted with no withdraw.
3. **NOFC needs evidence, not a blanket ban or shipment.** Astra's formal review is ambiguous and diagnostics showed a small win. Keep the fence until new formal/vendor evidence justifies a paired revisit.
4. **Do not spend checks on already-settled work.** In particular, do not rerun attention W2 `b9674da0`, BF16 B2/B3/X1, or the dropped general prefill dense dispatch sweep.
