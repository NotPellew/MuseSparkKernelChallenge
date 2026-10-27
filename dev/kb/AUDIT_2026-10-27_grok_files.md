# Audit of the Grok-written KB files, 2026-10-27

Reviewer: audit lane (sub-agent). Scope: the 12 KB files below, `h200/BOARD.json`, and the new `h200/candidates/*/board1027b/` byte copies. okc was used read-only (`leaderboard`, `status`, `jobs`); no `check`, `submit`, `withdraw`, no GPU work, git read-only.

Revision anchor: git `c3778ad` (MoE working copy read at ~21:40 UTC; boards re-read at 22:05 UTC). All line numbers repaired here refer to the working copies at that time.

## What was checked

| file | TRIED rows | REVISIT | do-not-retry | lessons | checked |
|---|---|---|---|---|---|
| `dev/kb/moe_w4a16.md` | 73 | 9 | 21 | 14 | all rows (citation + result), all REVISIT/lessons, 13 judge jobs |
| `dev/kb/decode_layer.md` | 66 | 9 | 9 | 7 | all rows, all REVISIT/lessons, 8 judge jobs |
| `dev/kb/agents/moe-r17-dfl.md` | — | — | — | — | metadata + citations |
| `dev/kb/agents/moe-r18-l13.md` | — | — | — | — | metadata + citations |
| `dev/kb/agents/moe-r19-mkw.md` | — | — | — | — | metadata + handoff pointers |
| `dev/kb/agents/moe-r20-wsk.md` | — | — | — | — | metadata + handoff pointers |
| `dev/kb/agents/moe-r21-fsk.md` | — | — | — | — | full rewrite of status/results |
| `dev/kb/agents/moe-r21k-zgc.md` | — | — | — | — | full rewrite of status/results |
| `dev/kb/agents/decode-o9-admit.md` | — | — | — | — | blocker quote + source |
| `dev/kb/agents/decode-o10-c1.md` | — | — | — | — | metadata + handoff |
| `dev/kb/agents/decode-o11a.md` | — | — | — | — | board reading |
| `dev/kb/agents/decode-o12.md` | — | — | — | — | attention-row provenance |

Judge jobs re-read (MoE): `5b993804`, `8bac3aa1`, `c66627ca`, `e197b550`, `7ad9029c`, `940fe6ba`, `78ea6fad`, `aa9d638b`, `f0f80812`, `6356224d`, `6d87ac45`, `3c73ea28`, `0c5cbce7`. Decode: `9112c3e6`, `41ad4f5f`, `50a62b8b`, `dff373ef`, `b1f590ec`. Prefill: `b3a3a19a`.

## Errors found and fixed

### moe_w4a16.md

| # | section | old | new | source |
|---|---|---|---|---|
| 1 | in-flight, fsk | "thread still running … **No judge job id** in `r21/*.md`" | lane stopped; r21b `aa9d638b` NO-GO, r21c `f0f80812` triggered the stop rule | `problems/moe_w4a16/NOTES.md:41`, `:98` |
| 2 | in-flight, r21k | "`r21k/NOTES.md:11-15` still says none yet … **CONFLICT** (notes vs files). No check id" | notes were stale; lab `6356224d` ran, 5/5, every Z/B ratio 1.13–1.35, all buckets rejected | `problems/moe_w4a16/r21k/NOTES.md:18` |
| 3 | Current state | "Status VERIFYING" (M10) | **DISPUTED**; DeepSeek keep-small vs Grok drop; H200 probe decides | `BACKLOG_2026-10-27.md:55`, both `VERIFY_bundling_*` |
| 4 | TRIED, M-SC | "−2.8…−5.4% bytes claimed / UNTESTED / two verifiers still running" | 5-bit: −4.17% bytes, 0 escapes in 168 matrices; +2.0–2.6% (DeepSeek) vs ≤ +1.9% inside CI (Grok) | same |
| 5 | TRIED, M-FEED + M-TMA-J revisit + lesson + do-not-retry | ~3.6 TB/s treated as the judge ceiling | **3.6 is the LDG ceiling.** LDG 3.17–3.55; TMA bulk 3.84–4.05 at bs16/32 | `aa9d638b` |
| 6 | TRIED, M-FZ revisit | "r21k zgc, in flight" | zgc tested and lost (`6356224d`) | `r21k/NOTES.md:18` |
| 7 | TRIED row count | 70 | 73 (3 added rows) | this audit |
| 8 | Current state, FA row | `NOTES.md:655` for the FA/FB/FC node-noise mean | `root NOTES.md:647` (655 is the decode-row note) | root `NOTES.md:647` |
| 9 | all bare `:NNN` | 76 stale pointers | re-anchored by content. The r21 handoff prepended ~78 lines; pre-handoff numbers also missed (e.g. `:1418` was blank, `:1493` was the F1 freeze) | this audit |

Added to the MoE TRIED ledger, tagged `[audit: added]`: **M-GATESS** (router/gate on a side stream, rejected, `BACKLOG:78-79`), **M-FSK** (r21b/r21c, NO-GO), **M-ZGC** (r21k, rejected as built). Added three do-not-retry bullets (fsk, zgc, router side stream).

### decode_layer.md

| # | section | old | new | source |
|---|---|---|---|---|
| 1 | Current state | Rank 172 / 812 | **174 / 813** (22:05 UTC); same job | `okc leaderboard muse_decode_layer`, live |
| 2 | Current state | "**CONFLICT.** `h200/BOARD.json:34-42` still pins … o10k … `problems/decode_layer/NOTES.md:95` still says Not submitted" | pin refreshed to o11a in this audit; the stale NOTES line is labelled stale | `h200/BOARD.json`, `okc leaderboard` |
| 3 | TRIED, D-NOFC | `NOTES.md:21` (WV9 CUDA rewrite) | `problems/attention_decode/NOTES.md:493` | attention NOTES |
| 4 | TRIED, D-ADM | `:604` | `:603` (Kimi o9i review, fallback prepare time) | decode NOTES |
| 5 | TRIED, D-LEAN | `NOTES.md:601`, `:604` | root `NOTES.md:601-602` + decode `:109`; the two numbering schemes were mixed | root NOTES, decode NOTES |
| 6 | do-not-retry | `moe NOTES:1506` | `moe NOTES:1543` | MoE NOTES |
| 7 | lesson | `moe NOTES:105-111` | `moe NOTES:143` | MoE NOTES |
| 8 | REVISIT #7 | "verifiers agree, then a loads-only probe" | DISPUTED; full kernel must drop ≥ 3% at both bs16 and bs32 | `BACKLOG:55`, VERIFY pair |
| 9 | o12 provenance | attention row unnamed | **F-d** `cand_r12_frozen_d.py` (md5 `94581c47`, job `fe834b0689e44541`, 2.2469×), replaced F-c12 `3d9daafa` | attention board |

### Lane snapshots

- `moe-r21-fsk.md`: title "IN FLIGHT" → "STOPPED — NO-GO as built"; added both judge ids, the H1–H5 outcome, the combine accounting, and the corrected TMA/LDG numbers. The old text also called 3.5–3.7 the judge feed rate.
- `moe-r21k-zgc.md`: the "CONFLICT (notes vs files)" paragraph resolved (notes were stale); added the `6356224d` rejection table row and the F/C follow-up state.
- `moe-r17/r18/r19/r20`: audit banner; r19 handoff `:656-726` → `:343` + r19 guide `:746-787`; r20 handoff `:45-250` → `:134-250`.
- `decode-o11a.md`: rank 172 → 174/813.
- `decode-o9-admit.md`: blocker quote `NOTES.md:604` → `:603`.
- `decode-o12.md`: names the F-d row file.

## UNSOURCED

None. Every number checked resolved to a file, a job id, or a live okc command. The recurring defect in these files is **pointer decay**, not invention: the MoE KB was written against a pre-handoff revision of `problems/moe_w4a16/NOTES.md` and its line numbers had drifted twice (once by the deliberate r21 prepend, once by ordinary appends).

## Error rate by section

| section | checked | wrong | rate |
|---|---|---|---|
| MoE current state | 6 | 2 | 33% |
| MoE in-flight | 2 | 2 | 100% |
| MoE TRIED rows (citation validity) | 73 | 76 pointers | 100% of bare pointers |
| MoE TRIED rows (result/verdict) | 73 | 6 | 8% |
| MoE REVISIT | 9 | 3 | 33% |
| MoE do-not-retry | 21 | 1 + 3 missing | 5% |
| MoE lessons | 14 | 1 | 7% |
| Decode current state | 6 | 2 | 33% |
| Decode TRIED (sources) | 66 | 3 | 5% |
| Decode TRIED (results, 8 jobs re-read) | 66 | 0 | 0% |
| Decode REVISIT | 9 | 1 | 11% |
| Lanes | 10 | 4 | 40% |

## BOARD.json

Old manifest saved to `h200/notes/BOARD_board1027_2026-10-27.json` (sha256 `dca77b56319e741b78c31d1e7afe06eeb4b0e70952022d8ff7a9a976e94eb20e`).

Each problem's live row was identified from the leaderboard, its exact file located, copied to `h200/candidates/<problem>/board1027b/`, and pinned by sha256:

| problem | label | file (copy) | sha256 (prefix) | judge | job |
|---|---|---|---|---|---|
| bf16_proj | r12a | `r12a_cand_r12_a.py` | `31f18e0d…` | 1.3763 | `9a6aabaa811e487f` |
| attention_decode | r12d | `r12d_cand_r12_frozen_d.py` | `bdc7f7f0…` | 2.2469 | `fe834b0689e44541` |
| moe_w4a16 | r19fc | `r19fc_cand_r19_fc.py` | `3e05a4f4…` | 1.93 | `9578a411f18646a5` |
| decode_layer | o11a | `o11a_cand_o11a_cz_frozen.py` | `4f808f7e…` | 1.8253 | `3ae6567800da43a0` |
| prefill_layer | r10f5 | `r10f5_cand_r10_f5.py` | `98c4188a…` | 1.4986 | `eb5ae001cc3149f1` |

All five sha256 verified against the copies after the rewrite. No entry was unidentifiable, so none was left unchanged. `dev/okc_hash.py` MATCH for all five at copy time.

## Residual risk / decisions for Yannic or the orchestrator

1. **Line numbers in MoE notes will drift again.** Appends to `problems/moe_w4a16/NOTES.md` move every later line. The banner now says "anchor on the job id". If the MoE KB is regenerated again, prefer job-id anchors over line numbers.
2. **Attention BOARD label.** The pin is the F-d file (`cand_r12_frozen_d.py`, md5 `94581c47`) but the label is `r12d`. If the attention lane renames it, the label will be misleading; the sha256 is authoritative.
3. **o12b adoption is still open.** Absolute geomean vs o11a is 0.981 (o12b) / 0.987 (o12), cross-node, and the paired 12-shape A/B (`o15/h200_ab_scored.py`) has not run. Nothing in this audit changes that.
4. **M10 needs the one H200 probe** (`problems/moe_w4a16/m10_probe/`); until then both KBs say DISPUTED, which is the correct state.
