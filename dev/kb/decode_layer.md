# muse_decode_layer

Written 2026-10-27 ~21:20 UTC by the Grok documentation lane. The overall board follows this problem's rank (`dev/research/ideas/BACKLOG_2026-10-27.md:96`: 176 of the top-200 overall ranks matched decode that day). Numbers are copied from the cited source.

> **Audit 2026-10-27 (Grok-file review).** Bare `:NNN` citations point into `problems/decode_layer/NOTES.md` unless marked `root NOTES.md`; they were re-anchored by content against the 21:45 UTC working copy (git `c3778ad`). Anchor on the job id / md5 in the same row when a line number matters. Audit changes are tagged `[audit 10-27: …]`.

Judge checks are cross-node. Believe a single-check delta only above **1%** (tail 2.5%). `dev/research/NOISE_LEDGER_2026-10-27.md:38`. In-prepare paired ratios are the adoption evidence. H200 dev-box runs are a different node. Local sm_120 is correctness only.

## Current state

2026-10-29: decode v2bw4 is on the board at 2.1229× (rank 126 → 84). The table below is the 2026-10-27 reading and is not rewritten from that FYI.

Live board (`okc leaderboard muse_decode_layer --json`, 2026-10-27):

| | |
|---|---|
| Rank | **174** / 813 (173 ahead), read 22:05 UTC; the KB's 21:20 reading was 172 / 812 and the job is unchanged. Leader pjmullin3 **2.3986×**. `to_first` **1.3141** [audit 10-27] |
| File | `problems/decode_layer/cand_o11a_cz_frozen.py` (md5 `464c8be1375ed23ce2ec7e7c95d58aae`) |
| Scored job | `3ae6567800da43a0` **1.8253×**. Leaderboard `value` 12392.37 µs. 8 attempts. Root NOTES at submit time: **1.825× [1.798, 1.853]**, then rank 157 (`NOTES.md:619`). The live rank moves as others submit; same job throughout |
| Exact-file check | `9112c3e65e874d36` **1.83292× [1.805, 1.860]**, 13/13, score_us 12341, baseline_us 22620, prepare plain 195.0 s / cz **213.8 s** (`problems/decode_layer/NOTES.md:41`) |
| What it is | o10k plus mkw256 (r19 hot/cold at MS bucket 256 only) and WV9 var 15136 on T256 full. Deadline 250, failsafe 290. D8 not in the file. `fz` not flipped (`NOTES.md:6`) |
| Plain twin | `cand_o11a_frozen.py` md5 `b12880964d982cf806fdb9e8faf1ed5a` |
| Reviews | Kimi CLEAN (`dev/research/kimi_presubmit_decode_o11a.md`) and DeepSeek CLEAN (`dev/research/deepseek_presubmit_decode_o11a.md`). Yannic submitted (`NOTES.md:617-619`) |

**Pin refreshed (audit 10-27).** `h200/BOARD.json` now pins this row to `cand_o11a_cz_frozen.py`, job `3ae6567800da43a0`, judge 1.8253, through the byte copy `h200/candidates/decode_layer/board1027b/o11a_cand_o11a_cz_frozen.py` (sha256 `4f808f7e…`) [audit 10-27: was "`h200/BOARD.json:34-42` still pins decode to `cand_o10k_cz_frozen.py`, job `50a62b8b7d9f427b`, judge 1.794"]. `problems/decode_layer/NOTES.md:95` still says o11a was "Not submitted" (written 15:26 UTC, before the 17:06 submit); trust the leaderboard job id.

Best candidates not on the board:

| file | md5 | check | score | status |
|---|---|---|---|---|
| `cand_o12b_frozen.py` | `3132caed99072813cc62f751d8b49060` | `b1f590ec3a284e0d` | **1.8283× [1.801, 1.856]**, 13/13, prepare **235.1 s** (o11a check was 213.8) | Level with the 1.8253 row. Absolute kernel-time geomean vs o11a **0.981**. Same pattern as o12: T256 verify faster, B1s +2.3%, B32f +3.5%, and SGLang's baseline also moved. **Not a swap** until the paired A/B. `NOTES.md:666` |
| `cand_o12_frozen.py` | `86acc66b` (NOTES; full not re-hashed here: md5sum gave `86acc66b031a9cffb878a08d261ed7e0`) | `dff373efdfea4fd3` | **1.8136× [1.786, 1.841]**, 13/13 | No board gain vs o11a 1.8253 / check 1.8329. Absolute geomean vs o11a **0.987 (−1.3%)**. Cross-node; baseline 2–7% faster on that node. `NOTES.md:666` |
| `cand_o10k_cz_frozen.py` | `1b5a2e4a8e30954f17e3b8f9789e094f` | `41ad4f5f68214f10` **1.838×** (prepare 201.8 s, `NOTES.md:554`) | scored `50a62b8b7d9f427b` **1.794× [1.767, 1.821]** | Previous row. The 1.838 vs 1.794 gap is two nodes (~2.4%, inside the 2.5% tail). Do not quote 1.838 as the row |

o12 = attention generator applied to MoE generator applied to o11b applied to o11a. o12b adds fc's eager prepare sweep on the fenced fb CUDA body. Adopted attention rows inside o12: **t32s, t256s** only. T128 wsk is off. o11b rows are off. `problems/decode_layer/NOTES.md:131`, `:208-214`. The attention row these ports come from is **F-d** `problems/attention_decode/cand_r12_frozen_d.py` (md5 `94581c47`, job `fe834b0689e44541`, 2.2469×), which replaced F-c12 (`3d9daafa`) [audit 10-27].

In-flight / not started:

| owner | folder | goal | budget / state |
|---|---|---|---|
| Grok 4.7 integrator (o11a thread completed 19:54 UTC; o12 files landed after) | `o14/`, `o15/` | o12b vs o11a paired scored A/B, 12 shapes, ctx 80000, adopt if geomean ≤ 0.99 | Driver `o15/h200_ab_scored.py` smoked locally. **Not run** on the H200 as of the 20:10 note (`NOTES.md:663`, `:666`) |
| H200 slot #3 (commands written, VM was down after rental #2) | `o15/h200_soak_o12b.py`, `h200_san_o12b.sh` | soak 2,000 replays × 12 shapes; memcheck+synccheck of wsk T256, SL2 t32s, WV9 pf t256s | Agenda in `NOTES.md:224-266`. Racecheck deliberately omitted (jobs 0080/0081 died in the tool) |
| Opus r21 / Kimi r21k | MoE folders, not yet a decode generator | small-batch MoE, then a decode plug-in | No decode check. See `moe_w4a16.md` |

## TRIED ledger

### Lineage

| id | idea | variant / where | evidence | result | verdict | why | revisit-if | source |
|---|---|---|---|---|---|---|---|---|
| D-GLUE | Triton chain + FA3 + Marlin, in-prepare sweep | `cand_glue.py` | judge `9f2f462007f945f7` | **1.137× [1.120, 1.154]**, 13/13, score 19891 µs | superseded | routing kernel spilled (255 regs) and serialized T≥32 | — | `problems/decode_layer/NOTES.md:1272`, `:1299-1303` |
| D-INT2 | Sibling K1 attention + sibling fused MoE + routing fix | `cand_int2.py` | `992e125e98454438` | **1.391× [1.370, 1.412]** | ADOPTED into final | MS beat Marlin at every T in the sweep | — | `:1272`, `:1285` |
| D-FIN | Frozen check-2 plans + C2 MS table | `cand_final.py` | `5f0b29f4c3214ebc` | **1.421× [1.399, 1.442]** | ADOPTED then superseded | first frozen layer | — | `:1274` |
| D-R2 | Round-2 sweep (C1 attention, prefetch knobs) | `cand_r2a.py` | `537aa7593d2d4c14` | **1.461× [1.439, 1.483]** | partial ADOPTED | pfa lost; other moves were small | — | `:1216` |
| D-O8 | o8a frozen submit | `cand_o8a_frozen.py` | scored `d31ad0dd05b24509` | **1.686× [1.661, 1.712]** (check was 1.672×) | ADOPTED (historical row) | rank 92 that night | — | `:1321-1322` |
| D-O8Z | Compressed twin of that era | `cand_o8z_cz.py` | `22bc67dc319e4022` | **1.692×** | not the row by itself | waited on Yannic; later cz lineage continued | — | `:1321` |
| D-O9I | WV9 + one-module builds + prepare admission | `cand_o9i_frozen.py` | `0ce7724fd4824463` | **1.7146× [1.689, 1.740]**, prepare **184.4 s** slow node | ADOPTED as the plain base of o10 | o9h's review blocker was prepare time; o9i/o9j fixed admission | — | `:564-566`, `:608` |
| D-O9CZ | lskc on the six small shapes | `cand_o9i_cz_frozen.py` | `99d9b43f5b6a4bb0` | **1.7132× [1.687, 1.739]**. Paired: cz shapes ×1.0118, unchanged ×0.9873, all ×0.9995 | NEUTRAL as a single sample; paired ~+0.6% | fast node 169.2 s; slow-node expectation ~228 s | cz stayed in later files because the paired sign was stable, not because 1.7132 > 1.7146 | `:569-571`, `:606` |
| D-O10F | o10e lab winners frozen, cz twin submitted | `cand_o10f_cz_frozen.py` | check `36c107142f704df7` **1.7449×**; scored `3807b44b82b44b42` **1.728×** | row at the time | ADOPTED | MoE r17 DFL + attention r10 routes + cz | — | `:495`, `:1325` |
| D-O10H | C1 hi/lo fix + F + early prologue | `cand_o10h_cz_frozen.py` | check `d30c85243acd40b6` **1.7499×** prepare 210.7 s; scored `f4197fef878c4253` **1.734×** | new row over 1.728 | ADOPTED | single-sample scores cannot see 0.1%; the lab was the reason | — | `:442`, `:1326-1327` |
| D-O10I | MoE r18_fb swapped into the MS block | `cand_o10i_cz_frozen.py` | `6ae1ab0c5dfe4791` | **1.8054× [1.778, 1.832]**, prepare 208.2 s | ADOPTED into the next ports | L13 + a2. Not separately the lasting row; o10k followed | — | `:312-313` |
| D-O10K | Marlin guard: no cold JIT on the fallback chain | `cand_o10k_cz_frozen.py` | check `41ad4f5f` **1.838×**; scored `50a62b8b` **1.794× [1.767, 1.821]** | previous row, rank 166 that hour | ADOPTED | o10j could still compile Marlin | — | `NOTES.md:548-557`, `:1328-1329` |
| D-O11A | mkw256 + WV9 15136 | `cand_o11a_cz_frozen.py` | check `9112c3e6` **1.83292×**; scored `3ae65678` **1.8253×** | **board** | ADOPTED | absolute drop is T256 sliding −30.3 µs and T256 full −60.8 µs vs the o10k profile | — | `NOTES.md:41-58`, `NOTES.md:619` |
| D-O12 | fenced wsk at T256 + t32s + t256s pf | `cand_o12_frozen.py` | `dff373ef` **1.8136×** | not a swap | NEUTRAL across nodes | absolute geomean 0.987 vs o11a; baseline moved 2–7% | the paired A/B | `NOTES.md:666` |
| D-O12B | o12 + fc prepare sweep | `cand_o12b_frozen.py` | `b1f590ec` **1.8283×**, prepare 235.1 s | level with the row | NEUTRAL until paired | absolute geomean **0.981** vs o11a | H200 slot 2b, bar ≤ 0.99 | `NOTES.md:666` |

### Attention in the layer

| id | idea | variant / where | evidence | result | verdict | why | revisit-if | source |
|---|---|---|---|---|---|---|---|---|
| D-K1 | Sibling fused K1 vs FA3 on decode shapes | int2 in-prepare A/B | `992e125e` log | K1 faster (sliding T1 105 vs 111 µs, full T32 492 vs 587) | ADOPTED | — | — | `:1286` |
| D-FBND | Moments `fuse_boundary` | swept in int2 | same log | **worse everywhere** (T1 +17 µs, T32 +46 µs) | REJECTED | 221 KB prologue | — | `:1287` |
| D-WV9-256 | r11_b consumer cuts, var 15136, T256 full | o11a lab | lab `c22652a75c024a24` | full **0.9498** (614.4 → 580.4 µs) | ADOPTED | bar was ≤ 0.97 | — | `:28-36` |
| D-WV9-128 | same cuts, T128 full | same lab | `c22652a7` | **0.9717** (409.8 → 399.0) | REJECTED | missed 0.97 | only a new cut that clears 0.97 on a paired lab, not a re-check of 15136 | `:35` |
| D-WV9-8 | var 14848 on T8 full | same | `c22652a7` | **0.9904** | REJECTED | — | — | `:36` |
| D-WV9-256S | var 14848 on T256 sliding | same | `c22652a7` | **0.9986** | REJECTED | — | — | `:37` |
| D-A-T32S | SL2 push+PIPE+SW at T32 sliding | o12 att lab | `1aeb0cf4902947c0` | attn **0.9278** (17.28 → 16.06 µs); layer **0.9927** (176.1 → 174.5) | ADOPTED into o12 | both bars met (0.97 attn, 1.000 layer) | — | `:194` |
| D-A-T256S | compact RoPE (`pf`) on T256 sliding WV9 | same | `1aeb0cf4` | attn **0.9269** (25.50 → 23.62); layer **0.9961** (408.3 → 406.8) | ADOPTED into o12 | — | — | `:197` |
| D-A-T1F | SL2 push+PIPE+SW at T1 full | same | `1aeb0cf4` | attn **0.9311** (19.92 → 18.56) but layer **1.0018** (88.3 → 88.4) | REJECTED in-layer | attention-only win does not move the layer | W3: time the layer with the PDL entry isolated. Value ≤ +0.13% decode (`:216-217`) | `:193` |
| D-A-T16S | SL2 push+SW, PDL, T16 sliding | same | `1aeb0cf4` | attn **0.9603**; layer **1.0061** (131.8 → 132.6) | REJECTED | layer slower | same W3 note | `:196` |
| D-A-T1S | SL2 n16 push+UNR replacing the r3 fork | same | `1aeb0cf4` | attn **1.0160** (9.95 → 10.11); layer **1.0079** | REJECTED | not faster than the r3 fork | — | `:195` |
| D-C1FIX | Routing-edge: exact hi/lo score fix | o10g | G-2 `da849a99042b4281` | c1-only d16f ×0.9957 (97.36 vs 96.93 µs), d32f ×0.9918 (190.56 vs 188.96). Layer seeds ~1.00 | ADOPTED as correctness | the edge was a tolerance tail, not a speed bug. G-3 score 1.7308× is noise vs 1.728 | — | `:439`, `:354` |
| D-C1FP | Fold exp2 scale into one FMA + early q prologue | o10h, G-4 then G-5 | G-4 `5435b5878fd844dd`; G-5 `d30c8524` **1.7499×** | adopted on the lab, not visible in the geomean | ADOPTED | single checks cannot resolve ~0.1% | — | `:441-442` |
| D-NOFC | Remove the WV9 consumer fence | not in o11a | backlog + Astra | rejected; PTX model ambiguous | REJECTED | fence stays | — | `BACKLOG:79`, `problems/attention_decode/NOTES.md:493` [audit 10-27: was "`NOTES.md:21`", which is the WV9 CUDA rewrite section] |
| D-EX2 | Packed `ex2.approx.f16x2` | attention SASS, cited for the layer | attention NOTES 113-115 via backlog | **2× MUFU.EX2.F16 + PRMT** on sm_90a | REFUTED | no issue saving; fp16 softmax overflows (logit bound ~44) | — | `BACKLOG:79` |

### Projections, lskc, compression

| id | idea | variant / where | evidence | result | verdict | why | revisit-if | source |
|---|---|---|---|---|---|---|---|---|
| D-CZ | 12-bit lskc on pooler/qkv/unpooler at small T | o9i cz through o11a | O9-12 paired cz shapes ×1.012–1.014; o10f cz became the row | in the board file | ADOPTED | single-sample geomeans hide it | — | `:606` |
| D-O11B | lskc on `o` and bucket-32 with the bf16 tiles | o11b lab | `941431abb1ff4a8b` skipped cz on the prepare budget (o never timed). `d4dff970861446c6` timed `o` at the **old WK=8** geometry, best **0.9859** | rejected | REJECTED as run | wrong tile, and the budget ate cz | the bf16 agent's K=1024 NB=1 tiles, as a paired in-layer row. Standalone E1 later lost (see below) | `NOTES.md:651` |
| D-D8 | Also pack `o` and bucket-32 qkv/unpooler inside o11a | designed, not generated | review: the +1.1% claim is ~0.99 per shape, cannot clear 0.97, and a cz rebuild crowds 300 s | — | BLOCKED on that check's budget | — | only after a paired ratio ≤ 0.97 and a prepare sim that stays ≤ 250/290 | `NOTES.md:18` |
| D-E1 | lskc `o` at K=1024 and other small shapes (bf16 lab, same kernels) | bf16 check, cited because D8 depends on it | `7aec9601928249de` | `o` K=1024 **1.13–2.6× slower**; o m=32 **1.40–2.52×**; qkv m=32 **1.87–5.82×** | REJECTED for those tiles | decode cost of the compressed kernel exceeds the bytes | a different schedule that is not these WK/NB tiles | `NOTES.md:664` |
| D-BW | "Projections stream at 1.5–3.1 TB/s, so write a bandwidth kernel" | IDEAS_decode I1 | H200 O3b, backlog D5 | every projection reads **1.001–1.014×** its expected bytes; marginal **3.90–4.22 TB/s** (88–107% of the 4.33 copy ceiling) plus ~4.3 µs fixed per isolated launch | REFUTED | the gap is launch fixed cost, not a slow stream. The 1.5–3.1 figure divided raw BF16 by old isolated times | — | `BACKLOG:40` |
| D-LT256 | Re-tune cuBLAS at T128/256 | I2 | already live at T256; M=128/256 is FLOP-bound | — | REJECTED as a new sweep | O9-7/O9-8 froze LT | attribute the four v32s nvjet rows if a profile is already open | `BACKLOG:98` |
| D-PFA | L2 prefetch of o + pooler head during attention | round 2 | `537aa759` | **+2 to +6 µs on all 12 shapes** | REJECTED | — | — | `:1232` |
| D-PFW | MoE pf / pf2 / pf4, evict_first, K1→W2 L2 prefetch | MoE round 2, applied in-layer by the backlog's do-not-repeat | MoE `f9f17633` (3–13% worse / neutral) | — | REJECTED | see moe KB M-PFD | — | `BACKLOG:76-77`, moe `:1493-1494` |
| D-GATE | Router / gate on a side stream | glue sweep | check 1 log | neutral or worse; the join serializes | REJECTED | — | — | `:1307` |
| D-MEGA | Persistent megakernel for the d1s chain | r7 lab | `78cb3f9e43a043e7` | plain 91.17, PDL 88.24, PDL+32 KB **80.98**, megakernel **82.98 µs** (**2.0 µs slower** than the best pre-stage) | REFUTED | — | — | `:1004-1010` |
| D-PRE32 | 32 KB weight pre-stage before gdc.wait | same lab | `78cb3f9e` | **−7.26 µs** vs PDL on that 7-kernel chain | ADOPTED as a chain result | in-layer, pooler PDL mode 1 or 2 later cost **+4..+9 µs** (`:952`) | only a kernel that already has the issue slot; do not PDL-launch the pooler to "use" it | `:1011-1013`, `:952` |

### MoE inside the layer

| id | idea | variant / where | evidence | result | verdict | why | revisit-if | source |
|---|---|---|---|---|---|---|---|---|
| D-MS | Fused NVFP4 experts replace Marlin | int2 sweep | `992e125e` | T1 105 vs 119 µs, T256 610 vs 750 | ADOPTED | Marlin was 46–516 µs of the glue profile | — | `:1285`, `:1304` |
| D-R14L | Port r14 kernels; K1 PDL off at T128/256 | r7 lab, in-layer | cited table | T8 **−3.4**, T16 **−9.4**, T32 **−8.8**, T128 **−12.4** (no PDL) vs **−1.4** (with PDL), T256 **−8.0** µs | ADOPTED as a policy | with PDL the T128 gain comes back | k1pdl stays false on the shipped bucket-256 plan (`NOTES.md:71`) | `:990-1000` |
| D-DFL | r17 DFL in the layer | o10e/o10f | R11-1 `ba9cba4a` **1.7244×**; dfl beats dfoff on the DF buckets in that lab | adopted from o10f on | ADOPTED | T32 M vs DFL was a tie in the hypothesis; the frozen file's dfl check is T8/T32/T128/T256, not T16 | — | `:505` |
| D-R18L | r18 L13 + a2 in the layer | o10i | lab L-1 `00f4ddf3` and exact `6ae1ab0c` **1.8054×** | step up from o10h 1.734 scored / 1.750 check | ADOPTED | the check geomean moved more than 1% | — | `:312-313` |
| D-MKW256 | r19 mkw hybrid, bucket 256 only | o11a lab | `c22652a75c024a24` | sliding **0.8839** (470.7 → 416.3 µs), full **0.9321** (667.4 → 620.5) | ADOPTED | both layers ≤ 0.97 | — | `:32` |
| D-MKW128 | same hybrid at bucket 128 | same lab | `c22652a75c024a24` | sliding **1.0633**, full **1.0417** | REJECTED | slower | do not re-enable mkw128; T128 wsk is a different kernel and is still off | `:33` |
| D-WSK256 | r20 Fh, fenced, cooperative, replaces mkw at T256 | o12 / o12b | exact `dff373ef` **1.8136×**, `b1f590ec` **1.8283×** | T256 verify on o12: sliding **−6.9%**, full **−4.6%** absolute vs o11a, inside a node move | NEUTRAL | B1 shapes **+1.6…+3.9%** slower on o12. The T256 cut is not wsk alone | paired o12b-vs-o11a A/B | `NOTES.md:666` |
| D-WSK128 | Fh at T128 | o12 generator | local A/B; judge route not frozen | rejected locally; installed only if self-test passes and paired ≤ 0.97 on both layers | REJECTED locally; UNTESTED on the judge | different traffic mix than the MoE bs128 win | self-test plus the paired bar | `NOTES.md:651`, `NOTES.md:131` |
| D-STACK | mkw module and wsk module both resident | considered | extra ~44 s on a 213.8 s prepare | — | REJECTED | deadline | — | `NOTES.md:131` |
| D-FZ | `fz=1` folds combine into K2 | o11a left it off; backlog D9 | H200 O3: idle **1–2%** of span, largest median gap **0.74 µs**. Flipping fz without passing df **silently drops DF** | parked | DISPUTED / low | ≤ 0.3%. The MoE-side last-CTA fuse was a large loss (moe M-FZ) | only with df passed explicitly, after a timeline still shows a gap | `BACKLOG:44` |
| D-RT | Router fused into the pooler lsk epilogue | O9-3 / LAB12 | dropped at ≤ ~0.5 µs | — | REJECTED | — | — | `BACKLOG:65` |
| D-CBND | `cbnd` at bucket 32 | idea D10 | H200 O3: no gap ≥ 0.83 µs | parked | DISPUTED | ≤ 0.2% | — | `BACKLOG:45` |
| D-PREFILL | r20 Fh at prefill token counts | prefill lab, same engine | `a8a0cda8836b4c9a` | Fh **1.50–1.69× slower** than dequant+quack at T 3012/16K | REJECTED at prefill sizes | grid-wide spin cannot share the GPU with a side GEMM | not a decode retry; recorded so nobody ports that result backward | `NOTES.md:640` |

### Prepare budget and fallbacks

| id | idea | variant / where | evidence | result | verdict | why | revisit-if | source |
|---|---|---|---|---|---|---|---|---|
| D-ADM | Remaining-time admission for every build | o9j after Kimi NEEDS FIX | O9-11 vs o9h; Kimi presubmit | prepare **184.4 s** vs o9h **294.2 s**. A late failure at 1.12–1.15× reached **301–309 s** | ADOPTED | the blocker was real | — | `:603` [audit 10-27: was ":604", a later entry] |
| D-DEAD | o11a deadlines | frozen o11a | exact `9112c3e6` and lab `c22652a7` | deadline **250**, failsafe **290**, safety 1.35. cz done **213.8 s**. mkw predicted 229.6, admitted 137.2 s (exact) / 133.7 s (lab) | ADOPTED | do not raise failsafe above 290 | — | `NOTES.md:23`, `:41` |
| D-WSK-B | o12 wsk prepare estimate | region map + o12b check | `b1f590ec` prepare **235.1 s** | `PREP_EST_S["wsk"]` = 46. Deadline **265**, failsafe **290** | ADOPTED in o12b | 235 is under 290. Headroom is small | do not add another module | `NOTES.md:131`, `NOTES.md:666` |
| D-LEAN | Sanitizer prepare went LEAN and skipped the ported routes | H200 0023 | racecheck + illegal address on the lean path | the address was **not** real: lean memcheck `0062` passed T1 | REFUTED as a device bug | tool / budget interaction | bypass the budget when the point is to sanitize mkw/WV9 | root `NOTES.md:601-602`, `:109` [audit 10-27: was "`NOTES.md:601`, `:604`", mixing root and decode numbering] |
| D-MARLIN | Cold Marlin JIT on fallback | o10k guard | check `41ad4f5f` **1.838×**; scored `50a62b8b` **1.794×** | log: Marlin fallbacks skipped, no compile in prepare | ADOPTED | o10j still let SAFE_PLAN / moe='marlin' entries compile | — | `NOTES.md:548-554` |
| D-CAPT | cudaMalloc during capture when the caching allocator is off | memcheck 0062 | host API only | **21** errors (stream-capture cudaMalloc + one cuFuncSetAttribute). No device errors | NEUTRAL | known artifact | do not treat Triton `cuFuncSetAttribute` INVALID_VALUE as a kernel fault | `NOTES.md:109`, `:604` |

### Sync bugs

| id | idea | variant / where | evidence | result | verdict | why | revisit-if | source |
|---|---|---|---|---|---|---|---|---|
| D-ROUTE | `_routing_kernel` 32 tokens/program | glue profile | **12 µs at T=16, 45–57 µs at T≥32**, 255 regs, 296 B spill | fixed (4 tokens/program, 56 regs) | REJECTED until fixed | this was the whole T≥32 regression (sliding T32 **0.947×**) | — | `:1299-1303` |
| D-C1EDGE | Short-context B32/B33 full routing KEEP | pre-existing in o8a, fixed in o10g | seeds 11019 and 50029; ~0.1% per call | correctness fix, speed-neutral | ADOPTED | not a C1 precision defect | — | `:444` |
| D-RC | compute-sanitizer racecheck on o11a | H200 `0080-dec-rc-mkw`, `0081-dec-rc-wv9` | died at 18 s: Internal Sanitizer Error, then `CUDA_ERROR_ILLEGAL_ADDRESS` at `empty_cache` during `_a9_gate`. Host stack only. 1 hazard, no kernel named | UNRESOLVED tool failure | BLOCKED | memcheck 0082 of the same routes **passed** (rdy 0, graph ok; 2 host Triton errors) | do not re-queue unfiltered racecheck on this file until the tool bug is understood | `NOTES.md:105-107` |
| D-SPLIT | mkw_split must stay non-PDL | SASS review | split sits between row-norm and cold K1 | a PDL split lets cold K1's wait return early | rule | — | — | `NOTES.md:63` |
| D-FENCE-D | Decode wsk uses the fenced fb body, not FA | o12 frozen text | Astra review of FA | o12 sets WSK_PFENCE=1 and WSK_COOP=1 | ADOPTED | FA's consumer fence is missing by the PTX contract | — | `NOTES.md:641`, `:665` |
| D-NOPOLL | DFL K2 NOPOLL control | o10i local gate | NOPOLL with the check disabled | DF turns off and the layer passes; without the check the layer **FAILS 14 cases** | ADOPTED | the polls are load-bearing | — | `:302-303` |

Row count in the tables above: **66**.

## Do not retry

- `fuse_boundary` (moments): +17 µs at T1, +46 µs at T32. `:1287`.
- pfa (L2 prefetch of o + pooler during attention): +2..+6 µs on all 12 shapes. `:1232`.
- MoE own-weight prefetch, evict_first, K1→W2 prefetch. MoE `f9f17633`. The layer inherited that loss (`BACKLOG:76-77`).
- Persistent megakernel vs PDL + 32 KB pre-stage: 82.98 vs 80.98 µs. `78cb3f9e`.
- PDL-launching the pooler (mode 1 or 2): +4..+9 µs in-layer. `:952`.
- Router fused into the pooler: already dropped at ≤ ~0.5 µs. `BACKLOG:65`.
- mkw128 in this layer: 1.0633 / 1.0417. `c22652a7`.
- WV9 15136 at T128 full (0.9717), 14848 at T8 full (0.9904) and T256 sliding (0.9986). Same lab.
- SL2 push+UNR at T1 sliding: slower than the r3 fork (attn 1.016). `1aeb0cf4`.
- Last-CTA combine (`fz` as MoE built it): bs256 380→590 µs on the MoE problem. Do not flip the layer's `fz` bit to "try it". `moe NOTES:1543` [audit 10-27: was "1506", the check table].
- Projection bandwidth kernel aimed at the IDEAS_decode 1.5–3.1 TB/s claim. O3b measured 3.90–4.22 TB/s marginal and a ~4.3 µs launch tax. `BACKLOG:40`.
- Packed f16x2 exp. `BACKLOG:79`.
- WV9 consumer fence removal (NOFC). `BACKLOG:79`.
- Unfenced wsk (FA's CUDA) inside the layer. Use the fb/fc fenced body.
- Stacking mkw and wsk as two modules. ~44 s on a 213.8 s prepare. `NOTES.md:131`.
- Raising `PREP_FAILSAFE_S` above 290. `NOTES.md:68`.
- lskc `o` at the WK tiles that lost in `7aec9601` (1.13–2.6× at K=1024). A new tile is a new row, not a retry of those.
- r20 Fh at prefill-sized token counts (1.50–1.69× slower). `a8a0cda8`. Different problem, same engine.
- Treating Triton `cuFuncSetAttribute` INVALID_VALUE, or the 0062 capture mallocs, as device faults.
- Quoting o10k's check 1.838× or o11a's check 1.833× as the board score. The rows are the scored jobs 1.794× and 1.8253×.
- Consumer-side B1 recompute of `_boundary1`, and treating job 0559's 10–44 µs removed-ideal gap as a K4 ceiling. Skipping `_boundary1` with wrong outputs changed the downstream work. `_boundary1` itself is ~4.6 µs. Superseded by Lead 1 (O1 two-accumulator, no redundant reads) on the Opus large-T thread. D-RF-B1RM. Do not reopen.

## REVISIT

1. **Paired o12b vs o11a on one node, 12 scored shapes, ctx 80000.** This is the only measurement that can accept or reject the decode port of fenced wsk plus t32s/t256s. Cross-node scores are 1.8136 and 1.8283 around a 1.8253 row, and the absolute geomeans are 0.987 and 0.981. Trigger: H200 slot 2b. Bar already set: geomean ≤ **0.99**. Driver: `problems/decode_layer/o15/h200_ab_scored.py`. If B1 regresses, split the three o12 parts (o11b is off; remaining suspects are wsk and the two attention rows). `NOTES.md:666`.
2. **H200 soak + memcheck/synccheck of o12b before any submit.** Local gate is ALL OK (`o15/gate/o12b`, 19:23 UTC). Racecheck on this file died in the tool (0080/0081). Memcheck of o11a's mkw+WV9 passed (0082). Trigger: the VM is up and the slot is exclusive. Commands: `NOTES.md:236-262`.
3. **Small-batch MoE inside the layer, after r21 or r21k wins on the MoE board.** MoE is the large share of d16/d32 (backlog: 58% at d16s/d32s). wsk already lost bs 8–64 on the MoE problem (`7ad9029c`). Expected gain is whatever that race clears at ≤ 0.97 paired, times the MoE share of those decode shapes. Trigger: a MoE adopt. Cheapest decode step: one paired in-prepare row at T1/T8/T16/T32, not a new generator, and only if prepare stays ≤ 290. Do not stack it on top of a T256 wsk module without deleting the other.
4. **W3: why t1f and t16s win attention-only and lose in the layer.** Attention cuts of 1.36 µs and 0.5 µs disappeared (t16s got 0.8 µs slower). Suspects: PDL entry and the o stage. The L2 prefetch stream is already off at buckets 1 and 16. Expected ≤ **+0.13%** decode. Cheapest measurement: the cheap-model item in `problems/attention_decode/NOTES.md` ("W3"). `NOTES.md:201-217`.
5. **T128 wsk only with a live paired A/B ≤ 0.97 on both scored layers.** Local A/B already rejected it. MoE Fh does win bs128 (−6.4% vs the hybrid on the H200). The layer is a different traffic mix, which is why mkw128 lost (1.06/1.04). Trigger: the o12b A/B is done and there is prepare headroom (o12b already used 235 s). One lab row, not a freeze. `NOTES.md:131`, `NOTES.md:602`.
6. **D8 / K=1024 lskc for `o`, only with tiles that did not lose in `7aec9601`.** The o11a review's +1.1% was ~0.99 per shape and missed 0.97, and the WK=8 in-layer probe was 0.9859. Trigger: a bf16 tile that beats plain `o` by enough that 1/0.97 is plausible, then one decode paired row. `NOTES.md:18`, `NOTES.md:651`, `NOTES.md:664`.
7. **Scale-index compression on the MoE bytes inside the layer (M10) — DISPUTED.** DeepSeek keeps 5-bit (−4.17% expert bytes ≈ +2.0–3.0% decode); Grok drops it (ceiling ≈ +1.9% MoE, inside CI). Trigger: the full kernel ≥ 3% faster at **both** bs16 and bs32 with the real unpack, decided by the MoE H200 probe; decode feels it only while the expert stream is the limiter [audit 10-27: was "Same trigger as the MoE KB: verifiers agree, then a loads-only probe"]. `BACKLOG:55`, `VERIFY_bundling_deepseek`, `VERIFY_bundling_grok`.
8. **Real sm_90a sanitizer of the SL2 port (t32s) and WV9 `pf` (t256s).** Local sanitizers were 0, with a firing control. Attention job 0071 covered the same transforms on the attention problem. The decode file has not had that H200 pass. `NOTES.md:180-185`, `:218`.
9. **Fence-half cost of wsk in-layer.** Coop is free on the MoE problem (`940fe6ba`, ≤ 0.2 µs). The fence is unmeasured in the layer. Low expected gain. Only if the o12b A/B says wsk is otherwise a win and someone wants the last 1 µs.
10. **np2rr (`_route_split` removal at T ≤ 16), closed 10-28 on the v2a stop line.** Trigger to reopen: a cheap explanation and fix for the MoE growth (+1.7 / +3.6 µs at T 8 / 16 with token-major partials) that brings d16-sliding MoE within 1 µs of np2w. Only then is v2b (router stages first + routing warp; ceiling ~+1 to +1.5 % weighted, KernelLab 10-28l §3) worth a box round. Rows D-RF-NP2RR, D-RF-NP2RR2A. REVISIT 2026-10-29 (Yannic's early expert stream, KernelLab 29d md5 75386915): L2 prefetch of experts during the pooler belongs to the closed fill-the-HBM-idle family. A pre-wait smem ring fill with early ids is worth <= ~0.5 us per shape (~+0.27 % weighted), because the cooperative MoE only gets onto the SMs ~0.4-0.5 us before K5 ends. Router-first costs ~+1 us on K5, not the +6 us seen with tail-placed routing. The open blocker is the MoE growth (Problem 4): Opus stamps job opus-p4-stamps (np2rr_p4/), KernelLab suspects the rstd prologue (l.8596-8608) + per-pair rstd lookups.

## Lessons / rules learned

- **One prepare deadline, admission before the build, not after.** Kimi's o9i blocker: a late failure at 1.12–1.15× slow-node reached 301–309 s. o9j admits on remaining time. Mandatory builds first. Optional routes drop. `:604`.
- **Failsafe stays 290. Deadline on o11a is 250; o12 moved the deadline to 265 for wsk and left the failsafe.** Do not add a second big module (mkw + wsk) onto 213.8 s. `NOTES.md:68`, `:131`.
- **o11a math that actually cleared the bar:** mkw256 at 0.8839 / 0.9321 and WV9 T256 full at 0.9498. 0.9717 did not. The constant people keep quoting is 0.97. `NOTES.md:28-37`.
- **An attention-only ratio ≤ 0.97 is not a layer win.** t1f was 0.931 alone and 1.002 in the layer. o12a's second bar is layer median ≤ 1.000, with a 95% CI. `:158-163`, `:193`.
- **Cross-node geomeans cannot settle ±1%.** o12 1.8136 and o12b 1.8283 vs o11a 1.8253, while absolute time moved the other way because SGLang moved. `NOTES.md:666`. Threshold: 1% typical, 2.5% tail. `NOISE_LEDGER:38`.
- **`fz` silently clears DF** unless df is passed. Do not flip the bit in a port. `NOTES.md:64`, `BACKLOG:44`.
- **mkw_split stays non-PDL.** It sits between row-norm and cold K1. `NOTES.md:63`.
- **Consumer WAR fence is required** on wsk even when SASS looks ordered. The layer port must copy the fenced body (`WSK_PFENCE=1`), not FA. `NOTES.md:635`.
- **Cooperative launch is free and is what makes the grid a contract.** MoE lab `940fe6ba`. A refusal inside capture invalidates the capture, so the prepare sweep has to happen first. That sweep is why o12b exists. `moe NOTES:143` [audit 10-27: was "105-111"].
- **Cold Marlin JIT must not be reachable from prepare.** o10k filters Marlin out of the fallback chain and does not touch SAFE_PLAN as a reference compile. A disk-cache probe can false-positive. `NOTES.md:548-552`.
- **Racecheck can fault this file inside the tool** (`0080`, `0081`) and then poison the context with `CUDA_ERROR_ILLEGAL_ADDRESS`. Confirm with memcheck before blaming the kernel. 0082 passed. `NOTES.md:105-107`.
- **Host sanitizer noise:** Triton `loadBinary` → `cuFuncSetAttribute` INVALID_VALUE, and cudaMalloc during capture when the caching allocator is off. Not device errors. `NOTES.md:107-109`.
- **Local sm_120 does not run a4 K1 at bs 256 or W128 at S=8.** o11a's local self-test compares the hybrid to fallback3 (worst rel 3.39e-4). The judge self-test was rel 0. `NOTES.md:66`.
- **Routing spills are a score bug.** 32 tokens per program → 255 regs → T32 sliding 0.947×. The fix is occupancy, not a new GEMM. `:1299-1303`.
- **DFL NOPOLL must fail closed.** With the check off, the layer failed 14 cases. `:302-303`.
- **Graph timing, cold L2, fresh inputs.** Eager times and warm L2 have picked the wrong winner on this row before (the glue T≥16 sweep was masked by the routing join). `:1308`.
- **Overall rank is this file.** A MoE-only or attention-only submit does not move it until the route is ported. `BACKLOG:96`.

## Agent context

### Early layer (2026-10-23 → 10-24): glue, int2, final, round 2

Folder `problems/decode_layer/`. End of that stretch: round-2 check A at **1.461×** (`537aa759`), pfa dropped, fuse_boundary dropped, routing spill fixed. Then o8a scored **1.686×** (`d31ad0dd`). Fuller log: `NOTES.md` from `:1168` and the check log `:1269`.

Resume: do not put pfa or fuse_boundary back. The MoE sibling's fused experts are the reason Marlin left the timed path.

### o9 / o9i prepare admission (2026-10-25)

Folder `o9/`, `o10/` started. Best plain `cand_o9i_frozen.py` check `0ce7724f` **1.7146×**, prepare 184.4 s. Kimi o9i review NEEDS FIX on fallback prepare (301–309 s). Fixed by `o9/make_o9j.py` before o10 was checked. `:604`.

Resume: every new optional build goes through `_admit`. A lab that compiles extra kernels is not the score of the frozen file (o11a's lab scored 1.84757× because it still built the rejected configs).

### o10 C1 edge and o10h (2026-10-26, round 12)

Agent 11:40–17:00 UTC. Folder `o12/` (the round-12 folder, not the later o12 candidate). Frozen `cand_o10h_cz_frozen.py`, scored `f4197fef` **1.734×**. The hi/lo fix is a correctness adopt. G-2 showed the c1-only cost at about 0.4–0.8%. `:351-442`.

Resume: the KEEP edge at short-context B32/B33 full is closed in o10g/o10h. Do not "speed up" C1 by relaxing the score compare.

### o10i r18 port and o10k Marlin guard (2026-10-27 morning)

o10i: `6ae1ab0c` **1.8054×**, r18 MS block, Kimi-era reviews of the MoE file were already CLEAN. o10k: Grok 4.7, md5 `1b5a2e4a`, scored `50a62b8b` **1.794×**. The 1.838 check and the 1.794 score are different nodes.

Resume: fallback chain must not name Marlin unless Marlin is already warm. `lru_cache` currsize is not a reliable "already compiled" bit on the judge. `NOTES.md:552`.

### o11a port (Grok 4.7, 2026-10-27 14:20–19:54 UTC)

Folder `o14/`. Generator `o14/make_o11a.py`. Adopt list is exactly `mkw256,wv9t256f`. This is the board. Thread: [Grok 4.7: decode port o11a (r19 MoE + r11 WV9)](t3-thread://v1/thread:delegated-task:command%3Amcp%3A9e2ab479-8caf-4e95-8734-2f9e7873c3ab%3Adelegate-task%3Agrok47-decode-port-o11a-2026-10-27-r1) (completed). The same thread continued into the o12 integration; the frozen o12 files and the `dff373ef` / `b1f590ec` checks are that work (`NOTES.md:665-666`).

Resume: regenerate with the command in `NOTES.md:10-12`. Do not hand-edit the WV9 string. Do not add D8, mkw128, or the rejected WV9 ids. H200 memcheck of the adopted routes passed (0082); racecheck did not run to a verdict.

### o12 attention rows (Opus attention agent, ~18:00–19:00 UTC)

Generator `o15/make_o12_att.py`. Lab `1aeb0cf4` on o11a: adopt **t32s, t256s**. Reject t1f, t1s, t16s. Expected from those two rows ~+0.13% decode. Sanitizers local-only. `NOTES.md:135-220`.

Resume: freeze line is `make_o12_att.py <moe output> <out> --freeze --adopt t32s,t256s`. A new attention row needs both bars. W3 is the open diagnosis, capped at +0.13%.

### o12 / o12b integrator state

`cand_o12_frozen.py` and `cand_o12b_frozen.py` exist, both checked, neither submitted. o12b's local gate is the one later agents should trust for correctness (tests 13/13, nearby 7/7, stress rdy_bad 0, T256 sweep 843 sizes, worst rel 4.5e-4). The performance decision is the unrun paired A/B. `NOTES.md:224-226`, `:666`.

Resume: do not submit o12b on `b1f590ec`. Run `o15/h200_ab_scored.py` first. If the geomean is above 0.99, the row stays o11a.

## Rebase onto vjeux v157e (Opus implementation lane, 2026-10-27 23:05 → 10-28 00:27 UTC)

Folder `problems/decode_layer/rebase/`. REVIEW GUIDE + full evidence: `rebase/NOTES.md`; state: `rebase/HANDOFF.md`.
Upstream: vjeux/okc-2026 @ 3fa2f6b, `muse_decode_layer.py`, Apache-2.0 (license text carried in the file header).

| id | idea | variant / where | evidence | result | verdict | why | revisit-if | source |
|---|---|---|---|---|---|---|---|---|
| D-VJ-BASE | vjeux v157e unmodified + Apache header | `rebase/cand_vj_base.py` (4ecfc001) | judge `76f9e7766dcf469c` | **2.0784× [2.047, 2.110]**, prepare 99.7 s | reproduced (vjeux's own 2.0860) | — | — | rebase/NOTES.md |
| D-VJ-H1 | sync hardening: non-aligned WS_JOIN (K1), consumer WAR proxy fences in MoE / sk2 / attention TMA rings (K2), cooperative launches with checked results + prepare sweep (K3/P1) | `cand_vj_h1a.py` (55157377) | judge `248bd7dc937543de` | **2.0866×**, prepare 85.7 s; coop + PDL accepted (mode 1) | ADOPTED | synccheck MoE tiny 11,136 errors → 0 (H200 0003/0004) | — | NOTES "Resolved on the H200 dev box" |
| D-VJ-NP1 | + frozen tuner picks, prepare deadlines with per-component fallbacks, bucketed picks for untuned T, MoE-vs-Marlin and fused pooler/router self-checks, env knob pinned | **`cand_vj_np1_frozen.py` (eb7250df)** | judge `bdc0c72164684603` | **2.0695× [2.038, 2.101]**, 13/13, prepare 94.9 s; H200 gate 47/47, soak ALL OK, forced-fallback gate 47/47 | FROZEN candidate (not submitted) | +13.4% vs the 1.8253 row; 4 judge samples of these paths average 2.077 | — | REVIEW GUIDE |
| D-VJ-COST | hardening cost, paired on the H200 (`ab_vj.py`) | base vs frozen / h1b vs no-fence / no-coop / live tuner | H200 0060 / 0036 / 0037 / 0038 | 1.0061 / fences 0.26% / coop 0 / frozen = tuner | accepted | below the 1% judge band | — | NOTES "Paired A/B" |
| D-VJ-K5 | attention role-paired `__syncthreads` → non-aligned `barrier.sync 0` (plain, and `__syncwarp`-bracketed) | lab variants | H200 0034/0041/0042/0050 | barrier report gone, **wgmma-sequence errors appear** (none in base / no-K5) | REJECTED | trades a benign report for a worse one | a restructured role split (named barrier per role pair) with its own review | NOTES "Racecheck"/synccheck table |
| D-VJ-V18 | bf16 hybrid v18 kernels at T128/256 | `rebase/v18_probe.py`, `gemm_probe.py` | H200 0029/0035 | qkv@128 0.82, o 0.88–0.92, un 0.94 (component); ≈ +0.4% geomean | NOT ADOPTED this round | 7,193-line MIT module, +66 s prepare, needs the same sync audit | a lane that audits v18's TMA kernels | NOTES "Extras" |
| D-VJ-NN | cuBLAS NN layout (transposed BF16 copy) at T > 32 | `rebase/nn_probe.py` | H200 0045 | only unpooler@128 0.94; pr / qkv / o no gain at scored sizes | REJECTED | ≈ +0.1% geomean | — | NOTES "Extras" |
| D-VJ-OURS | our F-d attention, r19/r20 MoE, lskc 12-bit as rebase extras | H200 #3 RESULTS.md | — | vjeux faster on every shape / already 12-bit | REJECTED | — | — | NOTES "Extras" |

Lessons:
- **synccheck "Divergent thread(s) in block" on warp-specialized kernels** = a whole-CTA barrier (`__syncthreads` or a
  named barrier counting all threads) reached from different PCs by different warp roles. In vjeux's MoE (WS_JOIN) the
  non-aligned `barrier.sync` fixes it cleanly; in vjeux's attention (role-templated `segment<>`) it made synccheck flag
  wgmma PC mismatches instead, so there it stays upstream. The tool's "launch failure" after such errors is its own abort.
- **compute-sanitizer on vjeux's file:** run one route per process (`rebase/san_vj.py`, `san_att_cases.sh`); racecheck
  reports every mbarrier / TMA / counted-named-barrier handoff (false positives, same in base) and crashed on sk2.
- **vjeux's layer is not replay-deterministic** (float-atomic split-KV merge, small MoE builds): soak with a
  reference-check criterion (`rebase/soak_vj.py`), not bitwise equality.
- **Judge prepare is compile-bound** (≈ 75 of 95 s); the dev box's cold cache took 304 s (nvcc + cold Marlin JIT).

### Rebase extras under the noise-aware A/B protocol (2026-10-28 00:39–00:58 UTC, lab only; frozen file untouched)

Dev box okc-h200p, 6 blocks per arm (fresh process + prepare each, AB/BA alternating) + A/A (frozen vs separately built
copy), `dev/tools/abstat.py`. Details: `problems/decode_layer/rebase/lab/AB_RESULTS.md`.

| id | idea | evidence | result | verdict | revisit-if |
|---|---|---|---|---|---|
| D-VJ-V18AB | v18 kernels (MIT) for qkv / o / unpooler at T 65..256 on top of the frozen rebase | H200 jobs 0090–0107 (+ gate 0110, soak 0111) | geomean **0.9931 [0.9921, 0.9941]**, A/A band ±0.17%; verify 16/32 shapes −1.8…−2.7% vs A/A; T ≤ 32 shapes untouched (residuals inside the per-shape A/A spread) | **REAL WIN (−0.69%)**, not yet ported (sanitizers of qb_kernel / ol_projection / rl_early_projection pending; ~+66 s judge prepare) | port next round behind a prepare deadline, then block A/B + exact-file check |
| D-VJ-NNAB | transposed BF16 unpooler (cuBLAS NN) at T 33..128 | same jobs | 0.9998 [0.9991, 1.0005]; T128 −0.3/−0.4% | NOISE overall; superseded by v18 at T128 | — |

### np1b: inherited MoE WGS fixes (2026-10-28 01:16–01:52 UTC; from Astra's MoE review, findings 1–2)

| id | idea | evidence | result | verdict |
|---|---|---|---|---|
| D-VJ-K6 | `fence.proxy.async.global` on the WGS xA / xB generic-store → release/acquire → TMA-read handoffs (writers before their release barrier, x-producer after its acquire) | `rebase/cand_vj_np1b.py` (5e530be3); judge `d0f244ec08ab45af` **2.0721×**, prepare 93.9 s; H200 gate 47/47, changing-input soak ALL OK, synccheck / memcheck 0; block A/B vs np1 NOISE (1.0008 [0.9997, 1.0019], A/A ±0.15%) | correctness fix, no measurable cost overall (one marginal per-shape +0.2% at verify-32 sliding) | ADOPTED (np1b) |
| D-VJ-K7 | `wgs_range` returns empty ranges when a 384-token chunk has no local job (unset `S.jC[0]` read) | `rebase/lab/moe_empty_chunk.py` (M = 385, last chunk all-remote, after differently routed calls): np1 and np1b both correct on the H200 (the UB read was benign there); np1b memcheck / synccheck 0 | removes undefined behaviour for T > 384 | ADOPTED (np1b) |

Lesson: `.shared::cta` proxy fences do not cover global memory. A generic global store that a TMA (`cp.async.bulk …
.global`) later reads, even in another CTA after a release/acquire counter, needs `fence.proxy.async.global`
(writer side before the release; we also fence the TMA issuer after the acquire). Grep every `cp.async.bulk` whose
source is written in the same kernel.

### np2: v18 ported into np1b (2026-10-28 00:59–02:20 UTC)

| id | idea | evidence | result | verdict |
|---|---|---|---|---|
| D-VJ-NP2 | v18 ported into np1b: `rebase/cand_vj_np2.py` (4631f9f0, make_np2.py; MIT notice; lzma+b85 embedded source, sha-pinned; 150 s admission deadline; per-layer FP64 self-check; qkv / o / unpooler at 65 <= T <= 256) | H200 block A/B np2 vs np1b 0164–0175 (6 blocks + A/A), gate 0176 47/47, soak 0177 ALL OK, changing-input soak 0178 ALL OK, v18 kernel sanitizers 0120–0122 = 0; judge `92b0adf806cb471f` **2.0845× [2.053, 2.116]**, prepare 163.5 s; v18 bitwise deterministic (0181), per-call audit ALL OK (0183) | **REAL WIN geomean 0.9924 [0.9913, 0.9934]** (A/A ±0.22%); verify 16/32 −1.7…−3.1% vs per-shape A/A; T ≤ 32 shapes noise vs A/A | FROZEN candidate (np1b stays the submit candidate until the orchestrator decides) |
| D-VJ-NP2B | np2 with v18 embedded as PLAIN, TRIMMED source (no lzma / base85 / exec): `rebase/cand_vj_np2b.py` (37a33891, 762,004 B, `make_np2b.py`): 41 v18 definitions copied unchanged (dependency closure from the 8 prepare / run entry points of olayer, v10 tune, v14 qkv, cuBLASLt) + ~60 lines of glue replacing v18's version-wrapper chain | generator equivalence checks (strings, generated extension sources, bytecode); H200 0213 bitwise-equal outputs + same kernels at 576 / 576 (layer, m); 0214 / 0230 fresh builds: v18 cubins byte-identical, all other kernels SASS-identical; gate 0215, soaks 0216 / 0217 OK; A/B vs np2 NOISE 1.0007; judge `11b90b2da50a42df` **2.0987×**, prepare **97.3 s** (np2 163.5 s) | same kernels / numbers as np2, readable, prepare −66 s | FROZEN; reviews run on np2b |

Lesson: a change that alters rounding upstream of the router (v18's BF16 outputs) moves *which* tokens of a fixed input
sit at a near-tie, so the queued-replay soak's id-flip counts move between shapes (0 → 252 / 320 on verify 16 / 32
sliding). Judge the flips by reference.check on the flipped replays and by a changing-input soak, not by the count.

Lesson: when embedding public code that is too big for the file limit, trim it to the code paths actually used (Python
trace of every shape in range + an AST closure over module globals) instead of compressing it: readable for the
organizers' manual review, and prepare builds only what runs. Compare fresh builds by per-function SASS: cubin bytes
change with the build directory name (line info, anonymous-namespace tag).

### Fusion round Phase 0: roofline of np2b (2026-10-28 06:05–07:10 UTC; rebase/ROOFLINE_np2b.md)

| id | what | evidence | result | verdict |
|---|---|---|---|---|
| D-RF-ROOF | per-kernel roofline, 12 shapes (nsys + ncu PM sampling, bw curve, routing stats) | 0235, 0245 | lost vs 4.45 TB/s: MoE 12.9 %, attn 5.6, bnd1 3.1, bnd2 3.0, pr 2.9, qkv 2.8, route 2.4, un 1.8, o 1.1 (score if recovered) | the table that decides fusions |
| D-RF-ABL | glue kernels: work skipped (NP_ABL) / kernel removed (NP_ABL_RM), persistent buffers, output check OK | 0236, 0251, 0253 | removal: bnd1 +2.74 %, route +2.80 %, bnd2 +3.35 %, all three +9.42 %; work-only ~2.0–2.2 % each | upper bounds; a fusion keeps a grid reduction (~1–1.5 us) |
| D-RF-MOE | MoE phase stamps (vjeux DBG, -DOKC_DEBUG=1 lab build) | 0252 | routing tables 1.8–2.8 us every shape; WGS gather 2–4.6 us; final combine 4–6.5 us at T >= 128; phase-A spread 11–16 us at T >= 128; phases stream 3.6–3.8 TB/s | OP1 (structural, shared with the MoE lane) |
| D-RF-QKV | sk2 qkv 96 CTAs (0.73 waves) at T <= 32 | 0235 | 10 us vs 7.5 us curve; sk2 ~30 GB/s per SM | OP3 (needs stream-K) |
| D-RF-WAVES | NewCUDA-5 "just above a wave" | 0235 ncu waves | none in np2b | rejected as stated |
| D-RF-NP2C | np2c = np2b with the 11 K2 read-only consumer fences on NP_READ_PROXY_FENCE (empty on CUDA 13.0) | make_np2c.py, ef265935; fence count 0263 (sites gone from SASS), gate 0260, soaks 0261, sanitizers 0264 / 0265 | block A/B vs np2b **REAL WIN 0.9971 [0.9955, 0.9986]** (0262), T1 / T8 / T16 −0.3…−0.9 % | ADOPTED as the next base |
| D-RF-PF1 | L2 prefetch from a 1-CTA kernel on a forked graph branch (o during attention, pooler during bnd1) | lab/v_pf.py, 0284 | −11.9 % / −28.8 %: 1-CTA bulk prefetch ~0.2 TB/s; the cooperative MoE launch waits for the concurrent kernel | REJECTED as built; follow-up = prefetch from the sk2 CTAs' own PDL window (0293) |
| D-RF-PF2 | PDL window of the sk2 kernels: BFP_PDL_N 4 / 16, L2 self-prefetch 8 / 32 stages | lab/make_skpf.py, 0293 | −0.84 / −1.66 / −2.76 / −4.84 %: qkv (first kernel) and the latency-bound _boundary1 slow under the extra DRAM traffic; pr gains 1–1.7 us only with more smem stages | REJECTED: HBM-idle windows under latency-bound kernels cannot be filled; glue time needs fusion |
| D-RF-F2 | _boundary2 in the unpooler sk2 epilogue (np2d; cooperative 128 CTAs, grid barrier) | make_np2d.py; 0315 / 0316 (v1), 0335 (v2) | correct; v1 −10.8 % (shared-memory atomic contention), v2 −2.23 % (latency chain moved into 4 consumer warps per SM after the GEMM tail) | REJECTED |
| D-RF-F1 | _boundary1 in the o-projection sk2 epilogue (np2f = np2d + F1; 256 CTAs, two per SM) | make_np2f.py; 0335 | correct; −4.77 % together with F2 | REJECTED |
| D-RF-PDLX | per-boundary PDL above T 32 (glue / MoE / split-K) | lab/make_pdlx.py, 0314 nsys spans | NOISE: −0.10 / −0.04 / +0.09 % (A/A +0.10 %) | REJECTED: no measurable gain from the full edges at T >= 128 |
| D-RF-NP2DE | np2de = np2d with NP_READ_PROXY_FENCE empty (no asm) on CUDA < 13.4 (prefill 0283: the empty "memory" asm cost 5.2 %) | make_np2de.py, md5 c6b4791b; site audit: every release is a "memory" compiler barrier (bar.sync / __syncthreads / __syncwarp + mbarrier.arrive asm) | queued: 13.0 SASS arrive check + 6+6 A/B vs np2d | PENDING |
| D-RF-NP2CE | np2ce = np2c with the empty read-only fence on CUDA < 13.4 | make_np2ce.py, md5 4c63515f; 0354 13.0 SASS 125/125 identical; 0359 A/B | NOISE 1.0011 [0.9999, 1.0023] | NOT FROZEN (identical machine code) |
| D-RF-PP | prefetch piggyback: extra prefetch-only CTAs (up to 1 per SM in total) in the SAME attention launch, issuing cp.async.bulk.prefetch.L2 of o's stream (12.6 MB) / + 16 MB pooler head; applies only at the 1-D sliding grids (decode 1 / verify 1 sliding) | lab/make_pp.py -> v_pp_{e,o,op}.py; 0374 spans, 0375 6-block A/B + A/A (±0.26 %) | REAL LOSS: e 1.0040, o 1.0047, op 1.0036; decode 1 sliding vs A/A +0.6 / +1.5 / +1.0 %. o with its whole stream in L2: 3.87 -> 3.63 us only; pr −0.48 us per 16 MB; attention +0.6 us from the empty extra CTAs, +0.9–1.6 us more from the traffic | REJECTED: sk2 at T <= 32 is not DRAM-bound (L2-resident weights barely help) and any fill slows the latency-bound kernel. Closes the fill-the-HBM-idle-windows family (0284, 0293, 0375); a megakernel's weight-preload mechanism has little to buy here |
| D-RF-PDLKV | ATTN7 OKC_PDLKV=1 (page indices + first K/V tiles before griddepcontrol.wait; GROKBOT 10-28b §4), ± the qkv sk2 triggering launch_dependents at entry | lab/make_pdlkv.py -> v_pdlkv / v_pdlkvq; gates OK; 0383 6-block A/B + A/A (±0.43 %); 0391 spans | REAL LOSS 1.0083 / 1.0061. The PDLKV prologue costs attention +0.7…+1.8 µs at T <= 32 (q / new k,v direct loads after the wait). The early trigger hides attention's prologue on sliding shapes (−0.2…−1.2 µs) but slows qkv by 0.2–1.3 µs | REJECTED |
| D-RF-NP2G | routing -> MoE prologue (R2M): top-8 in every CTA's prologue, pooler epilogue x' + per-token sums, rstd at the 9 SwiGLU sites | make_np2g.py md5 882eb6d0; local unit test + nvcc13 OK; gate 0389 OK; spans 0390 | −1.38 % weighted (every shape slower): MoE +3.7…+6.0 µs where _route_split was 3.7–4.4; pooler +0.55…+0.97; the WGS build is slower at T 128 / 256 too (+2.6…+4.4 µs, extra code) | REJECTED as built: routing on the MoE critical path delays FAST1's weight issue; same lesson as F1 / F2 |
| D-RF-QKSW | OP3 config sweep of the qkv sk2 at T <= 32 (vjeux's template as is): CL 2 / 3 cluster K-split with a DSMEM reduction (192–288 CTAs, 2–3 per SM, 256-k or 512-k stages), 8 consumer warps per CTA | lab/make_qk.py -> v_qk.py; local nvcc 13.0: 58–106 regs, no spills; 0395 nsys spans, outputs OK | every config slower at every T <= 32 shape. qkv incr decode 1 / 16 / 32 / verify 1: np2c 9.82 / 10.10 / 11.46 / 10.06; 8 warps 10.11 / 10.56 / 13.15 / 10.29; CL 2 (256-k, 72 KB) 10.91 / 11.14 / 15.14 / 10.93; CL 3 11.49 / 12.24 / 20.37 / 11.58. Weighted −0.65 … −2.21 % | REJECTED: more warps or more, shallower-ring CTAs lose (refutes the issue-bound idea); OP3's only remaining form is a 132-CTA stream-K with deep rings (bound: single-kernel DRAM ceiling at 28.5 MB is 3.79 TB/s, MEASURED 0245, i.e. ~7.5 vs ~10 us) |
| D-RF-QKSK | OP3 stream-K timing proxy: the same qkv sk2 config and per-unit work on 132 CTAs (one per SM) over contiguous (row block, stage) unit ranges, no fixup (wrong outputs, lab only; armed after prepare, else bf16_proj's route check disables sk2 for qkv) | lab/make_qksk.py -> v_qksk.py; 0414 nsys spans (grid 132 confirmed) | qkv incr 96 -> 132 CTAs: decode 1 10.21 -> 10.03, decode 16 10.14 -> 10.34, decode 32 11.36 -> 12.11, verify 1 10.05 -> 9.89 us | CLOSED: OP3's premise is refuted; the SM count is not qkv's limit. ~10 us = 3.79 TB/s single-kernel ceiling at 28.5 MB (7.5 us, 0245) + ~2.5 us fixed cost; a real stream-K cannot beat the fixup-free proxy |
| D-RF-RSWG | sk2 small-M register-sourced WGMMA consumer (Astra survey #2 / MERGED B2): W·Xᵀ with weight rows on WGMMA's 64-row M, tokens on N, 12-bit weights decoded straight into A fragments, X in an smem B ring | desk bound only (problems/decode_layer/rswg/BOUND.md) on v2bw4 7e60888d | o / pooler / unpooler already within 0.1–1.8 µs of the MEASURED single-kernel DRAM curve; qkv's 2.5–3.9 µs over is fixed cost (QKSW: more warps / CTAs per SM lose; QKSK: 132 CTAs no gain; PP: L2-resident o −0.24 µs) | **NOT BUILT**: ESTIMATED central +0.15–0.4 % decode (optimistic ≤ +0.8 %), below / borderline the +0.5 % bar with high risk. Astra's 0.5–2 µs per call is CLAIMED and contradicts QKSW / QKSK / PP |
| D-RF-GLUE | glue kernels at T <= 32 on many CTAs / shorter chains (base np2b): _boundary1 / _boundary2 as an 8-CTA cluster per token (1024 columns each, DSMEM all-gather of the row sums), _route_split as one CTA with a warp redux top-8 plus a 4-warp norm | lab/make_glue.py -> v_glue[_all/_b1/_rt/_b2].py; local unit test vs Triton exact / fp32-ulp (lab/glue_unit.py); nvcc 13.0 no spills; preflight PASS (94 kernels identical); 0431 nsys spans | every kernel slower at every T <= 32 shape: b1 +0.1…+0.7 us, route +0.5…+1.5, b2 +0.1…+0.9 incr; weighted −0.34 / −0.28 / −0.07 %, all three −0.98 % | REJECTED: the glue time is a fixed latency chain (PDL wait, one L2 round trip, two reductions, store drain), not per-SM bandwidth or the top-k; only removal helps |
| D-RF-NP2W | np2w = np2b + the skinny_tma_kernel WAR fix (dep OR of one register per slot load, redux.sync, arrive address + (dep & (M >> 31)); zero MEMBAR) | make_np2w.py, md5 f94e8b59fd6080533f379383e6506085; preflight vs np2b PASS (16 skinny_tma war 3–8 -> 0, 78 kernels identical, no spills); gate + soak + change soak 0444 ALL OK; 0445 6-block A/B vs np2b | NOISE 1.0013 [1.0009, 1.0017], A/A geo 1.0012 (±0.21 %); per shape vs A/A all noise except decode 16 full +0.26 % (uncorrected) | ADOPTED as the decode base (correctness fix, no measurable cost); not submitted (orchestrator) |
| D-RF-NP2RR | _route_split removed at T <= 16, v1: top-8 by the CTA that finalizes the LAST of sk2f's 32 router tiles (second-level mod-32 counter), pooler epilogue x' + per-(CTA, token) Σp² slots [cta][32], MoE (non-WGS) sums the slots for rstd before route() | make_np2rr.py md5 df0406ca; preflight PASS, KernelLab analyzer 0 unprotected (83 fence-protected pairs kept), sk2f regs equal; prepare RR check OK (worst rel 2.2e-3); 0493 spans | −2.10 % weighted: decode 1 −1.9 %, decode 16 −8.2 / −4.6 %, verify 1 −3.8 / −4.4 %. pr (sk2f) incr 16.2 -> 22.3–26.0 µs (+6…+10); MoE +2…+6.4 µs at T 8 / 16; the removed _route_split saved only 3.7–4.5 | REJECTED as built (v1). Causes (ESTIMATED from code + scaling): (a) top-8 sits on sk2f's TAIL (router stages run last), 1 warp per token per round, more at T 16; (b) every tile finalizer waits ~1 µs for the second-level atomic's return before its pooler epilogue; (c) cold pre-expert-norm loads in the epilogue; (d) MoE xpart reads are column-strided ([cta][32] read per token = 128 lines x 132 CTAs, ~35 MB of L2 traffic at T 16). v2 would need router stages FIRST plus a dedicated routing warp, [token][cta] slots and early norm loads |
| D-RF-NP2RR2A | np2rr v2a = v1 + token-major partial slots [token][cta] + pre-expert norm weights in smem from kernel entry + router bias prefetched at entry (make_np2rr.py v2a, md5 59519542) | preflight PASS (small MoE war = np2w, WGS identical, no spills); KernelLab 0 unprotected (86 protected pairs, the 4 fences kept); 0504 spans, same session as np2w and v1 | −1.31 % weighted (v1 −2.29 %): decode 1 +0.1 / +0.2 %, verify 1 −3.1 / −3.3 %, decode 16 −5.3 / −3.3 %. pr incr np2w / v1 / v2a: T1 16.3 / 22.1 / 20.7, T8 16.4 / 22.1 / 21.1, T16 16.2 / 26.0 / 25.0. MoE T1 30.7 / 30.4 / 29.9, T8 48.8 / 51.3 / 50.5, T16 70.7 / 77.4 / 74.3 | CLOSED 20:18 UTC 10-28 on KernelLab's stop line (GROKBOT 10-28l §3: d16-sliding MoE must be within 1 µs of np2w; v2a is +3.6 µs same-session, +3.1 µs vs 71.2). v2b not built; its ceiling was ~+1 to +1.5 % weighted. The pr tail grows ~+4.5 µs per top-8 round of tokens (1 warp per token: ~3 µs top-8 + ~1 µs counter atomic): tail-placed routing, which v2b would move off the critical path. MoE still +1.7 / +3.6 µs at T 8 / 16 (unexplained: rstd prologue round trips before route(), or the cooperative MoE now waits for sk2f's CTAs to drain instead of overlapping _route_split) |
| D-RF-NP2RR-P4 | np2rr "Problem 4": why the MoE grows when _route_split is removed (v2a +2.4 / +3.6 us span at T 8 / 16) | lab stamp variants np2rr_p4/make_p4dbg.py (p4_w / p4_rr: sk2f per-CTA start/end, _route_split, MoE per-CTA phases, one %globaltimer clock); job 0530, 12 cold replays | MEASURED: launch/drain ruled out (MoE enters 0.29–0.32 us after sk2f's last CTA vs 0.35 after _route_split). Growth = rstd prologue +0.45/+0.72 + route() +1.36/+1.79 (zero at T 1) + phase A +0.27/+0.37 + tail. route()'s part: the rstd loop assigns tokens to every warp incl. the FAST1 weight-issue warp, which then reaches route()'s barrier 1–2 L2 round trips late | EXPLAINED. Fix (ESTIMATED): frs after route() during the first weight wait, one-round-trip loads, FAST1 warp excluded -> residual ~0.3–1.0 us; v2b ~+0.7 % as is, ~+1.3 % with the fix (np2rr_p4/HANDOFF.md §4) |
| D-RF-NP2RR2B | np2rr v2b on gld_hw2: router stages FIRST in sk2f + dedicated routing warps (MT == 1 instances only; MT == 2 keeps consumer routing, +64 threads spilled there), v2a's [token][cta] slots + early norm loads, _route_split gone at T <= 16; P4 fix (MoE rstd in one round trip, FAST1 warp excluded, same summation order) | np2rr_v2b/make_v2b.py: v2b 2 warps (386f1532), v2b8 RR only T <= 8 (f28a4f22), **v2bw4 4 warps (7e60888d)**; 8 warps spilled at the 96-reg cap. Preflight PASS, WAR analyzer 0 unprotected, gate 0560 ALL OK; spans 0561 / 0565; A/B 0562 / 0566 (6 blocks + A/A, abstat v2.1) | MEASURED: P4 fix works (MoE -0.4…+0.6 us vs base; v2a +1.7 / +3.6). v2b (2 warps): paired 0.9997, REAL LOSS d16 1.037 / 1.024 (2 warps x 8 tokens outlast the pooler, pr +9 us). v2b8: paired 0.9959, REAL LOSS d16 1.011 / 1.007 (router-first order costs ~+1.8 us pr with RR off). **v2bw4: REAL WIN paired 0.9918 [0.9875, 0.9961]**, REAL WIN d1 / d1-q8 x sliding + full (0.969–0.989), no loss shape, T >= 16 NOISE | PROMOTED 06:47 UTC 10-29: cand_v2bw4.py 7e60888d. Gate 0567 ALL OK (gate_vj, soak_vj, soak_change); 0570 synccheck 0 / memcheck 0 device errors on sk2_kernel + moe_fused (census: routing-warp instance per case, 0 _route_split); SASS: moe_fused griddepcontrol.wait at entry, no load above it. **vs board np2b (0568): REAL WIN paired 0.9887 [0.9868, 0.9905]**, 10/12 shapes REAL WIN, no loss. REVISIT: T16 pr still +3 us (19.5 vs 16.3): more routing warps need fewer regs per thread (8 warps spilled) |
| D-RF-O1 | O1: _boundary1 deleted at T <= 8 (kernel_map O1, GROKBOT 29p): the o projection's epilogue writes bf16((1+w) a1 s) / bf16((1+w) b1 a) rows + 4 per-token partial sums; the fused pooler+router kernel (16-token instance) combines token g's rows g / g+8 with k1 = 1/rho(s1), k2 = k1/rho(a) (routing warps sum the partials after the PDL wait); no barrier. o1: _boundary2 recomputes s1; o1b: the routing warps write s1 | o1_nobarrier/make_o1.py: o1 f806b371, o1b ae66a636, o1c 8021de4b. Gates 0573 / 0577 ALL OK + soaks; spans 0574 / 0578; A/B 0575 / 0579 | MEASURED: near-tie ordered-id changes 10.5 % (sets ~2 %, worst judge gap 7e-4), error margins = v2bw4's. o1: NOISE paired 1.0014, REAL LOSS v1s (time moved: o+pr chain -2.1 us, _boundary2 +2.1 us, its pre-wait window is only the unpooler's epilogue). **o1b: REAL WIN paired 0.9938 [0.9913, 0.9963]**, d1 / v1 REAL WIN 0.974–0.986, no loss; costs left at d1s: o epilogue +1.76 us, fused +1.20 us | o1b = STACK ITEM (CI low end < 1 %); o1c (early loads) queued. T 9..16 not covered (32-row instance has no routing warps) |
| D-RF-STACK8 | Stacked decode candidate = v2bw4 + O1 (o1c: o epilogue / s1 inputs loaded early) + rw8 (router epilogue on the routing warps at <= 8 tokens; full rw lost d16: +2.5 us pr, REAL LOSS 1.021 / 1.013) + Grok's TG / FINPF (TINY MoE) | stack/make_stack.py o1c --rw8 --tg --finpf -> cand_stack_rw8_o1c_tgfinpf.py 0dbaf9eb; gates 0596 / 0600 + soaks; sanitizers 0599 / 0603 (T 1..16, sk2_kernel + moe_fused) clean; spans 0597 / 0601; A/B 0598 / 0602 / 0604 | MEASURED vs v2bw4 (board), paired A/A-corrected: o1b 0.9938, o1c 0.9931, rw8 0.9904, fb (o1c + TG/FINPF) 0.9906, **stack8 0.9875 [0.9857, 0.9892]** (CI low end 1.08 %); d1 0.938 / 0.941, v1 0.981 / 0.982; spans weighted +1.12 % | stack8 (0dbaf9eb) reviewed: Astra 2 P2 -> stack8b f26366b8 (MoE wgs_split empty-range guard; full O1 check). **stack8b 0608: REAL WIN paired 0.9884 [0.9875, 0.9892]** (CI low end 1.08 %), gate + soaks 0607, san 0609 clean (T 1..16, _boundary1 only at 12/16), spans 0610 +1.20 %; prepare 9.7 s cached (v2bw4 9.5). PROMOTED 10:38 UTC 10-29 (f26366b8) to the okc check beside a same-day v2bw4 baseline |
| D-RF-GLUELT | T >= 128 Triton glue: 2 or 4 tokens per program (interleaved loads, same 1-D reduction and num_warps) or _boundary1 maxnreg=64 (2 CTAs/SM) | lab/make_gluelt.py -> v_gluelt.py md5 903b0acc (fork of np2b); preflight vs np2b PASS, device code identical; 0462 H200 bit-exact + nsys incr, one session | t2 −0.03% all shapes / −0.24% on T >= 128 (b1 −1.4 µs at T=128 and +1.3 at T=256; route +1.8…+2.4; b2 +1.3…+1.5 at T=128); t4 −1.82%; occ +0.11% of which T >= 128 is −0.003% (b1 +0.8 µs at T=128, −1.0 at T=256, 8–10 spills). No A/B | REJECTED: multi-token under-fills T=128 and slows route and boundary2, already ≤1 wave; the 64-reg cap's spills cancel the T=256 boundary1 wave win. np2b and np2w unchanged |
| D-RF-B1PX | proxy of a _boundary1 1:n split into the T <= 32 pooler prologue: partial reads, dummy 64×T slice, one arrival counter (red.release + one ld.acquire spin), zeroed by o-proj at entry each replay | lab/make_b1proxy.py; preflight WARN (SASS diff only); analyzer 390 arrives and 0 L2 pairs both vs np2w, 17 fences identical; 0508 three-arm nsys. 0499's +41–91 µs was the 128-flag poll, not this row | removed +2.10% (+3.2…+4.2 µs at T <= 32). proxy − removed: T<=8 +5.8 / +6.3 / +13.1 / +14.1 µs; T=16 +21; T=32 +51. No timeout, no A/B | NO-GO: every T <= 8 shape is over the 1.0 µs gate. The single counter removed the poll; the reads and stores still cost more than boundary1 saves |
| D-RF-GFF | last-arriving K8 CTA does K9 (rho8, s2, rho5, hid); other CTAs exit; no grid spin; per-CTA slots summed in fixed order; counter reset by the last arriver | gluefold/v_fin.py vs v_rm.py vs cand_gld_hw2 (md5 408fee1e, unedited); preflight PASS (war 0, spills 0, T<=8 stays 2 CTA/SM); sm_120 smoke PASS; job 0535 whole-graph CUDA-graph medians (20 reps). 0529 was rc 96, worker restart, no spans | check OK (eager + graph, ctr 0, rel inside bounds). removed saves 3.5–5.0 µs. fin−rm MEASURED: T1 +50.2 / +49.8, T8 +235 / +234, T16 +956 / +958, T32 +1830 / +1824 µs (sliding / full). Cause: tid 0, once per token, dependent `__ldcg` over ncta slots (128 or 256). 50 µs/128 loads = 0.39 µs/load. The column loop was already the full CTA. No spin; ctr returned to 0 | NO-GO on a defective proxy. The +50 µs is the serial slot walk. Corrected measurement is D-RF-GFF2 |
| D-RF-GFF2 | same last-arriver fold, slot sum and columns spread across the one consumer CTA: coalesced `__ldcg` (S[t*256+c]), float4, T tokens across warps, T=1 uses all 8 warps | extension gff2_ (gff_ from 0535 left unused); smoke PASS 48 regs 0 spill; preflight PASS war 0 spills 0, T<=8 regs 62/69 and 2 CTA/SM; job 0552 (05:15:01–05:15:59Z, rc 0) | check OK, ctr 0. removed still saves 3.4–5.0 µs. fin−rm: T1 +21.3 / +20.6, T8 +128.3 / +128.5, T16 +435.5 / +435.4, T32 +833.4 / +835.4 µs (sliding / full). T=1 is 2.6 ns/element on 256 threads. T=8 is one warp per token | NO-GO. +21 µs at T=1 is the corrected full-CTA cost (two expf passes, unroll 1, latency-bound), and it scales with tokens per warp. Every T<=8 shape is still ~20× to ~130× the 1.0 µs gate. T-gating does not help. Structural: K9 is the last kernel, so its O(8192·T) elementwise output must be produced inside the call. A last-arriver puts all of it on ONE CTA, the same serialization failure as MoE M-FZ. Even an efficient single CTA pays atomic + slot round trip + 2 passes, so it cannot meet 1.0 µs at T=8. Do not reopen |
| D-RF-B1RM | removed-ideal skip of `_boundary1` at T=1 and T=8 (wrong outputs). Not a consumer-side recompute | b1cons/v_rm.py vs cand_gld_hw2 (md5 408fee1e, CUDA unchanged, 17 fences); job 0559-nw-grok-b1rm-spans rc 0, 2026-10-29T06:16:45Z–06:21:03Z, n=20 whole-graph medians | base−rm µs: T1 sliding 20.273, T8 sliding 44.143, T1 full 10.047, T8 full 36.689. Job 0508 fair K4 removal saved 3.2–4.2 µs. `_boundary1` itself is ~4.6 µs (4.6 / 4.4 µs under PDL) | CLOSED. Not a usable ceiling: skipping `_boundary1` with wrong outputs changed the downstream work and saved 10–44 µs. Superseded by Lead 1 (O1 two-accumulator, no redundant reads) on the Opus large-T thread. Do not reopen. v2bw4 is on the board at 2.1229× (rank 126 → 84); that is a separate promotion |

Lessons: (1) an ablation that skips a kernel's work must keep its outputs in persistent buffers: graph-pool memory of
a freed temporary can alias a later output (0236 route rows invalid: MoE fell to 5 us). (2) A kernel boundary with PDL
still costs ~0.7–1.1 % of score per glue kernel beyond its work (removal minus work-skip). (3) A single streaming kernel
reaches only 3.4 / 3.8 / 4.1 TB/s at 12.6 / 28.5 / 61 MB (0245): judge per-kernel efficiency against that curve, not
against 4.45 TB/s. (5) A glue kernel's latency chain does not vanish when it is fused into a GEMM epilogue: it pays only where it overlaps long work such as MoE weight streaming. (4) Never run a side-branch kernel beside the cooperative MoE launch: it waits for every SM.

## TRIED addition (19:59 UTC 2026-10-28): MoE-in-decode lane (Kimi K3.1, problems/decode_layer/moegap/, CLOSED)

| id | idea | variant / where | evidence | result | verdict | why | revisit-if | source |
|---|---|---|---|---|---|---|---|---|
| D-MOEGAP | "MoE is 9–25 µs slower inside decode than standalone at T ≥ 32" | matched-routing harness (exact captured xm / ids / weights) | H200 0401 / 0406 | in-layer MoE = isolated at T16/32, 2–5 µs FASTER at T128/256; the claim came from a byte fit with different routing | REFUTED | — | — | moegap/HANDOFF.md |
| D-WGSB | static WGS rebalancing table (wgsbalance) in decode | cand_moegap_wgsbalance / targeted (17 ≤ T ≤ 128) | 0417 / 0428 / np2b_targeted (abstat v2/v2.1) | aggregate NOISE; v2: a real LOSS at verify-32 sl q8 1.0079 (p 1.2e-7); the decode-32 sliding "win" is NOISE after the per-shape A/A correction | REJECTED | static cost tweak moves the tail, does not shrink it | — | same |
| D-DYNTAIL | dynamic tail scheduling: atomic tickets over whole 16-stage WGS units | moegap dyntail prototype | 0471 smoke + phase stamps | T=32 **118.9 vs 104.1 µs (+14.3 %)**; phase-A / B spreads worse at EVERY T ≥ 32 (T32 sl A 6.98 → 19.20 µs) | REJECTED | units far too coarse; loses the static cost model's balance; ticket serialisation | finer tail-only units (FA3 DynamicPersistentTileScheduler: claim one unit ahead, LPT, static head) — expected value ≤ ~1 %, low priority | dyntail_phase.json |
| D-LOADCTL | harness control: B = base + only the extra extension load | 0464 | abstat v2 corrected aggregate 1.0003, p 0.6, no per-shape REAL | extension loading is NOT the A/A-offset cause (the clone/capture order is: harness diag 0469) | CONTROL | — | — | moegap/HANDOFF.md |

## TRIED addition (20:13 UTC 2026-10-28): dense GEMMs at T 128 / 256 + dirty-L2 lane (Opus, problems/decode_layer/gemm_largeT/)
Full evidence: problems/decode_layer/gemm_largeT/HANDOFF.md (job ids). All MEASURED on okc-h200p unless noted.
| id | idea | result | verdict |
|---|---|---|---|
| G-1 | Better GEMM for pr / un / o at T 128 / 256 (ROOFLINE OP4) | standalone they already reach 80–94 % of the practical ridge (807 TFLOP/s cuBLAS peak, 4.3 TB/s); CUTLASS 4.5 sm90 builders (14 variants, DP / split-K / stream-K, clusters) slower everywhere; cuBLASLt exhaustive sweep within ~1 us except pr | REJECTED (no headroom standalone) |
| G-2 | In-chain penalty | dirty L2 lines from earlier kernels are written back during the next weight stream: +3 us per 8 MB dirty for cuBLAS pr / un (0410) | ROOT CAUSE |
| G-3 | Access-policy window (streaming) on cuBLAS nodes | copied into the graph node, no effect (TMA loads ignore it) | REJECTED |
| G-4 | Writer hints (evict_last / .wt / .cs) | halve the penalty at 16 MB, none at 32 MB; evict_last s1 survives the judge flush, next call's qkv pays (+0.5–0.8 us) | REJECTED (review risk + no net) |
| G-5 | discard.global.L2 of dead rows in the glue (P_o in _boundary1, P_pr in _route) | un −0.9, pr −0.5 us at T256; h discard / MoE scratch discards cost what they save | ADOPTED in cand_gld_h |
| G-6 | Pinned cuBLASLt FP32-out plans for pr at T 128 / 256 | 21.65 / 26.61 us vs torch.mm 22.8 / 28.3 standalone; in chain pr 26.9 -> 24.5, 33.5 -> 29.9 | ADOPTED in cand_gld_h |
| G-7 | cand_gld_h (np2b + G-5 + G-6) | A/B both orientations ~0.35–0.43 % (0.9966 [0.9950, 0.9982] / 1.0043 [1.0032, 1.0054]); judge check 95fec000 2.0960x (13/13) | CANDIDATE (orchestrator decides) |
Do not retry: CUTLASS builder GEMMs at these shapes; access-policy windows for cuBLAS; evict_last on long-lived activations (survives the flush).
Rebased (orchestrator 20:15 UTC): cand_gld_hw.py = h on np2w, md5 dec6073e; freeze form after reviews (Kimi, KernelLab: no blockers) cand_gld_hw2.py md5 408fee1e (dead D3 / h-discard paths and stale v18 comment removed; glue SASS identical; gate + soak OK). Not submitted alone: combined decode freeze.
REVISIT (lane closed): o at T256 (7.7 vs 5.3 us floor; idea: PDL edge attention -> o with weight stages before griddepcontrol.wait, ≤ 1–2 us ESTIMATED);
live dirty data s1 / h before pr (~+3 us), MoE scratch before un (~+3 us, needs a MoE-tail restructure). Details: gemm_largeT/HANDOFF.md.

## TRIED addition (20:21 UTC 2026-10-28): `_boundary1` 1:n split, lab proxy (Grok; agreed GO rule with KernelLab)

| id | idea | evidence | result | verdict | revisit-if |
|---|---|---|---|---|---|
| D-B1PX | `_boundary1` work moved into the pooler sk2/sk2f prologue: read the partials, compute and publish a 1/n slice, wait for all slices before the first x TMA | 0499 (128-flag serial-acquire poll, INVALID as a proxy: +41–91 µs from the poll itself) and **0508 (single counter, reset in-graph)**; outputs OK on all arms | removed-ideal **+2.10 %** (saves 3.2–4.2 µs per T ≤ 32 shape); **chain − ideal = +5.8 / +6.3 µs at T=1, +13.1 / +14.1 at T=8**, +21 at T=16, +47–51 at T=32; chain arm **−7.26 %** | **NO-GO** (rule: ≤ 1.0 µs at T ≤ 8) | the proxy is a full barrier plus 1024-float partial reads per token. A refined design (per-part readiness inside the x-part pipeline + o-proj atomics into 4 sums per token) could cut the T-scaling, but the T=1 floor (~6 µs, ~4 KB of partials) is essentially the grid-barrier cost (as F1/F2). ESTIMATED refined floor ~1.5–2 µs, still above the bar; low priority |

## TRIED addition (20:35 UTC 2026-10-28): T 33–64 nearby-shape "cliff" (Kimi K3.1, problems/decode_layer/nearby/, CLOSED at Decision 1)

| id | idea | evidence | result | verdict | revisit-if |
|---|---|---|---|---|---|
| D-NEARBY-CLIFF | np2w's speed vs SGLang (baseline.py) in the 33 ≤ T ≤ 64 range, where the m ≤ 32 fast paths end | paired SGLang-vs-np2w blocks, T = 24 / 32 / 33 / 40 / 48 / 64, sliding + full; nsys T=32 vs 33 | **minimum speedup 1.519× (T=40 sliding)**; correctness OK in all blocks. T 32→33 span +13.4 µs sliding / +41.7 µs full: dense +9.0 / +8.5, launch / PDL residual +17.1 / +17.7, MoE −11.9 / +10.0 (routing differs between generated shapes) | **NO FIX NEEDED** (rule: ≥ ~1.3× everywhere means negligible review risk) | Lesson: single local_check cases across shapes are noisy because generated routing changes MoE time by ±10 µs. The +51 µs "cliff" in job 0476 was partly that |
| D-O-PRESTAGE | attention -> o PDL weight pre-stage at T=128/256 (immutable weight tiles into the o kernel's own smem before griddepcontrol.wait; activations behind the wait, M-K3BUG) | Kimi desk check dev/research/o_prestage_desk_2026-10-29.md (2026-10-29): T128 = ol_projection, T256 = rl_early_projection (our own kernels, not cuBLASLt). Feasible by splitting the combined weight/activation loader | ESTIMATED +0.106-0.212 % decode; needs 1.82-1.89 us saved on EVERY affected call to reach +0.2 % | NO-GO (desk), not built. REVISIT only with measured evidence of a >= 2 us pre-wait window on these edges |

| D-L1-O7SPLITK | KernelLab L1 (model race): fold the MoE combine (S4 barrier + S5 final) into the T <= 8 unpooler, split-K, c_s in the epilogue, K9 sums the K partials | desk count problems/decode_layer/o7splitk/COUNT.md + handoff.py on the stack-spans nsys traces (v2bw4 + stack8b, MEASURED): K8 starts 0.9-1.7 us BEFORE K7 ends (its CTAs start as K7's non-final CTAs exit; prologue + 2 pre-wait weight stages run under S5) and lasts ~4.6 us regardless, so S5 is already hidden; only the grid barrier (0.8-1.0 us, 0252) is really removable, minus O7's own work and the lost overlap | ESTIMATED ~+0.5 us at T=1 and T=8 (+0.2..+1.3), ~+0.2 % decode; plain O7 row split loses at T=8 (+25-29 MB L2) | **NO BOX** (< 1 us bar). REVISIT if K7 leaves SMs free at T <= 8 so K8 can start early, or with a cheaper K8 (4.6 us vs 1.3 us floor) |
| D-FFPI-PORT | port of MoE FFPI (WGS final pass 2 from smem) to decode T >= 32 (problems/decode_layer/ffpi_port/make_ffpiport.py; cand_stack8b_ffpi.py on stack8b f26366b8) | local: preflight PASS, 92 kernels identical, WGS main loop byte-identical (21679 / 23696), war 2 = base sites, 0 spills | prepared; standalone A/B 0614 NOISE 0.9992 -> port NOT started | **CLOSED** (generator kept for a future WGS-final change) |
| D-T32-ROUTE-DESK | NEXT_LEVERS lever 4: d32 fused pooler + router + routing without _route_split (problems/decode_layer/t32route/DESK.md) | MEASURED: the 32-token fused instance runs 12 warps at 124 / 134 regs; a 13th warp caps regs at 128 per thread (4 warps on one SM sub-partition), hence no routing warps; fusing at T = 32 is +1.1 / +1.5 us vs the two launches (pickab v132, PIN_PICK); _route_split = top-8 + weights + lids + pre-expert norm (4.0 us, 0610) | ESTIMATED: A (routing warpgroup via setmaxnreg) +1.5..2.6 us, B (MoE-prologue top-8 + fusion) +0.5..1.6, C (MoE-prologue top-8, no fusion) +2..3 us = +0.04..0.25 % decode | desk only; recommendation: do not build at this size / risk; cheap first step if wanted: retune the fused MT=2 instance (t_bfpf vs t_bfp) |
| D-B2FOLD | NEXT_LEVERS lever 1: fold K9 (`_boundary2`) into the K8 last arriver (one last CTA does the slot sums, s2 on 1024 columns and the hidden output for 8192 x T) | probe problems/decode_layer/b2fold/probe_tail.py, box job 0615 (2026-10-29): last-CTA tail, median of 200 graph replays | MEASURED tail at T=1: 3.78 / 3.68 us hot (512 / 1024 threads), 5.31 / 4.42 us cold; at T=8: 14.46 / 8.93 us hot, 24.74 / 13.47 us cold. Today's `_boundary2` costs 4.7-4.9 us | **NO-GO** (rule: T8 tail < 1.5 us). Even T=1 eats the whole saving: one CTA cannot write T x 8192 outputs fast enough, and a polled grid wait is ruled out (D-B1PX) | only with a multi-CTA finish that needs no grid wait |
| D-MEGA-PARTITIONS | Yannic 10-29: the decode layer as 1-3 fused kernels (full megakernel; P1 [qkv+attn] \| [rest]; P2 [qkv+attn+glue] \| [MoE] \| [un+b2]; P3 [qkv+attn+o+b1] \| [pr+router+route+MoE] \| [un+b2]; (a) qkv+attention with early q/k/v readiness; (b) barrier-free MoE) | desk race + tie-breaks, dev/research/megakernel/: SYNTHESIS_2026-10-29.md, idle_budget_sonnet.md (MEASURED, stack8b trace), design_grok.md, design_kimi.md, tiebreak_opus_a.md, tiebreak_opus_b.md (+ CPU replay), prior_art_gemini.md; KernelLab 29ze | PDL already hides 6-13 us per shape (T <= 32). Tier-1 removable 9-29 us per shape = +9.3 % upper bound, ~0 at 2 us sync per fused edge. A spin-waiting kernel must be cooperative, so it loses PDL pre-staging. ESTIMATED (Opus, realistic / best): full 2.11 / 2.15, P1 2.10 / 2.13, P2 2.11 / 2.15, P3 2.12 / 2.15, (a) 2.131 / 2.150 (OP3 caps q/k/v-ready at ~8.6 us + fixups), (b) 2.126 / 2.148 | **NO BUILD** (all partitions about the board 2.1229; D-MEGA precedent: 2.0 us slower). The gap is inside the MoE (feed 3.84-4.05 vs 4.42-4.45 TB/s), and the next step is KernelLab 29ze §5.2's stream-decomposition probe | (a) only as a rider probe (q/k/v ready <= 8.0 us at d1 with gate +<= 0.3 us; handoff_probe_v2 T <= 0.5 us); REVISIT fusion if a measured in-kernel full-row handoff < 0.6 us |
| D-QKV-READY-R1 / D-HANDOFF-R2 | megakernel riders: R1 = qkv readiness proxy (today 96 owners vs Kimi 90/42 split-K vs strict priority); R2 = handoff_probe_v2 (in-kernel epoch flag vs PDL kernel edge) | dev/probes/feed_probe_2026-10-29/riders (run_all f5a80285), box job 0638, 2026-10-29 14:33Z; logs h200/results/feed_probe_2026-10-29/riders/ | MEASURED: R1 END0 8.35 us; Kimi q/k/v ready 10.08 (+1.73), strict 9.95 (+1.60, gate +5.18). R2 H_fused 0.768 vs H_pdl 0.512 us, S +0.256, T = +0.512 us; soak 2008 replays, 0 mismatches | **R1 NO-GO**: (a) qkv+attention early readiness is dead. **R2 not GO** (0.5 < T < 1.0): an in-kernel flag handoff is slower than a PDL edge, which confirms D-MEGA / D-MEGA-PARTITIONS | only with a handoff design that beats PDL by >= 0.5 us |
| D-NCU-PROJ | ncu stall attribution of the decode projections qkv / o / pr (sk2f) / un at T 1 / 8 / 16 on stack8d 1c738817: eager kernel_fn, judge-like inputs, cache control none + a cold reference, cross-checked against the nsys graph durations (problems/decode_layer/stack/ncu_proj/ANALYSIS.md) | box jobs 0646 (nsys) / 0647 (ncu), 2026-10-29 18:48-19:14Z; h200/results/s8d_ncu, s8d_nsys | MEASURED: ncu duration = SM-active window + a fixed 1.92-2.10 us in all 12 kernels (that alone explains the > 15 % xcheck flags on qkv / un); with it removed, every kernel is within 15 % of nsys. DRAM bytes are identical with cache control none / all. Exposed time over floor (us) T1 / T8 / T16: qkv +2.3 / +2.4 / +2.7 (busy-SM tail 0.8-1.0, issue 40 %, top stall wait); o +2.2 / +2.3 / +1.0 (DRAM 30 %, long_sb + barrier); **pr +5.1 / +7.1 / +6.8: mean-SM cycles and DRAM bytes flat over T, busy-SM tail 1.97 -> 4.00 / 3.73 us, nsys exposed +2.03 / +1.71 vs T1**; un +2.5 / +2.4 (ramp, top stall barrier) / un16 +3.2. ncu's gpc cycles / duration read 1.75-1.80 GHz, cause UNRESOLVED: the 10-27 logs show the lock applied with an idle 1830 read, so 'lock missing' is unproven. Ratios and the stall mix are clock-independent | qkv / o: no new lever (QKSW / QKSK / R1 / RSWG confirmed; lever 6 NOISE 0650). **pr: the T-dependent excess is a few-CTA tail = the routing / top-8 concentration** -> lever 5 revised (spread routing over CTAs at T 2..16, ESTIMATE +0.28 % realistic / +0.52 % best), gated on per-CTA end stamps first. un T <= 8: KernelLab L1 stamps decide | per-CTA pr stamps show the last CTA is NOT the routing / finalizer CTA (then the tail is elsewhere) |
| D-L2-FOLD-NSYS | KernelLab L2: nsys gap timeline at T128 / T256 for the routing -> MoE prologue fold (top-8 + rho into the MoE prologue) | 0646, stack8d 1c738817, 10 cold graph replays, sliding | MEASURED: visible gaps 1.22 / 1.22 us = A (_route end -> moe_fused start) +0.43 / +0.45 + B (moe_fused end -> cuBLAS unpooler start) +0.78 / +0.77; _route itself 5.15 / 6.38 us; rule result GRAY | **CLOSED (prologue fold at T128 / T256)**: only A (< 1 us at both) plus _route's time is foldable. B is a cuBLAS launch gap (PDLX: NOISE). D-RF-NP2G already measured the fold's MoE growth (+2.6..+4.4 us WGS at T128 / 256; every shape slower). Net ≈ +0.0..+0.05 % realistic | a fold that leaves the MoE's first weight issue undelayed (top-8 on spare warps while FAST1 streams) = a new mechanism |
