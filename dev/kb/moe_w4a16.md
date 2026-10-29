# muse_moe_w4a16

Written 2026-10-27 ~21:10 UTC by the Grok documentation lane. Numbers are copied from the cited source. Judge checks are cross-node (believe a single-check delta only above **2%**, tail 3%; `dev/research/NOISE_LEDGER_2026-10-27.md:39`). In-prepare paired labs are the trustworthy A/B. H200 dev-box runs are a different node from the judge. Local sm_120 (5070 Ti) is correctness only.

> **Audit 2026-10-27 (Grok-file review).** Bare `:NNN` citations below point into `problems/moe_w4a16/NOTES.md`; the r21 handoff prepended ~78 lines on 10-27, so every bare citation was re-anchored by content against the 21:40 UTC working copy (git `c3778ad`). Anchor on the job id / md5 in the same row when a line number matters. Audit changes are tagged `[audit 10-27: …]`; rows this audit added are tagged `[audit: added]`.

`h200/BOARD.json` pins this row to `cand_r19_fc.py` / job `9578a411` / judge 1.93, now through the byte copy `h200/candidates/moe_w4a16/board1027b/r19fc_cand_r19_fc.py` (sha256 `3e05a4f4…`) [audit 10-27: was "`h200/BOARD.json:24-32`", the pre-refresh pin]. That matches the live board below. The decode pin was refreshed in the same audit (see `decode_layer.md`).

## Current state

Live board (`okc leaderboard muse_moe_w4a16 --json`, 2026-10-27):

| | |
|---|---|
| Rank | 244 / 930 (243 ahead). Leader Abarbir12 **2.6196×**. `to_first` **1.3573** |
| File | `problems/moe_w4a16/cand_r19_fc.py` (md5 `7e0bf974e0e6c79fbde194302c82d191`; NOTES short `7e0bf974`) |
| Scored job | `9578a411f18646a5` **1.93×** (leaderboard prints 1.93; root NOTES **1.930× [1.901, 1.959]**). `value` 6968.03 µs. 9 attempts |
| Exact-file check | `5b993804feaf4d88` **1.928× [1.899, 1.957]**, 5/5, prepare 105.2 s (`problems/moe_w4a16/NOTES.md:712`) [audit 10-27: was 658] |
| What it is | r18_fc plus mkw hot/cold hybrid at buckets 256/512/1024 and one-pass W128 for bs 1025–2048. Buckets 1–128 unchanged |
| Reviews | Kimi CLEAN (`dev/research/kimi_presubmit_moe_r19fc.md`) and Grok 4.7 CLEAN (`problems/moe_w4a16/REVIEW_grok_r19fc.md`). Submitted (`NOTES.md:566-569`) |

`problems/moe_w4a16/submission.py` md5 `dded76ec66ac846ec5bda7cdba314030` is **not** this file.

Best candidate not on the board: **`r20/cand_r20_fc.py`** (md5 `06c8d8f01d680730ffd6bbef7a021610`).

| file | md5 (short) | check | score | review |
|---|---|---|---|---|
| `r20/cand_r20_fc.py` | `06c8d8f0` | `8bac3aa1cd0a4af0` | **1.9754× [1.946, 2.005]**, 5/5. bs128 211.6 µs 2.186×, bs256 268.5 µs 2.323×. Sweep on judge 91+181 sizes, worst 4.0e-4 vs r19. wsk prepare 46.4 s | Kimi + Grok fc-delta CLEAN (`NOTES.md:656-657`). **Not submitted.** H200 soak (item S) is the remaining gate (`NOTES.md:45-73`) |
| `r20/cand_r20_fb.py` | `a507374d` | `c66627ca60e141bb` | **1.9775× [1.948, 2.007]** | same kernel family as fc; fence+coop+WS_MINBS. Superseded by fc's prepare sweep |
| `r20/cand_r20_fa.py` | `82ac212a` | `e197b55008564161` | **2.0025× [1.973, 2.033]** | **Do not submit.** Missing `fence.proxy.async.shared::cta` on the consumer WAR (`NOTES.md:635`, Astra). FA/FB/FC differ by node noise; root NOTES mean ≈ 1.985× vs row 1.930× (`root NOTES.md:647`) [audit 10-27: was `NOTES.md:655`, which is the decode-row note] |

Three draws of one kernel: FA 2.0025 / FB 1.9775 / FC 1.9754. The +2.8% vs the 1.930 row is above the 2% MoE threshold (`root NOTES.md:647`). Still not a swap until the soak passes.

In-flight lanes (do not edit `r21/` or `r21k/`):

| owner | folder | goal | budget | state at KB write |
|---|---|---|---|---|
| Opus 4.5 / claude-opus-5-5, **stopped 10-27 ~22:00 UTC** | `problems/moe_w4a16/r21/` | fsk: fused split-K column strips for bs ≤ 64. One persistent CTA/SM, TMA producer + 16 mma.sync consumers. Base is r20_fc minus wsk/mkw in the lab | 2 checks used | **NO-GO as built.** r21b `aa9d638b156341c2` is slower at every bs1–32 (+1.7% to +10.7%); the loads-only path is 9–11 µs below the board, but the consumer costs +6.6–12.3 µs and the two-kernel combine 6.3–11.2 µs [audit 10-27: was "**No judge job id** in `r21/*.md`"; source `problems/moe_w4a16/NOTES.md:41`]. r21c `f0f80812fb394fef` triggered the agreed stop rule: F3 +8.5% to +32.8% vs B, combine regressed to 15.5–19.8 µs (`problems/moe_w4a16/NOTES.md:98`). Engine kept as a component; untested levers in `r21/HANDOFF.md` |
| Kimi K3.1 Pro, thread running | `problems/moe_w4a16/r21k/` | zgc: keep r20_fc GEMMs; K2 epilogue writes z and a grid-wide flat combine. Removes K3. Adopt only if paired ratio ≤ 0.97 | 1 of 2 checks used before 00:00 UTC | Lab `6356224d0e744ec0` passed 5/5 (timed path = exact r20_fc, 1.9716×). Every Z/B ratio is 1.13–1.35, so **all zgc buckets rejected** [audit 10-27: was "`r21k/NOTES.md:11-15` still says none yet / no candidate. **CONFLICT** (notes vs files). No check id"; source `problems/moe_w4a16/r21k/NOTES.md:18`]. Follow-up lab (B / rejected Z / F separate K3 / C2+C4 cluster K3) in local smoke; no second check yet (`problems/moe_w4a16/r21k/NOTES.md:26-30`) |

Scale-index compression (M10) is a separate verifying pair (DeepSeek + Grok), not an implementation lane. Status **DISPUTED**: DeepSeek keeps the 5-bit design (−4.17% bytes ≈ +2.0–2.6% MoE), Grok drops it (ceiling ≈ +1.9% MoE, inside CI) [audit 10-27: was "Status VERIFYING"; source `dev/research/ideas/BACKLOG_2026-10-27.md:55` and both `dev/research/VERIFY_bundling_*_2026-10-27.md`]. Decider: H200 loads-only probe at 256/192/160 B scale span (`problems/moe_w4a16/m10_probe/`); adopt only if the full kernel drops ≥ 3% at both bs16 and bs32.

## TRIED ledger

### Lineage (what actually moved the geomean)

| id | idea | variant / where | evidence | result | verdict | why | revisit-if | source |
|---|---|---|---|---|---|---|---|---|
| M-C1 | Fused 3-kernel NVFP4 MoE | `cand_tune1.py` | judge `71d70249eb764712` | **1.229× [1.211, 1.248]**. x-load serialization bug found after | REJECTED as shipped; bug fixed in C2 | serialized x loads | — | `problems/moe_w4a16/NOTES.md:1506` [audit 10-27: was 1417] |
| M-C2 | x-load fix, 3-op scale, adaptive tile, 62-variant sweep | `cand_tune2.py` | judge `8a9a84f4e8104117` | **1.571× [1.547, 1.594]** | ADOPTED into C3/F1 | first real fused win | — | `:1507` |
| M-C3 | + x L1 prefetch knob + cooperative single kernel | `cand_tune3.py` | judge `304f643c1aef4ac6` | **1.574× [1.550, 1.598]**. Cooperative path never won | ADOPTED table; coop path REJECTED | coop path did not win the sweep | — | `:1508` |
| M-F1 | Frozen C3 table, TUNE=False | `cand_tune3_frozen.py` | judge `b8e6315041e5495d` | **1.589× [1.565, 1.613]**. bs1 36.9 µs 2.10× … bs256 375.5 µs 1.65× | ADOPTED then superseded | first submit-shaped freeze | — | `:1509` |
| M-NW | BF16 post-norm weight stays BF16 (rules) | `cand_tune3_frozen_bf16nw.py` | judge `296cb7621caf47f3` | **1.578× [1.554, 1.601]** | ADOPTED as the rules-clean base | Kimi: storing BF16 weights as FP32 | — | `:1496` |
| M-R8 | K3 y-load hoist bug fixed; cp.async at bs128/256 | `cand_r8_f1cpa.py` | lab `a4e2cc35372e4944` **1.642×**; exact `22f682fdee9147f0` **1.635×** | both ~1.64× | ADOPTED | r5/r6/r7 self-test failed → silent Marlin ~1.00× | — | `:1477`, `:1657` |
| M-R11 | xs / register-ring table | `cand_r11_f3.py` | judge `1d9780b0f6f24c10` | **1.677× [1.652, 1.702]** | ADOPTED (F3) | F1 1.672, F2 1.660 were worse or noise | — | `:1811` |
| M-R14 | K2 prologue kept above `griddepcontrol.wait` + selective U2 | `cand_r14_fm.py` | judge `3c73ea2804d64be1` | **1.694× [1.669, 1.720]** | ADOPTED | ptxas had sunk W2 loads on sm_90 | — | `:1473` |
| M-R15 | 2 row-blocks / warp (RB2) at bs1/8/16/32 | `cand_r15_f1.py` | judge `6d87ac45ffac4ea3` | **1.746× [1.720, 1.772]** | ADOPTED | halves x-load work per weight byte | — | `:1469` |
| M-R17 | DFL lazy flush + a4k1L3 at 256/512 | `cand_r17_fe.py` | judge `0c5cbce7f30d48c7` | **1.796× [1.769, 1.823]** | ADOPTED (was the row; board then 1.741) | K1 releases per expert; K2 polls. Spill-free vs r16 DF | — | `:1182`, `:1184` |
| M-R18 | L13 dequant (9 int ops / word) | `cand_r18_fb.py` | check `e5a844c557104e52` **1.900×**; scored `388ba81a` **1.912×** later withdrawn for r18_fc **1.898×** (`c03d2023784f4176`) | +~0.10× over r17 | ADOPTED into r19 base | lossless; 2 fewer FMA-pipe ops | — | `:1001`, `NOTES.md:549` |
| M-R19 | mkw W128 hot/cold hybrid | `cand_r19_fc.py` | check `5b993804` **1.928×**; scored `9578a411` **1.930×** | **board** | ADOPTED | paired bs256 −33.7/−35.0 µs (−11%); bs1024 −277 µs (−31%) | — | `:753` |
| M-R20 | wsk Fh at buckets 128 and 256 | `r20/cand_r20_fc.py` | `8bac3aa1` **1.9754×** | lead, not the row | ADOPTED as candidate; soak open | warp-specialized wgmma, NC4 KS1 KPS4 S4 NT32 | submit after soak S | `:136` |
| M-MP6 | Designated phase-A finisher on PRMT WGS M=17..64 (`OKC_WGSDFIN=3`) | `push/cand_mp6.py`, md5 `dc43d263` | H200 0537 smoke OK; 0538 6 blocks + A/A: bs32 corrected **1.0327 [1.0306, 1.0348]**, p=2.1e-7; all other shapes NOISE | **REJECTED: bs32 REAL LOSS** | moving the finisher to the early stage-15 share costs more than it saves | do not retry without a different finisher mechanism | `problems/moe_w4a16/push/HANDOFF.md` |
| M-MP5 | SM-versus-work discriminator, war 5 DEBUG-only (outputs not read) | H200 0558, 2,640 records, bs128/256, 5 same + 5 fresh routings | fresh phase-A: SM pair corr 0.025/-0.066, CTA pair corr 0.414/0.627; all work features R2 0.015/0.031, CTA R2 0.461/0.693 | **SM placement REJECTED; static CTA-associated effect, feature cause unresolved** | default-seed token-stage association does not generalize; no MoE build follows (lane frozen at c1b) | KB-only; no dynamic/hybrid or token-cost candidate | `problems/moe_w4a16/push/HANDOFF.md`, box `h200/results/kimi_mp5/` |

### Routing, prefetch, launch tax

| id | idea | variant / where | evidence | result | verdict | why | revisit-if | source |
|---|---|---|---|---|---|---|---|---|
| M-PFD | L2 prefetch of own weights | pfd 1–8, per-lane or bulk, round 2 | judge lab `f9f17633f8aa4c82` | worse **3–13%** (bs16 K1 83.9 → 93.5 µs with p1l). Score **1.548×** vs F1 1.589× | REJECTED | extra traffic, not latency-bound | — | `:1582` |
| M-EVF | `evict_first` on weights | same lab | `f9f17633` | neutral to slightly worse | NEUTRAL / drop | no win | — | `:1583` |
| M-W2PF | Prefetch W2 into L2 during K1 | 8–48 MB | `f9f17633` | neutral at best (16MB@2 ties); 8–48 MB@0 worse | REJECTED | — | — | `:1583` |
| M-WARM | Cold vs warm L2 on 1–2 experts | LAB warmcold | `f9f17633` | warm only **5–10%** faster | REFUTED (latency-bound hypothesis) | in-SM / issue bound, not DRAM latency | — | `:1585` |
| M-SMS | Cut grid to 132/99/66/33 SMs | LAB smscale | `c59ef1f562db4cb5` | DRAM time and SM time add. At 132 SMs ~1.6 IPC; at 33 SMs ~3.4 IPC | REFUTED (overlap hypothesis) | prefetch depth cannot hide loaded latency | deeper ring was the follow-up; it became CPA | `:1597` |
| M-XLOC | Same 8 tokens on 8 experts vs distinct | LAB xloc | `c59ef1f5` | K1 59.8 vs 67.5 µs (~13% when x misses L1) | measurement | x reuse is real at tiny N | — | `:1603` |
| M-GATESS | Router / gate on a side stream | measured in the 10-27 idea round | backlog Do-not-repeat | neutral or worse; the join serializes | REJECTED | the gate is a prefix of the same dependency chain | — | `dev/research/ideas/BACKLOG_2026-10-27.md:78-79` [audit: added] |
| M-NULL | Routing built once per call (I5) | null-kernel measurement asked | H200 P1: launch+routing **2.6–5.4 µs** over an empty graph | cost confirmed; a build was not adopted | DISPUTED as a build | prologue must stay inside the timed call | only if a measured prologue cut is ≥ 1% and stays in-call | `BACKLOG_2026-10-27.md:52` |
| M-I4 | bs1 "165 tasks / 1.25 wave" | idea list | source read | bs1 K1 already uses 32-row tiles, **~660 tasks** | REFUTED | premise wrong | — | `BACKLOG:94`, `VERIFY_moe` I4 |

### K1

| id | idea | variant / where | evidence | result | verdict | why | revisit-if | source |
|---|---|---|---|---|---|---|---|---|
| M-CPA | cp.async smem weight ring vs register ring | r4 unrolled, then r5 compact | C6/C7 labs; adopted from r8 onward on large bs | deeper rings ruled out at bs ≤ 32 by A's sweep; CPA won at 128/256 after the K3 bugfix | ADOPTED at large bs | register ring wins small N; ring wins when bytes dominate | — | `:1610`, `:1616` |
| M-RB2 | 2 row blocks per warp | r15 F1, bs1/8/16/32 | `6d87ac45` **1.746×** | +2.8% vs r14 1.694 | ADOPTED | x-path was 15–20% at bs16/32 | — | `:1469` |
| M-KS8 | bs1 K2 KS8×RB2 (FA of r17) | 264-CTA grid | in-prepare −0.5..−0.8 µs four times; judge **+2.4 µs twice** | lost | REJECTED | 2 waves once ≥ 3 local experts | — | `:1191` |
| M-CR | Co-resident pipelined K1/K2 | r17 | in-prepare | **+4..+21 µs** | REJECTED | K1 at 1 CTA/SM costs 7–13 µs | — | `:1192` |
| M-RE | Eager per-task flush | r17 | in-prepare | lost (listed with the refuted set) | REJECTED | — | — | `:1193` |
| M-W13 | L1-allocating weight loads W1/W3 | r17 | in-prepare | **+2..+11 µs** | REJECTED | helps only a pure stream | — | `:1193` |
| M-A4-128 | a4k1 at bucket 128 | r17 | in-prepare | **+4.5 µs** | REJECTED | — | — | `:1193` |
| M-A4K1 | dequant-once K1 (KS2 RB2, ≤32-token tiles, 1 CTA/SM) at 256/512 | r17 FE `a4k1L3` | `0c5cbce7` **1.796×** | part of the adopted FE table | ADOPTED at 256/512 | not at bucket 128 | — | `:1389` |
| M-SPILL | r16 DF "release cost" was a spill | sm_90 regprobe | K1 bs256 **+11 µs with DF off**; 7 LDL+2 STL per super-step vs 1 LDL | the +14.7 µs was spill, not the MEMBAR | REFUTED | REL2 or bar.sync in the tail caused the spill | DFL is the fix (adopted) | `:1208` |
| M-I1 | bs256 cold K1 at 2 CTA/SM, dequant once | ncu of the kernel the profile runs | H200 P3: cold K1 **160 µs at 2.49 TB/s**, DRAM 52%, SM 54%, occ 24%, 128 regs, stalls = compute latency | premise not met | REJECTED | r20 Fh already beats the hybrid by 7.6% at bs256 | — | `BACKLOG:48` |
| M-I3 | Stage x once per task at bs ≥ 128 | ncu sector split | H200 P4: x = **19.2%** of weight L2 sectors; ~97% of stalls non-memory | — | REJECTED | below the 25% bar | — | `BACKLOG:49` |

### K2

| id | idea | variant / where | evidence | result | verdict | why | revisit-if | source |
|---|---|---|---|---|---|---|---|---|
| M-U2 | U2 ring unroll on every kernel | round 10 C1 | judge `4f7226a6f4204b68` **1.645×** | worse than F3 1.677× | REJECTED as "everywhere" | icache / code size | selective U2 was kept in FM | `:1850` |
| M-PW | Prologue-wait fix (loads stay above gdc.wait) | round 10 | C1 sweep called PW neutral; FM table kept PW on every register K2 | **1.694×** on `3c73ea28` | ADOPTED in FM | ptxas sink was a real bug | — | `:1473`, `:1473` |
| M-SK | K2 split-K / wave quantization | KS4, r12 stream-K | round 11/12 notes | KS4 **+2.5 µs**; stream-K **neutral** | REJECTED / NEUTRAL | does not close the K2 tail | — | `:1060` |
| M-K2-1 | K2 at 1 CTA/SM | r17 era | in-prepare | **+20.8 µs** | REJECTED | — | — | `:1093` |
| M-FL | FL1 / FL3 poll elision | r17 | in-prepare | DFX **+0.7..+1.3 µs** | REJECTED | — | — | `:1056` |
| M-IL | IL / IL2 inter layouts | round 10 C4 | `152ae053` timed M **1.694×**; in-prepare IL/IL2 neutral or slightly worse | no table change | NEUTRAL | — | — | `:1898` |
| M-K2ENG | Give K2 the wsk engine before K1 | idea I6 | verifiers | parked inside r20 stage 3 | UNTESTED as a redirect | do not time K2 before the K1 A/B | after fc is the row, one K2-alone column | `BACKLOG:47`, `VERIFY_moe` shortlist |

### Combine

| id | idea | variant / where | evidence | result | verdict | why | revisit-if | source |
|---|---|---|---|---|---|---|---|---|
| M-FZ | Fold combine into K2 (last-arriver, end of CTA) | r3 `fz` | judge `c59ef1f5` | **much slower**: bs16 127→158, bs32 172→221, bs128 295→485, bs256 **380→590 µs** | REJECTED | last CTA serializes the combines | a grid-wide combine that does not serialize (r21k zgc tested this and lost: lab `6356224d`, Z/B 1.13–1.35) [audit 10-27] | `:1543` |
| M-FZ2 | Per-task fused-combine arrival | local | round-2 note | stalls on in-flight ring loads | REJECTED | K3 is only ~0.6–1 µs in the PDL chain, so fusion upside ≤ ~1 µs | — | `:1606` |
| M-FUSE | FEATURES FUSE retest on mkw buckets | not re-run after mkw | backlog M1, second-hand | lost before mkw (ring-load stalls) | UNTESTED on mkw | old loss was the arrival fuse above | only after r20/r21 small-batch settles, and not the last-CTA design | `BACKLOG:46` |
| M-SSQ | Split-H + SSQ epilogue / SGLang TRTLLM K3 | idea M5 | not measured on r20 | — | UNTESTED | after the r20 A/B | if combine is still ≥ 9 µs after zgc/fsk | `BACKLOG:50` |
| M-FSK | fsk: split-K column strips, TMA feed, 16 mma.sync consumers | r21b / r21c | judge `aa9d638b` (r21b), `f0f80812` (r21c) | r21b slower everywhere at bs1–32 (+1.7% to +10.7%): loads-only 9–11 µs under B, consumer +6.6–12.3 µs, combine 6.3–11.2 µs. r21c: F3 +8.5% to +32.8%, combine 15.5–19.8 µs | REJECTED as built (NO-GO) | split-K over inter forces a cross-CTA y reduction ≥ 6 µs, which eats the feed win | a combine fused into the main kernel tail with in-grid waits (`r21/HANDOFF.md`) | `NOTES.md:41`, `NOTES.md:98` [audit: added] |
| M-ZGC | zgc: r20_fc GEMMs, K2 writes z, grid-wide flat combine, no K3 | r21k | lab `6356224d0e744ec0` (timed = exact r20_fc, 1.9716×) | Z/B 1.13–1.35 at bs1–64, skewed 1.24–1.35; every bucket rejected | REJECTED as built | last-arriver + flat combine costs more than the K3 it removes | C2/C4 cluster-K3 routes, lab in local smoke | `r21k/NOTES.md:18` [audit: added] |

### DFL / in-grid sync

| id | idea | variant / where | evidence | result | verdict | why | revisit-if | source |
|---|---|---|---|---|---|---|---|---|
| M-DF-SPILL | Fat DF (DFg/DFw/DFd/DFz) inside the HMMA loop | r16 | sm_90 regprobe | spills; K1-alone +11 µs at bs256 with DF off | REJECTED | register allocation, not the fence | — | `:1188` |
| M-DFL | Lean flush: counts precomputed, `__syncthreads` in phase_loop, no REL2 | `cand_r17_fe.py` | `0c5cbce7` **1.796×**. Poison 0/5, NOPOLL control 5/5. Sanitizers 0 | adopted | ADOPTED | keeps the board's 128-reg allocation | — | `:1189` |
| M-HANG | Plain-launched in-grid polling off the judge | serving tiny probe | local sm_120 prepare **hung** | — | BLOCKED off-judge | co-residency is not guaranteed without a cooperative launch | serving must use DF-off or `cudaLaunchAttributeCooperative` | `NOTES.md:662` |
| M-COOP | Cooperative attribute on wsk | fc vs ordinary launch | paired lab `940fe6badaf345a0` | C11−C10 at bs128 **+0.15 / +0.21 µs**, bs256 **−0.00 / +0.02 µs**. Bitwise equal | ADOPTED (free) | H17 holds: coop ≤ 1 µs. The 2–3 µs cross-machine gap was node noise | — | `:151` |
| M-FENCE | `fence.proxy.async.shared::cta` before consumer empty arrive | fb/fc, 12 arrives | SASS audit; score FA 2.0025 vs FB 1.9775 vs FC 1.9754 | contract fix, not an observed bug. Score delta is node noise | ADOPTED in fc | PTX requires it for LDS → async-proxy overwrite. Astra/Argon/Grok | do not ship FA | `:183`, `NOTES.md:635` |
| M-SWEEP | Prepare launches every cooperative grid before enable | fc, 272 sizes | `8bac3aa1` sweep ran, worst 4.0e-4 | refusal keeps r19 for that bucket | ADOPTED | a refusal inside capture invalidates the capture | — | `:198` |

### mkw / wsk

| id | idea | variant / where | evidence | result | verdict | why | revisit-if | source |
|---|---|---|---|---|---|---|---|---|
| M-MKW | ckw-style W128 hot/cold | r19 FC | paired lab inside the r19 checks; exact `5b993804` | bs256 **−11%**, bs1024 **−31%**, bs1536 **−40%**. mkw alone loses at ≤ 512 if it replaces the whole bucket (latency, 8 warps/SM) | ADOPTED as hybrid | hot experts only | — | `:980`, `NOTES.md:555` |
| M-WSK-SM | wsk at bs 8–64 | r20e lab | judge `7ad9029cfd134216` (timed path is r19, **1.932×**) | Fh vs B: bs8 **+9.3/+9.5**, bs16 **+10.8/+13.4**, bs32 **+1.6/+2.5**, bs48 **+1.0/+1.1**, bs64 **+0.3/−2.1** µs. No bucket qualifies | REJECTED in this shape | task granularity vs x traffic. KS1 tasks ~20 µs, 4–5 per CTA | only a redesign (fsk / zgc), not another NT/KPS tweak | `:214` |
| M-WSK-BIG | Fh at 128 and 256 | H200 P1c + judge FC | P1c: bs256 **−30.6/−28.4 µs (−10.9%/−10.2%)** vs FC hybrid; bs128 **−6.4%**. Judge FC bs128 2.186×, bs256 2.323× | wins | ADOPTED in fc for bs ≥ 91 (128) and ≥ 182 (256) | WS_MINBS 91: bs 65–90 stay on r19 (Fc/Fk lost at bs64) | — | `NOTES.md:602`, `:214`, `:214` |
| M-NT64 | NT64 (Fp/Fq) vs Fh | r20e | `7ad9029c` | Fh beats Fq at normal 128 (**+9.8 µs** for Fq), 181, 256 (**+5.8 µs**). Fq wins at bs362 (**−12.2 µs, −3.8%**) and on skew (bs255 Fq 150 µs) | REJECTED at scored shapes | hot experts > 32 tokens only at the top of the bucket | a bs300 point if a nearby-only split is worth a check | `:235` |
| M-SKEW | Fh vs r19 hybrid on skewed bs255 | r20e | `7ad9029c` | B 286.9 µs (≈ SGLang 293), H 192.4, Fh 200.7, HWh 193.4, Fq 150.2. Fh is 4% behind H, not ≥ 10% | REJECTED (H14). Keep Fh | the 1.019× cliff was the **r18 board path**, not r19/r20 | — | `:232`, `NOTES.md:650` |
| M-KPS | Deeper ring, smaller stages (KPS2 S8 vs KPS4 S4) | r20 | design + r20e Fm/Fn | KPS4 S4 beats KPS2 S8. Fm/Fn stay **+6 µs** behind B at bs16 | REJECTED | — | — | `:173`, `:173` |
| M-SCALE4 | Share one scale per k64 via a 4-byte x permutation | designed, not built | static accounting | K1 x-warps pay what consumers save | REJECTED as a build | free only for K2 | — | `:172`, `:172` |
| M-TMA-J | Contiguous TMA vs LDG on a judge node | r20b | judge `78ea6fad54d24821` (timed FC **1.933×**) | 512 MB: LDG **4.31–4.37**, TMA ≥ 8 KB **4.38–4.41 TB/s** | measurement | this is a contiguous copy, not the touched-expert pattern | fsk H1 answered: touched-expert TMA 3.84–4.05 vs LDG 3.17–3.55 at bs16/32 (`aa9d638b`) [audit 10-27: was "must beat ~3.6", which is the LDG ceiling, not the judge ceiling] | `:24`, `dev/kl_probe/moe_feed_2026-10-27.md:19-22` |
| M-FEED | Flat LDG of touched experts on the judge | r16-era LABSTREAM + weight-only probe; re-probed with TMA in r21b | moe_feed, checked against logs; `aa9d638b` | **LDG 3.17–3.55 TB/s** touched (weight-only 3.57); **TMA bulk 3.84–4.05** at bs16/32 and 3.44–3.78 at bs1. Rental `dram_cuda` 4.40 is **not** a judge node | measurement | the LDG feed is at its own ceiling; a TMA feed has 10–15% headroom if the consumer keeps up | do not plan from 4.4 TB/s, and do not call 3.6 the judge ceiling [audit 10-27] | `moe_feed:19-22`, `NOTES.md:78-86` |

### Compression / dequant

| id | idea | variant / where | evidence | result | verdict | why | revisit-if | source |
|---|---|---|---|---|---|---|---|---|
| M-DQ9 | NVFP4 dequant under 9 int ops / 32-bit word | exhaustive layout search | 92.6M + 734k configs, **0 hits** under 8 ops | L13's 9 ops is optimal in that family | REFUTED | SASS: 9 dequant + 2 scale + 4 HMUL2 + ~5 overhead | — | `:168` |
| M-DQL | 4-op fake dequant | r18b lab probes | `profiles/cand_r18b_lab.2d362ba7…` via moe_feed | **−4.3% to −5.6%** at bs16/32 K1/K2, on the **older 11-op** dequant | measurement | upper bound; L13 has less left (≤ 1 op) | — | `dev/kl_probe/moe_feed_2026-10-27.md:13-16,65-68` |
| M-HS | Drop half the scale HMUL2s | same | r18b | **−1.6% to −2.6%** | measurement | small | — | `moe_feed:65-68` |
| M-CODES | Entropy-code the 4-bit codes | kernel boards | measured **4.000 bits** (randint 0..255) | — | REJECTED on kernel boards | uniform by construction | only a real checkpoint histogram | `BACKLOG:57`, `NOTES.md:673` |
| M-SC | Lossless E4M3 scale index | 5-bit + escape table (0x5F..0x7E, escape mass 1.5e-8); 6-bit table variant; 4-bit dropped by both | offline count on 168 matrices: 0 escapes, −4.17% expert bytes (5-bit), −2.78% (6-bit) | **+2.0–2.6% MoE** (DeepSeek) vs **ceiling ≈ +1.9%, inside CI** (Grok) | DISPUTED → H200 probe | bytes are real; whether the kernel sees them is the open question | full kernel ≥ 3% faster at bs16 **and** bs32 with the real unpack [audit 10-27: was "−2.8…−5.4% bytes claimed / UNTESTED in a kernel / two verifiers still running"] | `BACKLOG:55`, `VERIFY_bundling_deepseek`, `VERIFY_bundling_grok` |
| M-FP8 | FP8 weight bank | idea L3 | verifier | **3.43% error** and **+78% bytes** | BLOCKED (rules) + REJECTED | lossy prepare bank | — | `BACKLOG:94` |
| M-L1IMG | Drop in a production NVFP4 SM90 MoE from the image | survey | image kernel is MXFP4 / SM100 / Humming; Marlin JIT > 300 s | no legal drop-in | BLOCKED | the baseline already is the image kernel | — | `BACKLOG:94` |
| M-YBF | Store `y` as BF16 | idea M6 / I9 | not measured as a score | ~+0.3% claimed | UNTESTED | ride-along only | a paired lab, not a check | `BACKLOG:51` |

### Sync bugs and protocol (measured as correctness, not score)

| id | idea | variant / where | evidence | result | verdict | why | revisit-if | source |
|---|---|---|---|---|---|---|---|---|
| M-K3BUG | K3 y loads hoisted above `griddepcontrol.wait` on sm_90 | r5a / r6c8 / r6_c3t | self-test failed → Marlin, ~1.00× | fixed in r8; lab **1.642×** | REJECTED until fixed; then ADOPTED | silent fallback | any new K3 must keep loads below the wait; SASS-check it | `:1477`, `:1657` |
| M-SINK | K2 W2 prologue sunk below gdc.wait | r14 FM | judge `3c73ea2804d64be1` | **1.694×** after the fix | ADOPTED | ptxas on sm_90 | — | `:1473` |
| M-DUP | Duplicate local expert gate credited to first slot | r4/r5 K3 | local eager and graph | PASS on duplicate-expert routings | ADOPTED | REVIEW_EARLY finding 1 | — | `:1618` |
| M-SOAKBUG | Local soak "75% mismatches" | `r20/rev/soak_graph.py` first run | rerun **0 / 2,000** at 6 scored shapes, twice, plus nearby | script bug, not a kernel bug | REFUTED as a kernel fault | pool held dead input dicts | keep inputs alive; H200 soak still required | `:279` |

Row count in the tables above: **73** (+3 from the 10-27 audit: M-GATESS, M-FSK, M-ZGC).

## Do not retry

Structural losses only. Noise and single-node ties are in REVISIT, not here.

- Own-weight L2 prefetch (pfd): 3–13% slower. `f9f17633`.
- Fold-combine into the last CTA (`fz`): bs256 380→590 µs. `c59ef1f5`.
- Fat in-loop DF (r16 DFg/DFw/DFd/DFz): it spills; the "+14.7 µs release" was the spill. DFL replaced it.
- bs1 K2 KS8×RB2, co-resident K1/K2, L1-allocating W loads, a4k1 at bucket 128, K2 at 1 CTA/SM. `:1191-1193`, `:1093`.
- U2 unroll on every kernel: 1.645× vs F3 1.677×. `4f7226a6`.
- NVFP4 dequant below 9 int ops/word: 0 layouts in the searched family. `:168`.
- wsk Fh (this persistent TMA+wgmma shape) at bs 8–64: no size ≥ 1% mean and median faster than the board. `7ad9029c`.
- NT64 at the scored 128/181/256 points: Fh wins. `7ad9029c`.
- KPS2 S8 instead of KPS4 S4. `:173`.
- Entropy-coding the 4-bit **codes** on these kernel boards: H = 4.000. `BACKLOG:57`.
- FP8 weight bank and any lossy prepare cache. Rules.
- Shipping **FA** (unfenced consumer WAR), even though its check printed 2.0025×. Contract break; FB/FC are the fenced text.
- Planning from the rental box's 4.40 TB/s. Judge **LDG** flat reads of these experts are 3.17–3.55 (a TMA bulk feed reaches 3.84–4.05 — `aa9d638b`) [audit 10-27: was "3.5–3.7", which mixed the two]. `moe_feed:19-22`.
- fsk as built (split-K over inter + a separate combine): +1.7% to +32.8% at bs1–32. Its loads-only kernel is 9–11 µs faster than the board, so the loss is the consumer and the combine, not the feed. `aa9d638b`, `f0f80812` [audit: added].
- zgc as built (grid-wide flat combine, K3 removed): Z/B 1.13–1.35, every bucket. `6356224d` [audit: added].
- Router / gate on a side stream: neutral or worse, the join serializes. `dev/research/ideas/BACKLOG_2026-10-27.md:78-79` [audit: added].
- I4 wave-quantization story (165 tasks). Source has ~660.
- bs256 "dequant-once at 2 CTA/SM" as specified in I1: the cold kernel is already compute-latency bound at 2.49 TB/s, and Fh beats that hybrid. `BACKLOG:48`.
- Staging x once at bs ≥ 128: x is 19.2% of weight L2 sectors. `BACKLOG:49`.
- Production-image NVFP4 kernel swap: no legal SM90 W4A16 drop-in. `BACKLOG:94`.
- Split-expert chunk interleave in the WGS stream-K positions (RR, M-REREAD-SONNET; equal chunks or 64+rest; table-driven decode): cuts DRAM reads 30-33 MB but loses 2.7-8 % in time on every WGS shape (boxes 0590, 0595, 0605); the loss sits in phase A and also on routings without a split expert. Closed 2026-10-29. `problems/moe_w4a16/reread_sonnet/HANDOFF.md`.

## REVISIT

Ranked. Expected gains are the source's numbers, not a new estimate.

1. **Submit r20_fc after the H200 soak.** Promising because three judge draws sit at 1.975–2.003× vs the 1.930 row (~+2.8%, above the 2% bar) and the paired H200 P1c cut is −6.4% at bs128 and −10.2/−10.9% at bs256 vs the r19 hybrid. Trigger: soak S prints `SOAK ALL OK` on `cand_r20_fc.py` (4,000 replays × 6 scored shapes, plus the flush pass). Cheapest next step: the command already in `NOTES.md:237-247`. Then Yannic. Do not submit FA.
2. **A TMA-fed board path, not fsk as built.** fsk is stopped (`aa9d638b`, `f0f80812`): its loads-only kernel is 9–11 µs faster than the board at every size, but the split-K consumer (+6.6–12.3 µs) and the cross-CTA combine (6.3–19.8 µs) give it back. The measured feed facts stand: judge touched-expert TMA 3.84–4.05 TB/s vs LDG 3.17–3.55 at bs16/32 [audit 10-27: was "only if the judge TMA probe beats ~3.6", treating the LDG number as the ceiling]. Trigger: a consumer that keeps up with TMA **and** a combine with no kernel boundary (r21/HANDOFF.md). Cheapest measurement: one paired lab on the board path with the TMA feed only, no split-K. `NOTES.md:41`, `NOTES.md:98`.
3. **zgc (r21k) follow-up routes only.** The first lab (`6356224d0e744ec0`, 5/5, timed path = exact r20_fc at 1.9716×) rejected every zgc bucket: Z/B 1.13–1.35 at bs1–64, 1.24–1.35 on skew. The last-arriver plus flat combine costs more than the K3 it removes [audit 10-27: was "Trigger: paired ratio ≤ 0.97 … No judge id yet"]. Live follow-up: F (separate z/rstd K2 + flat K3) and C2/C4 (K3-only cluster decomposition, K1/K2 untouched), all-route lab `0a16f3ae` in local smoke (`r21k/NOTES.md:26-30`). Trigger unchanged: paired ratio ≤ 0.97 on bs 1–64.
4. **Lossless E4M3 scale index (M10) — DISPUTED, H200 probe decides.** 5-bit + escape is real: −4.17% expert bytes, 0 escapes in 168 matrices. DeepSeek puts the value at +2.0–2.6% MoE; Grok's ceiling is ≈ +1.9% (inside CI) because dequant and MMA are already co-bound. Trigger (agreed): the **full** kernel ≥ 3% faster at **both** bs16 and bs32 with the real unpack; a weights-only win does not count. Cheapest measurement: `problems/moe_w4a16/m10_probe/` loads-only 256/192/160 B scale span, then the unpack tax column. `BACKLOG:55`, `VERIFY_bundling_deepseek`, `VERIFY_bundling_grok`.
5. **Nearby-only NT64 from ~bs300.** Fq won bs362 by −3.8% and won skew (150 µs vs Fh 200.7). It lost the scored 256 point. Trigger: a bs300 paired point shows ≥ 1% mean and median, and the scored shapes stay on Fh. One lab row. `:175`.
6. **Fence-half cost on the H200 (lab L).** Coop is settled at ≤ 0.2 µs (`940fe6ba`). The per-stage fence is still unsplit. Expected: small. Trigger: an H200 hour. File: rebuild `cand_r20fb_lab.py` from fc + `fbl_post.py`. `:163`.
7. **K2 on the wsk engine (stage 3), kept as its own column.** Design forecast ~2.29× if it lands; the 2.56 stack was arithmetic on dropped factors (`VERIFY_moe` I12, `BACKLOG:99`). Trigger: fc is the row and a K2-alone column beats Fh by the design's bar. Not before.
8. **mkw real-HW memcheck** at 256/512/1024. Correctness, not a score. Out of memory on the full prepare; needs a slim driver. `:176`.
9. **bf16 `y` ride-along (M6).** ~+0.3% claimed, unverified. Only as a column inside a check that is already running.

## Lessons / rules learned

- **K3 / K2 loads must stay below `griddepcontrol.wait` on sm_90.** ptxas will sink them. The failure mode is a prepare self-test miss and a silent Marlin fallback that scores ~1.00×, not a CUDA error. `:1477`, `:1657`.
- **`fence.proxy.async.shared::cta` before the empty arrive** when a generic LDS feeds an async-proxy bulk overwrite. SASS data dependence can hide the bug. Astra's earlier "CORRECT" on this obligation was withdrawn. `NOTES.md:635`. Dormant PT/BK branches too: every lane, not only lane 0 after an elided `__syncwarp`. `:183`.
- **Cooperative launch + prepare sweep.** A refused cooperative launch inside a capture invalidates the capture. Grid = SMs × occupancy is the documented limit, and fc still launches every dispatchable size eagerly before the bucket is enabled. `:143`, `:198`.
- **In-grid DFL polling hangs if the grid is not co-resident.** Seen locally in the serving probe. On the judge, cooperative or "do not use DF" . `NOTES.md:662`.
- **Soak inputs must stay alive.** The first fb soak reported 75% mismatches because graphs replayed freed storage. Fixed run was 0/2000. The H200 soak is still the submit gate; local sm_120 is not. `:279`.
- **Do not read a single geomean across nodes.** FA/FB/FC are one kernel at 2.0025 / 1.9775 / 1.9754. MoE threshold is 2% (3% tail). Printed CI ±1.5% is intra-run only. `NOISE_LEDGER:39`, `:22`.
- **Same-path shapes still move** because routing is re-drawn. Per-shape swings up to ~8% are in the ledger's prefill/MoE tail note. Prefer a paired lab. `NOISE_LEDGER:11`.
- **sm_120 cannot run a4 K1 at bs ≥ 35 or W128 at S=8.** Those paths are judge-only. A local ALL OK does not cover them. `:783`, `:783`.
- **4.4 TB/s is the rental box, or a contiguous copy.** Touched-expert **LDG** on the judge is 3.17–3.55; a 36–64 KB TMA bulk ring reaches 3.84–4.05 at bs16/32 [audit 10-27: was "~3.6", which is the LDG ceiling only]. `moe_feed:19-22`, `aa9d638b`.
- **Code-size spills are the usual "sync cost".** r16's DF release cost was LDL/STL in the HMMA loop. Bisect before blaming the fence. `:1208`.
- **Prepare stays under 300 s, and a cold Marlin JIT is ~217 s.** r19's late board-build failure path is ~57+217 ≈ 274 s. Close. `:813`.
- **First-slot rule for duplicate experts** is part of correctness, not a speed hack. `:1618`.
- **Judge nvcc is strict about the PTX proxy fence even when SASS looks ordered.** Contract fixes belong in the frozen file before submit. `:183`.

## Agent context

### Early fused engine (2026-10-23 → 10-24)

Several agents, folders `problems/moe_w4a16/` plus `r8/`–`r9judge/`. C1→F1→r8. Final state of that era: `cand_r8_f1cpa.py` at 1.635–1.642× after the K3 hoist fix. Open thread then was CPA depth, which later rounds took. Fuller context: `NOTES.md` from `:1414` downward and the Round 8 section `:1567`.

Resume: start from r8's lean table, not from r5/r6/r7 sources. Those still have the K3 bug (`:1477`).

### Round 9–11 fused table (r11 F3 → r14 FM → r15 F1)

Agent on 2026-10-24, folders `r10/`–`r15/`. End: `cand_r15_f1.py` check `6d87ac45` **1.746×**, RB2 at small bs. TMA weight rings were measured and refuted in that round (`:1469`). Handoff: `h200/notes/moe_w4a16_round6.md` (named from `:1469`).

Resume: RB2 stays. Do not put TMA rings back on the old register-ring K1. The next file that beat this was r17, not another tile tweak.

### r17 DFL (2026-10-25)

Folder `r17/`. `cand_r17_fe.py` md5 `a4dbc158`, check `0c5cbce7` **1.796×**. Opus pre-submit CLEAN (`PRESUBMIT_opus_r17fe.md`, cited `:1179`). Sanitizers clean; a4 at bs≥35 is judge-only.

Resume: DFL is the sync design. Do not put bar.sync or REL2 back into the HMMA loop. The 1 check kept for stage B became the r17f re-tune; later rounds superseded the table via L13.

### r18 L13 (2026-10-26)

Folder `r18/`. `cand_r18_fb.py` md5 `4b2445a9`, check `e5a844c5` **1.900×**. Scored `388ba81a` **1.912×**, then withdrawn when r18_fc scored `c03d2023` **1.898×** (`NOTES.md:549`). Opus pre-submit CLEAN (`:1001`).

Resume: L13 is the dequant. The 9-op floor search (later, in r20) says do not hunt another layout in that family.

### r19 mkw — board row (2026-10-27, ~10:20–12:59 UTC)

Opus. Folder `r19/`. Handoff `:656-726`. File `cand_r19_fc.py`. Check `5b993804` 1.928×, scored `9578a411` **1.930×**, rank now 244. Reviews: Kimi + Grok CLEAN. Real-HW memcheck of the large buckets was still open (`:87`).

Resume: this is the row. Buckets 1–128 are the r18 path. Changes at bs≤64 belong in r21/r21k, not in another mkw threshold, unless a paired lab beats r19 on those sizes. mkw's second copy is ~0.9 GB and is legal here; serving cannot hold it (`NOTES.md:672`).

### r20 wsk (2026-10-27, ~12:23–20:30 UTC)

Opus, ended to save Claude usage. Folder `r20/`. Handoff is the top of `NOTES.md` (`:134`) plus DESIGN_r20.md. Submit candidate `cand_r20_fc.py`, check `8bac3aa1` **1.9754×**, double-clean, **soak not run**. Dead ends are the "do not retry" wsk bullets above.

Thread: [MoE warp-specialized wgmma kernel](t3-thread://v1/thread:provider:claudeAgent:native-thread:provider-thread%3Aprovider%3AclaudeAgent%3Anative-thread%3Apending%253Arun%253Athread%253Aacb87d51-f3e8-4f63-8392-01ca5884cb7e%253Aordinal%253A1%3Aafa3bf2f2743f2ab6) (idle at KB write; the handoff says the session ended).

Resume: do not retune NT or KPS. Either soak-and-submit fc, or work small batch in r21/r21k. Port into decode replaces mkw256; do not stack both modules (~44 s extra prepare on a 213.8 s decode prepare — that note lives in the decode file).

### r21 fsk and r21k zgc (both decided 10-27 ~22:00 UTC)

See the in-flight table. Threads: [Opus: MoE small-batch redesign (bs 1–128)](t3-thread://v1/thread:delegated-task:command%3Amcp%3A9e2ab479-8caf-4e95-8734-2f9e7873c3ab%3Adelegate-task%3Aopus-moe-smallbatch-redesign-2026-10-27-r1) and [Kimi K3.1 Pro: MoE small-batch race vs Opus (r21k)](t3-thread://v1/thread:delegated-task:command%3Amcp%3A9e2ab479-8caf-4e95-8734-2f9e7873c3ab%3Adelegate-task%3Akimi-moe-smallbatch-race-2026-10-27-r1). Both were running at 20:07 UTC; fsk stopped after two checks, r21k still holds one check.

Resume: fsk is closed (`aa9d638b`, `f0f80812`) — do not add another check without the fused in-grid combine. r21k: read `problems/moe_w4a16/r21k/NOTES.md`; the first zgc form lost (Z/B 1.13–1.35), only the F and C routes remain, and only one check is left before 00:00 UTC.


## REVISIT additions (22:38 UTC 2026-10-27, from the H200 #3 m10 probe + vjeux comparison)
- **R-FEED: vjeux's fused MoE + fsk's balanced contiguous TMA feed.** Evidence: m10 probe on the r20 kernel family — wonly gemm 77.6 / 98.2 µs vs full gemm 83.3 / 108.5 µs at bs16 / 32 (consumer adds 7–10 %); vjeux is 6–7 % faster than r20 at bs16 / 32 (h200/results/dev_20261027/results/moe.md), i.e. it hides most of that consumer cost; vjeux bs32 140.2 µs for ~400–460 MB touched ≈ 3.3 TB/s vs judge TMA bulk on touched experts 3.87–4.05 TB/s (aa9d638b) and fsk loads-only 9–11 µs under the board path. Expected (estimate, orchestrator): up to ~5–10 % at bs8–32 if vjeux's feed reaches ~3.9 TB/s. Trigger: after the MoE rebase on vjeux exists. Cheapest next measurement: H100 ratio of vjeux main vs a balanced-split TMA feed variant, then one judge lab.
- **R-SCALE6: 6-bit scale index (M10)** — dropped for the current kernels (H200 m10: 6-bit ×0.996 / ×0.992); exact on real weights (serving/REAL_WEIGHTS_2026-10-27.md). Trigger: only if a rebased MoE kernel becomes bandwidth-bound (full ≈ wonly). Cheapest next measurement: one paired lab row on that kernel (expected ≤ ~2 %).

## TRIED addition (2026-10-27 23:27 UTC, vjeux rebase)

| id | idea | variant / where | evidence | result | verdict | why | revisit-if | source |
|---|---|---|---|---|---|---|---|---|
| M-VJ-BASE | Rebase onto vjeux `muse_moe_w4a16.py` v216x, unmodified kernel | `problems/moe_w4a16/rebase/cand_vj_base.py` md5 `2143fae2660f8e11e967b66b2cff6fdf` | judge check `8d31dd9e37164978` | **2.3283× [2.293, 2.364]**, pass, prepare_s 165.658. Per-shape median µs: bs1 24.81, bs8 67.63, bs16 94.26, bs32 131.27, bs128 180.53, bs256 218.52 | NEUTRAL vs published vjeux `13b0d9a4a61f4035` 2.3245× (+0.16%, inside 2% noise). Not the board row | reproduction of the Apache-2.0 file on our account. Header + `prepare_s` print only | — | `problems/moe_w4a16/rebase/NOTES.md` |
| M-VJ-HARD | Consumer TMA fence + cooperative launch + nearby guards | `problems/moe_w4a16/rebase/cand_vj_hard.py` md5 `d7233cb3dd6757b52feb7f07cb1b0555` | H200 `0024`–`0027` | soaks match the known small-build class (max rel L2 5.71e-5); memcheck 0; synccheck 11744 + launch 719 | REJECT as the check file | aligned `WS_JOIN` (`bar.sync` = `barrier.sync.aligned`) is reached from two PCs. Cooperative launch does not fix it | superseded by M-VJ-HARD2 | `problems/moe_w4a16/rebase/NOTES.md` |
| M-VJ-HARD2 | hard + Opus K1 non-aligned `barrier.sync` on `WS_JOIN` | `problems/moe_w4a16/rebase/cand_vj_hard2.py` md5 `4fdf3674fbad4ac4ddcbd160d08cc110` | H200 `0048` ERROR SUMMARY 0, `0049` known small-build class; judge `37b6ba05f30f4ce0`; A/B `0115-ab-moe-h2`; Astra correctness review BLOCKER | **2.2984× [2.264, 2.333]**, pass, prepare_s 164.155. A/B vs base **REAL LOSS** geomean 1.0112 [1.0096, 1.0128], A/A ±0.29%. Losses: bs1 1.0326, bs8 1.0245, bs16 1.0068, bs256 1.0057. bs32/bs128 NOISE | **Review bytes stay. Astra BLOCKER: missing `fence.proxy.async.global` on WGS xA/xB, uninitialised `S.jC[0]` when `nj == 0`, and a dequantized FP32 fallback cache.** K1 and the consumer fences stay even if they cost. Not submitted | K1 credited to `problems/decode_layer/rebase/make_h1.py`. Extension name `v216xk1`. Do not edit the frozen file. Do not ship `fb_w13`/`fb_w2`/`fb_norm` | `0154` done: k1 1.0057 REAL LOSS, fences 1.0077 REAL LOSS, fences_tma 1.0074 REAL LOSS, coop dropped (bs256 loss), guards dropped (bs1/bs32 loss and illegal FP32). hard3 file `f85f44d2` FROZEN. Check `56a1e76b67d94cb3` pass 2.2961× [2.262, 2.331], judge NEUTRAL vs base (−1.38%). Dev-box stacked A/B REAL LOSS 1.0104. `0179` gfence bs256 1.0066 stays; nj0 NOISE. Do not edit. Not submitted. `0194-moe-m16b` (same binaries as hard3, `MID_MAX_M` 15, md5 `42980804`): dev-box bs16 REAL WIN 0.9767 [0.9733, 0.9800], every other shape NOISE. The judge of that routing is hard4 and it did **not** carry: check `1a097aaf87834835` 2.2856×, bs16 speedup 1.845× vs hard3 1.958×. hard4 is not frozen. hard3 stays the frozen file. `0193` NS4 stack is a bs32 REAL LOSS 1.0146; do not fold NS4. `0196` fence-drain is NOISE. Parallel compile on hard4 is real (judge prepare_s 52.648, box 58.1 s) and is not in the frozen file. Do not edit hard3. Not submitted | `problems/moe_w4a16/rebase/NOTES.md` |
| R-FEED | Measure vjeux feed before a fused TMA/depth/rebalance variant | ncu `0046` = bs32 WGS, `0055` = bs16 MID, `0047` = bs8 skinny; raw `h200/results/dev_20261028/spec/` | bs32 148.45–153.09 µs, 517.35 MiB, 3.54–3.65 TB/s, DRAM 74.1–76.4%, long-scoreboard 17.9%, tail proxy 5.0%; bs16 3.52–3.57 but long-scoreboard 7.1%; bs8 3.21–3.36 and 8.4% | **GO bs32 only (variant UNTESTED); feed-only premise REJECTED at bs8/16** | WGS has DRAM headroom and the largest single stall is memory; bs8/16 are barrier/wait-led. All feeds already use 36 KiB TMA; equal-byte split would break WGS compute balance | paired NS4/base ≤ 0.97 at bs32, no regression elsewhere, then soak + sanitizers | `problems/moe_w4a16/rfeed/NOTES.md` |
| R-FEED-NS4 | bs17–32 WGS 4-slot weight ring, FT_T=MMAX=32 for smem fit | `rfeed/cand_rfeed_ns4_stats.py`; H200 `0137`, 6 A/B + 5 A/A blocks; `rfeed/results/ns4_ab_analysis.json` | **bs32 REAL WIN 0.9871 [0.9795, 0.9948]**, A/A ±0.38%; no REAL LOSS. Aggregate 0.9982 [0.9965, 0.9999] NOISE | **REAL WIN at bs32; BLOCKED for freeze** | blocks 4/5 fresh-after-mixed fail bs24/32 (0.2608–0.4576), counters clean. Hard2 review independently requires the global xA/xB publication fence | rebase on hard3, pass M=385 remote-only-tail + full correctness, then soak/sanitizers and check | `problems/moe_w4a16/rfeed/NOTES.md` |
| R-FEED-H3-NS4 | NS4 with FT_T=32 but base MMAX=384, regenerated from actual hard3 | `rfeed/cand_rfeed_ns4_h3_m384.py` md5 `6fa0856637e54e1bda5f7f6c9d693749`; H200 `0180`, `0182`, `0184`; `rfeed/results/h3_ab_analysis.json` | **bs32 REAL WIN 0.9898 [0.9841, 0.9955]**, A/A ±0.48%; no REAL LOSS. Aggregate NOISE | **REAL WIN, correctness PASS; validation in flight** | MMAX=32 caused the deterministic failures; base MMAX=384 fixes them. Mixed replay, fresh-after-mixed, M=385 remote-only-tail, and full suite all pass | `0188` 2,000-replay soak + synccheck + memcheck, then judge check | `problems/moe_w4a16/rfeed/NOTES.md` |
| R-FEED-H3-FROZEN | Freeze exact hard3/MMAX=384 NS4 candidate after all gates | same file/md5; H200 `0188`/`0189`; judge `9ccfcb4966f4400c` | Judge **2.29546× [2.26103, 2.32989]**, prepare 212.968 s, 5/5. bs32 REAL WIN 0.9898 [0.9841, 0.9955], no REAL LOSS | **FROZEN for review; not submitted** | 2,000-replay soak clean on WGS shapes/counters; synccheck 0, memcheck 0; M=385 empty-tail and full reference pass. Small-M nondet is the inherited ≤5.71e-5 class | orchestrator reviews then decides submit; do not edit the frozen file | `problems/moe_w4a16/rfeed/HANDOFF.md` |

## TRIED addition (2026-10-28 17:20 UTC, constant lane reruns with the fixed vj_ab)

| id | idea | variant / where | evidence | result | verdict | why | revisit-if | source |
|---|---|---|---|---|---|---|---|---|
| M-CONST-RERUN | MoE fixed-cost designs (wgsbalance, fast3, wgspre, tinyready/tinyfix, readyall, route1) vs hard5 | `problems/moe_w4a16/constant/` | H200 `0412` (5 blocks + A/A each, fixed vj_ab 6b35cb9b), `0392` | wgsbalance NOISE 1.0017 (bs128 WIN 0.9941, bs256 LOSS 1.0132); fast3 REAL LOSS 1.0031; wgspre 1.0033 with bs256/bs32 LOSS; tinyready REAL LOSS 1.0078; **readyall HANGS at bs32, route1 HANGS at bs1** | ALL REJECTED; lane CLOSED | earlier verdicts (0292, 0330, …) were void (tool compared defaults); the reruns give the same answer | a new fixed-cost idea only; never run a variant without a per-arm timeout | `problems/moe_w4a16/constant/HANDOFF.md` |


## 2026-10-28 18:35 UTC — chunked A->B readiness (Kimi's cand_chunked, run by Opus #1)

| id | idea | evidence | result | verdict |
|---|---|---|---|---|
| M-CHUNK | 16 x 256-column readiness counters per job on the non-WGS paths: phase B waits only for its own K slice (cand_chunked md5 1901e886 vs hard3 base copy f85f44d2) | preflight WARN (expected publication fences; war equal to base); 0442 run_ab.sh 5 blocks + A/A (±0.48 %), Holm per shape; 0443 phase_spread debug builds | **REAL LOSS** scored six 1.0135 [1.0115, 1.0155]: bs1 +6.4 %, bs8 +2.4 % REAL, the rest noise. Phase: B now starts up to 2.5 µs earlier at bs8 but finishes 1 µs LATER; bs1 B start unchanged (25.6–26.1 µs vs the last A finish 23.6–24.6) | REJECTED |

Phase reading (MEASURED 0443, base hard3, µs from the first CTA entry):
- **bs1:** A done median 22.0 / last 24.6; every CTA starts B at 26.1 (min = median = max); B done 34.3.
- **bs8:** A 52.5 / 55.0, B start 55.0–56.1. **bs16:** A 53.0 / 54.5, B start 54.0–55.6.
- **Mechanism (source):** each CTA credits doneA for ALL its units at the end of its WHOLE phase A, so job readiness
  is the slowest CTA's phase A. Phase-B weights are already pre-issued into the ring at A's end (BFLAG /
  preissuedB, OKC_NS = 3 slots).
- **The bubble is therefore** the A finish spread (2.5–2.6 µs) plus a ~1.5 µs handoff at bs1, with DRAM idle.

Next (Opus #1): a deeper phase-B ring in the tiny / tiny2 / mid builds. The non-WGS small builds reserve fat-path smem
they never use, so OKC_NS 4–5 fits. That streams 1–2 more W2 units per CTA during the bubble, with no extra DRAM bytes.

| M-RINGNS | deeper phase-B ring in decode's small MoE builds (tiny / tiny2 / mid, OKC_NS 3 -> 4 / 5; fits because the fat-path reservation dominates their smem) so more W2 streams during the A->B bubble | decode lab/make_ns.py -> v_ns4 / v_ns5 on np2w; preflight PASS (NS 5 war equal to base; NS 4 tiny war 8 -> 9); 0470 nsys spans, outputs OK | MoE incr SLOWER at every T <= 16 shape: decode 1 30.67 -> 31.34 / 32.59, decode 16 sl 71.12 -> 73.44 / 74.80, verify 1 sl 49.47 -> 50.24 / 51.84, verify 1 full 42.78 -> 44.80 / 46.30 µs; weighted −0.56 / −1.16 % | REJECTED: a deeper ring is not the bubble's fix (OKC_NS also deepens phase A's ring; more in flight per CTA lengthens the A tail) |

## 2026-10-29 — MoE push idea 2: phase-A → B readiness (unitready, Opus #1)

| id | idea | evidence | result | verdict |
|---|---|---|---|---|
| M-UNITREADY-TG | two-group phase order in the WS builds (bs 1–16): every CTA runs A(G0), A(G1), B(G0), B(G1), with G0 = the first ceil(J/2) jobs; doneA credited per segment. G0 is ready mid-phase-A, so B(G0) starts at the CTA's own A end and hides G1's spread + handoff (problems/moe_w4a16/unitready, cand_ur_tg.py md5 e585a210) | preflight PASS vs hard5 (war 9/9/10 → 2/2/2, producer expect_tx only; WGS / fallback identical); local sm_120 correctness 30/30 OK; localwarm OK; box jobs queued (smoke, phase, ab) | box 0519 A/B: bs1 0.9672 REAL WIN, bs8 1.0176 / bs16 1.0216 REAL LOSS, WGS NOISE; phase 0518: bs1 B-end −1.3…−3.1 µs, bs16 phase A +2 µs | gated to TINY only in push c1 (cand_push_c1.py md5 91fa031c) |
| M-TAIL-RULING | static vs dynamic tail for the WGS B-end / A-end spread (2026-10-29) | KernelLab 29c (GROKBOT_answer_2026-10-29c_moe_uid_map_variance.md, md5 92240600): re-implemented WGS cut; bs32 job 0353 phase A spread ~90 % explained by split position (52 CTAs with a 7–13-stage leading + ≥9 trailing partial: 90.4 vs 83.3 us), within-group spread below noise. This SUPERSEDES the SM-placement reading in unitready/DESIGN.md (corr(assigned cost, finish) ≈ 0 because the cost table lacks split/finisher terms). Ruling approved by Yannic 05:01 CET | STATIC fix ordered (Kimi lane), after re-checking 0415 + Kimi stamps with the 29c rule; dynamic ticket tail NOT built (coarse ticket lost −14 %) | — |

Design notes (MEASURED / source):
- **Per-unit publication alone cannot pay in the skinny builds.** A phase-B unit needs its job's whole K, and the A ranges are contiguous per CTA, so every K slice is ready only at its owners' phase-A end (same mechanism as M-CHUNK).
- **WGS is already per-stage ready.** Re-analysis of decode 0415's per-CTA stamps:
  - Starting B at each CTA's own A end would save only 0.1–1.8 % per shape.
  - The B-end spread that sets the grid barrier is mostly SYSTEMATIC per CTA (sd 1.0–2.1 µs vs 0.4–0.9 random), and so is the T128 / T256 A-end spread (sd 2.2–3.9 vs 0.7–0.9).
  - That points at a static rebalance (idea 3), not readiness.

## 2026-10-29 — bs256 compute path (Opus #1, problems/moe_w4a16/bs256)

| id | idea | evidence | result | verdict |
|---|---|---|---|---|
| M-B256-L2R | WGS weight stages of a split (> 64-token) expert's non-last chunk load EVICT_LAST (hard5: every stage EVICT_FIRST), so the next chunk's re-read can hit L2 (cand_l2r.py md5 9a8639b1) | preflight PASS (war 3 → 2); smoke 0521 OK, bit-identical; A/B 0522 | **multi-seed A/B 0539 (judge seeds + 4 split seeds found on the box): REAL LOSS 1.0026**; on split routings bs128.s135001 1.0084, bs128.s135005 1.0108, bs256.s263005 1.0102 REAL LOSS; judge seeds NOISE | **REJECTED**: EVICT_LAST on a split expert's weights costs more than the re-read it saves |
| M-B256-ES | on L2R: the WGS weight producer starts at the stage ranges (barrier 8 from the x producer + fence.cta) instead of the CTA join after the x gather (cand_l2r_es.py md5 302764f7) | preflight WARN only MEMBAR +1; smoke 0524 OK; A/B 0525 | NOISE (aggregate 0.9991; bs32 0.9950 raw only) | not adopted |
| M-B256-PROBE | measurement: per-stage WGS cost vs tokens per job N = 8 / 16 / 32 / 64 (24 experts) + judge-like bs128 / 256; arms base / stream / alu / mma / skip; ncu at N = 8 / 64 (probe/probe_h5.py md5 0d9f606a) | box 0527 / 0528 (MEASURED) | judge-like bs256: base − stream 11.9 µs (alu 10.0, mma 5.5, overlap 0.66); bs128 7.0. Super-additive only at N ≥ 32 (N64: 76.6 vs alu 7.6 + mma 39.4). Skip arm 19.4 µs at bs256; stream-only 3.87 TB/s | the bs256 gap is fixed part + stream rate + dequant + split re-reads, not mainly MMA. PIPE4 ≤ +0.15 % (nearby-shape safety only). Re-test L2R on split routings (vj_ab seed 4242 + bs has no split experts) |
| M-PUSH-C1 | hard5 + TG gated to TINY (OKC_UR; bs ≤ 4) + MID_MAX_M 15 (MP1's bs16 → WGS only) (unitready/cand_push_c1.py md5 91fa031c) | preflight PASS: TINY SASS = TG's, TINY2 / MID / WGS / fallback = hard5's; smoke 0533 OK; A/B 0534 (6 blocks + A/A ±0.12 %) | **REAL WIN 0.9924 [0.9906, 0.9942]**: bs1 0.9737, bs16 0.9794 REAL WIN; bs8 / 32 / 128 / 256 NOISE | candidate for the push (orchestrator decides check / freeze) |
| M-B256-FIN2 | WGS final pass: a CTA's two tokens (tk, tk + G) together (cand_fin2.py md5 bcbb77f3) | preflight WARN: WGS new spills 0 → 4, war 3 → 4 (two tokens × 8 predicated route slots × 2 float4 of loads do not fit 96 regs) | not run | REJECTED at preflight |
| M-B256-FINC | WGS final pass: keep the pass-1 values of a token's first two local routes in registers for pass 2 (most tokens have ≤ 2 local routes: one dependent L2 round trip fewer); bit-identical (cand_finc.py md5 a65f927c) | preflight PASS (WGS 96 regs, 0 spills, war 3 = hard5's three sites at the same addresses) | smoke 0541 OK (bit-identical); **A/B 0542 REAL LOSS 1.0053**: bs32 1.0180, bs128 1.0122, bs256 1.0103 REAL LOSS; bs1 / 8 / 16 NOISE | **REJECTED** (holding 16 more registers in the final pass slows every WGS shape) |
| M-B256-PIPE4 | GS = 1 + 4 af register buffers + wgmma.wait_group 3 in the WGS consumer (bs256/HANDOFF decision table) | probe 0527: the dequant + MMA interaction is super-additive only at ≥ 32 tokens per job (N64: 76.6 µs vs 7.6 + 39.4); judge-like bs256 ≈ 2 µs | NOT BUILT (orchestrator, 10-29) | nearby-shape protection only (skewed / hot experts, up to ~30 µs at N64); ≤ +0.15 % on the scored shapes |

- Lesson (MEASURED, 4 preflights): a producer-only WGS edit moved a consumer weight-slot release's scheduling (war +1 with 2 stage loads in flight). The judge's 13.0 read-only fence emits nothing, so consumer-release WAR depends on ptxas scheduling. Re-run preflight war on every WGS edit.

bs256 decomposition of the +41.8 µs over the stream line (details in bs256/HANDOFF.md):
- **N-dependent stage cost ~27 µs** (ESTIMATED from the MEASURED cost tables): tensor work serialized with the stage, not overlapped. It needs pipeline / register work and is not buildable locally (no wgmma on sm_120).
- **Split-expert re-stream ~8–10 µs** (MEASURED ncu over-read 1.06×): the L2R target.
- **Final pass ~5.5 µs** and **B tail 5–7 µs** (MEASURED decode stamps).
- **Route +1 µs.**


| M-PUSH-C1-JUDGE | c1 (91fa031c) at the judge | okc check 77a118a3: 2.3033x [2.2688, 2.3379] vs best 2.3197; bs16 1.876x. Box 0549 on the judge seeds: bs16 1.065 LOSS (8/8 blocks), bs1 0.972 WIN (8/8), others ~1.00 | c1 NOT submitted. bs16 -> WGS dropped (= hard4's routing, judge-negative). Successor c1b = hard5 + TG in the M<=4 build only (unitready/cand_push_c1b.py) | — |
| M-PUSH-C1B | c1b = hard5 + TG in the M<=4 build only (unitready/cand_push_c1b.py 832a2eae) | box 0551 (8 blocks + A/A, judge + default + extra seeds): REAL WIN 0.9927, bs1 0.966-0.977 on all 4 routings, rest NOISE; gates/reviews by sass-hash identity (TINY = c1's gated TINY, rest = hard5) | SUBMITTED 484c98915dbc4045 2026-10-29 05:15Z: **2.3226x [2.2877, 2.3574]**, 5/5, new MoE best (was 2.3197); bs1 3.076x (25.08 us), bs16 1.951x | — |

## 2026-10-29 — MoE fixed cost, lever 1 (Opus #1, problems/moe_w4a16/fixedcost)

| id | idea | evidence | result | verdict |
|---|---|---|---|---|
| M-FC-STX | wait-point inventory: stamp copy of c1 (first weight / x / MMA, last MMA, barrier arrive) | box 0547 (MEASURED; fixedcost/HANDOFF §1) | WGS: weights issued only at the join, 4.3–8.8 µs after start, first stage lands ~4 µs later, first MMA 9.7 / 9.7 / 11.0 / 13.3 µs (bs16-on-WGS / 32 / 128 / 256); small builds stream from entry. WGS tail ≈ one token's 2-pass final (~4.6 µs at bs32) | inventory |
| M-FC-L1B | per-token last-arriver combine instead of the WGS grid barrier + final (KernelLab 29f L1b) | l1b_model.py on 0415 per-CTA stamps + exact routings (MODELED) | pure last arriver: max 11–52 combines on one CTA (6–22 CTAs), tail 19–195 µs = **M-FZ again**; with a global ready queue: ≈ −0.2 µs at bs32 / 128, −1.5–2.7 µs at bs256 | **MODELED, NOT BUILT** (orchestrator 10-29: ≤ +0.25 % for real protocol risk). Concentration table: fixedcost/HANDOFF §2 (T32 max 11–16 combines on one CTA, T128 41–43, T256 32–37, judge-like T256 52) |
| M-FC-EG | WGS weight producer starts once the x-gather loads have landed (barrier 8), not at the join (cand_eg.py md5 aff8cc55 on c1b) | preflight vs c1b: war 3 = hard5's sites, MEMBAR +1, 0 spills; localwarm OK; v1 (arrive after load issue) had war 5 | smoke 0556 OK; stamps 0555: the weight issue does NOT move at bs32 / 128 (≈ the join: the gather is load-latency-bound, so arriving after the loop changes ~nothing); at bs256 the earlier burst slows the gather 5.0 → 8.4 µs and the first MMA comes 2.2 µs later; **multi-seed A/B 0557 (vs c1b, 8 blocks + A/A, 18 keys): NOISE 1.0011 [1.0002, 1.0019]**, A/A-corrected 1.0012 p = 0.14; raw-only losses at bs128 (+0.2–0.4 %) | **REJECTED** (no gain; agrees with the DeepSeek review). c1b stamp baseline 0564: EG's first MMA is LATER by +0.8 / +0.5 / +2.5 µs at bs32 / 128 / 256 (x delayed by the earlier weight burst): the WGS start is x-gated |
| M-FC-FINSS0 | define-only: -DOKC_WGSFINSS=0 in the WGS build on c1b (epilogue sum of squares + single-pass column-parallel final) (cand_finss0.py md5 e6606143) | preflight vs c1b 06:00Z: **WGS new spills 0 → 40 stores / 108 loads, war 3 → 4, instr 23568 → 26995** (the epilogue sum-of-squares shuffles + atomics do not fit the 96-register WGS kernel) | not run | **REJECTED at preflight** (a define-only change is impossible; it would need an epilogue rewrite) |
| M-MULTICAST | split-expert weight multicast (Kimi survey item 1) | judge case seeds on the H200: bs128 0 split experts; bs256 one 256-token expert (4 jobs), where L2R was NOISE (1.0014) | NOT BUILT | nearby-shape-only (skewed / hot-expert routings); no judge upside |
| M-SPLIT-REREAD | MEASUREMENT: cost of each extra split-expert job (> 64 tokens → ceil(n/64) WGS jobs, each re-streaming the expert's weights) at bs256, c1b 832a2eae unchanged | box 0572 (Yannic "Test it!"): 9 seeds picked on the H200, all 24 distinct experts, groups 0 / 1 / 3 extra jobs; 40 interleaved cold-L2 graph rounds; ncu on one seed per group (bs256/split_reread/) | **7.41 ± 0.90 µs per extra read** (timing slope; group medians 207.3 / 213.3 / 229.7 µs). **ncu DRAM read 688.5 / 713.1 / 764.1 MB**: +24.6 MB for 1 extra, +75.5 MB for 3 extra, i.e. **≈ 25 MB of the 27.6 MB per re-read comes from DRAM** (~90 %); L2 hit rate 19–21 %, DRAM throughput 69 % in all three, so time scales with bytes | **re-reads are DRAM, not L2**. Judge routing: CPU sim 72 % of bs256 calls split, 1.41 extra reads on average (≈ 10 µs ≈ 4.7 % of bs256); the judge's own bs256 case seed has 3 (≈ 22 µs). A fix must keep the chunks' same-unit reads close in time or in one pass (L2R's EVICT_LAST hold LOST: M-B256-L2R) → REVISIT candidate after the freeze |
| M-REREAD-SONNET | RR: split-expert re-read reorder on c1b 832a2eae = equal chunks (ceil(n/m) tokens) + the chunk jobs of one expert block-interleaved in the WGS stream-K positions (B stages per block, B×16, chosen so the pair offset ≈ one CTA share) + a per-CTA position-unit table filled in `wgs_ranges` (cand_reread_sonnet.py md5 5735aed8, generator problems/moe_w4a16/reread_sonnet/make_rr.py; HANDOFF there) | preflight PASS (96 regs, 0 spills, war 2 = c1b; 8/10 kernels byte-identical); host test of the shipped mapping 531 routings 0 fails; localwarm built; **box 0590 (2026-10-29 09:31Z, 8 blocks + A/A, judge + default + 7 split seeds found on the box): smoke OK (33 cases incl. 6-chunk hot experts, max abs diff vs c1b 3.9e-3 / 7.8e-3)**; A/B aggregate **B/A 1.0356 [1.0344, 1.0368]**, A/A 0.9998 ±0.11 % ; **box 0595 diagnosis (2026-10-29 09:42Z)**: smoke OK for v2 (cand_reread_sonnet2.py 19731727 = RR + float wgs_cta_of) and v2z (2z, 235b266a = OKC_RRB 0: position-unit table only); **ncu moe_fused DRAM read (eager cold-L2 launch, c1b / RR / v2)**: bs256 s263009 (3 extra jobs) 632.8 / 603.5 / 602.5 MB = **-29.4 / -30.3 MB** (~39 % of the ~75 MB of re-reads); bs128 s135084 (2 extra) 595.1 / 562.1 / 561.0 MB = **-33.0 / -34.1 MB** (~65 % of ~50 MB); bs256 s4498 (no split) 801.05 / 801.08 / 801.07 MB (unchanged); 4-block A/B vs c1b: **v2z aggregate 1.0078 [1.0045, 1.0110]** (bs128.s135084 1.0151, bs256.s263009 1.0101, bs256.s4498 1.0096 REAL LOSS; bs128.j 1.0135, bs256.j 1.0092, bs32 1.0098 NOISE at 4 blocks); **v2 aggregate 1.0306 [1.0296, 1.0317]** (bs128 j/s4370/s135084 1.0417/1.0337/1.0697, bs256 j/s4498/s263009 1.0529/1.0289/1.0520, bs32 1.0337 NOISE p=.014; bs1/8/16 NOISE). Files: problems/moe_w4a16/reread_sonnet/HANDOFF.md, h200/results/reread_sonnet/{,diag/} ; **FINAL ROUND box 0605 (2026-10-29 10:10Z, 6 blocks + A/A, smoke OK for both)**: v3 (cand_reread_sonnet3.py a066e412 = v2 + divide-free equal-chunk size) aggregate **1.0294 [1.0281, 1.0308]**: bs32 1.0315, bs128 j/s4370/s135084 1.0365/1.0293/1.0691, bs256 j/s4498/s263009 1.0525/1.0272/1.0483 (all REAL LOSS); v3b (3bbac42e = v2 layout, c1b 64+rest chunks) aggregate **1.0320 [1.0304, 1.0336]**: bs32 1.0307, bs128 j/s4370/s135084 1.0421/1.0348/1.0801, bs256 j/s4498/s263009 1.0547/1.0316/1.0506 (all REAL LOSS); bs1/8/16 NOISE. **Stamps c1b -> v3 (median CTA, µs)**: bs256 s263009 join 9.66->8.96, phase-A end 141.4->150.6, B length (b_done_max-a_done_max) 63.2->62.5, doneAs wait med 2.83->2.70; bs128 s135084 join 6.94->6.72, A end 122.8->132.7, B 53.6->54.5; bs256 s4498 (no split) join 8.45->7.92, A end 150.1->156.5, B 69.5->68.4; bs128 s4370 (no split) join 5.73->5.62, A end 125.0->130.0, B 58.1->58.0 | every WGS shape loses — bs32 1.0224; bs128 judge 1.0392, s4370 1.0312 (0 extra jobs), s135001/s135005/s135084 1.0659/1.0648/1.0668 (1/1/2 extra); bs256 s4498 1.0296 (0 extra), judge 1.0517, s263003/s263006/s263009 1.0550/1.0559/1.0494 (2/3/3 extra); bs1/8/16 (code identical) NOISE. So a **fixed loss of 2–4 % on non-split WGS shapes** plus a **split-specific 2–3 %** on routings with split experts: the layout did not win. No ncu bytes were taken, so whether any L2 reuse appeared is **UNMEASURED** ; **0595**: the reorder DOES cut DRAM reads (~30 MB at bs256 s263009, ~33 MB at bs128 s135084; non-split unchanged) but v2 is still a **3.1 % loss**, so the time cost sits elsewhere: (1) v2z (table path only) loses ~0.8 % on every WGS shape; (2) v2 vs v2z adds ~+2 % on routings with NO split expert (bs256 s4498 1.0289, bs128 s4370 1.0337, identical DRAM bytes), i.e. a pure fixed overhead of the RRB=3 build on the launch path (candidates, UNVERIFIED: the runtime integer divide for the equal-chunk size in the routing warp, the region loop in `wgs_prefix`, `S.rgn` checks in the table fill); (3) split routings lose another ~+3.5 % over the non-split ones (bs128 s135084 1.0697 vs s4370 1.0337) in spite of the DRAM drop (side cost of the interleave: UNVERIFIED, not isolated). The float `wgs_cta_of` (v2 vs RR 0590, 1.0306 vs 1.0356) was NOT the main cause ; **0605**: the loss is all in PHASE A (+9-10 µs on split routings, +5-6 µs on routings WITHOUT a split expert, where the position layout is identical to c1b's); the join is not later (0.1-0.7 µs earlier), phase B is the same length and the phase-B doneAs wait is unchanged (dwait med 2.2-2.9 µs both, dspins +2-8 %): the doneAs-wait suspect and the cold-icache divide suspect are both REFUTED. Why phase A of an identity-layout routing is 3-4 % slower under the RR build is UNEXPLAINED (an unverified guess: code generation / placement of the consumer or producer loops changed; v2z, the same table with RRB 0, lost only ~0.8 %) ; **SASS diff (CPU only, PREFLIGHT_DUMP_SASS, WGS moe_fused<false>; c1b 7d9e70d2 / v2z a0405bf2 / v3 c3a8e2ee; 2026-10-29)**: the per-stage loop (where phase A spends its time) is NOT bigger and has no new spill: 8 phase-A instances of 323 instr (N64 329) and 8 phase-B of 326 in ALL three builds, each with 16 HGMMA, 8 LDS, 4 SYNCS, 0 STL/LDL, 96 regs, op multiset equal up to 1-2 IMAD.SHL<->SHF.L swaps; v3's loops equal v2z's. What changed is only ptxas's SCHEDULE of 5 of the 8 phase-A loops (N40, N32, N56, N64, N48; N24/N8/N16 byte-identical) and 6 of the 8 phase-B ones: first-HGMMA index, largest HGMMA-to-HGMMA gap (N40 45->32, N32 32->39, N48 47->40) and DEPBAR positions moved, already in v2z, i.e. from the Smem layout/source perturbation alone. v2z (this schedule change only) lost ~0.8 %; v3 has the SAME stage loops but lost ~3 %, so the schedule explains <= ~0.8 %. v2z->v3 adds +1,968 instr (23,952 -> 25,920) outside the stage loops: inline integer-divide expansions (IABS 0->39, IMAD.HI.U32 +30, MUFU.RCP/F2I +16/+15) and 4 more CALL sites (3 -> 7: 4 in the table-fill/ranges code after the HGMMA region, 1 in the routing chunk-size path guarded by nfj>1). The two CALLs c1b had in the CONSUMER segment code (the 64-bit divide in wgs_cta_of, phase A and B) are gone in v2z/v3, so the consumer got simpler yet phase A is slower. VERDICT: partly a codegen effect (stage-loop re-schedule, <= ~0.8 %); the remaining ~2 % has no concrete SASS cause in the executed phase-A path (no extra instruction in it); the only static correlate is +8 % kernel text (code placement / cold instruction cache after the 256 MB L2 flush) = UNVERIFIED hypothesis, not testable without hardware | **CLOSED, DO-NOT-RETRY** (close rule of 10-29: v3 and v3b both lose > 0.5 % on every non-split seed and neither beats c1b on a split seed). The reorder cut DRAM reads by 30-33 MB (0595) but no variant of it won in time; interleaving a split expert's chunk jobs in the WGS stream-K positions (with equal chunks or c1b's 64+rest chunks) is not to be retried without a new mechanism that first explains the phase-A loss on non-split routings |


## 2026-10-29 — MoE holes (tail + combine, wait + route) on c1b (Opus #1, problems/moe_w4a16/holes)

| id | idea | evidence | result | verdict |
|---|---|---|---|---|
| M-HOLES-BOUND | desk bound of the 29u holes from c1b stamps (bound.py on box 0564, judge + vj_ab seeds) | route ends 2.2-2.7 us vs FAST1 weights landing 3.7-4.4 us at bs1/8/16 (route OFF the critical path; 29u's x1.035 double-counted, KernelLab confirmed); WGS weights issue at the join 4.5/6.1/9.1 us, first MMA x-gated; B spread (max-med) 4.45/6.22/5.15 us; barrier 0.83-1.06; WGS 2-pass final 3.9-7.6 us max (2.5-3.0 per token round) vs skinny single pass 0.6-1.2 | upper bounds: route x1.011 (structural x path), B spread x1.011, barrier x1.007, combine x1.013 (needs ss before the barrier = FINSS0, spills); corrected holes total ~x1.05 (not x1.126); 29u's x1.071 tail/combine-W2 overlap withdrawn (l1b_model) | analysis |
| M-HOLES-TWPF | the WGS final reads p.topk_w only in pass 2 after the barrier; fp32 input, so kernel_fn's .to() is a no-op and the read is cold (source fact). Skinny builds prefetch it (OKC_FINPF=1) | ESTIMATED 0.4-0.6 us per token round | stamp probe queued (opus-holes-finx: final-pass stamps + OKC_TWPF L2-prefetch arm) | pending |
| M-HOLES-BCUT | option 3: classify WGS per-CTA B ends by the stream-K cut (29c method on phase B); bcut.py, exact wgs_range re-implementation VERIFIED on all 3960 decode-0415 records (packA / packB) | decode 0415 (MEASURED): B-end spread 2.8-6.1 us, systematic (rep sd 0.3-0.8 us per CTA); B-geometry R2 0.03-0.22; a perfect geometry model leaves 2.7-5.8 us of max spread; 29c's class (lead 7-13, trail >= 9) gap A -1.4..+1.2, B <= +0.6 us (29c had +7.2 us on standalone bs32 job 0353); at T256, 40-56 % of B-end variance comes from the A end | a static geometry rebalance removes <= ~0.5 us (~x1.001-1.002), not the x1.011 upper bound | **CLOSED for static geometry rebalance** (cause of the CTA-associated spread still unknown, MP5). Note: the decode build orders WGS jobs by EXPERT; standalone c1b puts fat chunks first (finx base arm dumps standalone per-CTA A/B ends to re-check) |
| M-HOLES-FINX | WGS final internals + topk_w L2 prefetch arm (finx_c1b.py 3c7f5ae2, box 0589, judge + vj_ab seeds, 9 cold replays, DBG) | per token round (median CTA, each interval includes one stamp-slot L2 read ~0.3-0.5 us): flag zeroing 0.48-0.64, pass-1 y landed 1.58-1.86, reduce 0.51-0.85, pass-2 (topk_w + y re-read) landed 1.41-1.60, store 0.22-0.35; round 4.1-4.5 us, two rounds (bs256) 7.0-7.5. TWPF arm: pass 2 unchanged (+-0.1 us), combine / event unchanged | **TWPF REFUTED** (topk_w is not the pass-2 bottleneck); the pass-2 y re-read (~1.0-1.2 us per round after stamp overhead) is the removable part -> option 1 = y reuse in a __noinline__ final (+ zeroing after the final), ESTIMATED ~1.2 / 1.2 / 2.4 us at bs32 / 128 / 256 (~+0.4 %) | build GO |
| M-HOLES-BCUT-C1B | option 3 re-check on STANDALONE c1b (fat-first job order) from finx's base-arm per-CTA A / B dump (bcut_c1b.py) | B spread 3.0-6.1 us; B-geometry R2 0.09-0.31; spread left after removing B geometry 2.5-5.8 us; 29c class B gap <= 0.5 us; A geometry -> A end R2 0.58-0.63 at bs32 (29c's phase-A finding holds there) but A end -> B end only R2 0.10 at bs32 (0.46-0.81 at bs128 / 256) | static geometry rebalance <= ~0.5 us | **CLOSED** (same as decode) |

### 2026-10-29 model-race findings (KernelLab, from Yannic's MoE math-puzzle race; dev/research/yannic/MODEL_RACE_moe_puzzles_2026-10-29*.md, GROKBOT_answer_2026-10-29w_rewrite_catalog.md)
- DO NOT: store (1+w) as fp32 in the block scales (+3.1 MB/expert, ~+0.66 us); fold (1+w) into U or W2 (lossy, error 0.46-1.3 %, illegal); use fp64 for the O1 3-term combine (changes nothing); lay the combine out as one CTA per pair (the counts don't support it); defer rho(q) past the FP8 rounding (legal, but error 4.27 % -> 5.18 %, no gain).
- FREE exact rewrites (fp32-exact on CPU; use only when touching the code): rsqrt(ss/4096 + eps) == 64*rsqrt(ss + 4096*eps); silu(g1*a)*g1*v == g1^2 * a*v*sigmoid(g1*a), so G = g1^2*g2 can move into the post-expert norm as eps/G^2. g1 inside the sigmoid stays; pushing g1 through silu is WRONG (7.7e-2 > tol).
- O1 numerics risk CLOSED: worst-case condition number kappa ~8.4-9.0 (3.7-5.2 with outliers) vs ~123 needed for a 3 % rho error; typical kappa 1.000-1.002.
- LEAD L1 (desk count queued with Opus #1): the MoE combine folded into the unpooler in split-K form at decode T<=8 (ESTIMATED <= +0.7 %). ss accumulates across output tiles, not split-K pieces.
| M-HOLES-FFP | WGS final pass 2 without the L2 re-read, as a __noinline__ final (cand_ffp.py 0bd6a58c) | preflight vs c1b: whole WGS kernel rescheduled (opcode-sequence match 0.68), new consumer war site (war 3 -> 4), call stays in the kernel image (CALL.REL.NOINC) | — | **REJECTED at preflight**: __noinline__ does NOT isolate the main loop's allocation here |
| M-HOLES-FFPI | same idea edited in place: pass 1 parks each local route's y slice (2 float4 / thread) in the idle ring smem ([slot][NT][2] after a 1 KB red area), pass 2 reads it back (cand_ffpi.py b13c6952, make_ffp.py inline) | preflight PASS: WGS main loop byte-identical (21612 / 23632 instrs incl. registers, targets normalized), war 3 same sites, 0 spills, LDG 269 -> 253, LDS 602 -> 618; skinny / fallback identical | smoke 0613 LOCAL_CHECK OK, WGS bs32/33/128/256 bit-identical; **A/B 0614 (vs c1b, 18 keys, 8 blocks + A/A): NOISE 0.9992 [0.9979, 1.0005]**, A/A-corrected 0.9993 p = 0.33, paired 0.9993 [0.9983, 1.0003]; all keys NOISE after Holm (raw wins bs32.s777033 0.9932, bs128.s777128 0.9966; raw loss bs32.j 1.0055); bs256 ~1.000 | **NOT ADOPTED** (needs REAL WIN); decode port (D-FFPI-PORT) not started. The finx pass-2 interval overstated the removable time (every STX1 interval carries a stamp-slot read) |
| M-REREAD-KIMI | Kimi's split-expert re-read reorder (problems/moe_w4a16/reread_kimi/cand_rr.py 60ec37b1; WGS 112 regs) | box 0611: the first bs32 WGS launch FAILED (cooperative launch: too many blocks, grid 132). Raw block-0 B/A before the failure: bs16 1.09 / 2.60 / 2.69 / 3.18 (MID reorder catastrophically slower), bs1 / bs8 ~1.00. Phase-A SASS: hot loop +1 instr, peak live GPRs 83 -> 99 | CLOSED on runtime failure; no re-roll. Together with M-REREAD-SONNET the re-read reorder lane is CLOSED / DO-NOT-RETRY in this form | — |
| M-REREAD-KIMI-REVIEW | DeepSeek review of cand_rr.py 60ec37b1 (dev/research/review_reread_kimi_deepseek.md), post-close | F1 (verified by reading, MID): doneA is credited by the LOGICAL band (cand_rr.py:2693-2696) while the stores use the PERMUTED rr_unit (:2652, :2675), so the phase-B gate (:2417) can read job j's upper inter before the sibling band writes it: a RACE. F2: __maxnreg__(112) (:3526) makes the 576-thread block unplaceable, which explains 0611's cooperative-launch failure. Fix for F1 would be to credit the physical jobs (as WGS does via doneAs) | lane already CLOSED; recorded so any future reorder credits PHYSICAL units | — |
| M-MEGA-B-SINGLEOWNER | megakernel race (b): Kimi's single-owner dynamic B at WGS (whole 16-stage B units claimed by CTAs as they finish A, no stream-K split) | CPU replay dev/research/megakernel/opus_singleowner_sim.py on decode 0415 (MEASURED A ends + fitted per-stage B cost 1.1-2.0 us; LPT order, free readiness, zero claim cost): B end **+8.6 / +12.7 us at T=32, +9.3 / +10.1 at T=128, +0.2 / +1.2 at T=256** vs today's stream-K; fluid perfect-balance bound only 2.9-6.5 us below today | DERIVED loss at every WGS shape (units are 18-33 us) | **killed before building**; tie-break dev/research/megakernel/tiebreak_opus_b.md (barrier-free MoE realistic +0.15 % / best +1.18 % decode) |
| M-FEED-PROBE | KernelLab 29ze §5.2 "c1b stream decomposition" (dev/probes/feed_probe_2026-10-29, 88f5b71b; review REVIEW_opus1.md, fixes 29zh): V1 c1b / V2 no-math / V2f no-math + no final / V3 pure stream of the traced units in c1b order / V4 contiguous / V4b contiguous with c1b per-CTA counts | box 2026-10-29 14:33Z, jobs 0637 (+ 0638 riders), 2 processes x 100 rounds, judge seeds, equiv + ref checks OK everywhere; results h200/results/feed_probe_2026-10-29/ | MEASURED (median us, bs 1/8/16/32/128/256): structure V2f-V3 = 5.7 / 7.6 / 8.6-9.0 / 10.0-10.3 / 12.6 / 17.8-19.1; math V1-V2 = 0.8 / 1.2 / 0 / 7.5-7.9 / 7.8 / 10.2-10.5; final V2-V2f = 0.5 / 0.8 / 1.1 / 4.3 / 4.1-4.4 / 8.4-8.5; order V3-V4b = -0.3..+0.4 (bs256 -3.5..-4.5); total over pure stream V1-V3 = 7.1 / 9.6 / 9.9 / 22.1 / 24.7 / 36.4-38.1 | Rule A (drop barrier-free if V2f-V3 < 1.5 us at bs1-32): **FALSE** (keep structure ideas). Rule B (repack lane if V3-V4b >= 5 us at bs16 AND bs32): **FALSE** (unit order / layout closed). CAVEAT: the harness flushes with add_ (read + write, dirty L2) while the judge only reads (TASK.md:67), so absolute us are high (V1 bs1 38.1 vs judge ~28) and V2f-V3 is probably understated | re-run with a read-only flush for absolute TB/s (~3 box min); the lead is MoE structure at bs <= 16 + exposed math / final at the WGS shapes |
| M-R2-STP | round 2 structure-split stamp probe (problems/moe_w4a16/round2: stp_c1b.py from fp_c1b, own dbg layout, write-only; arms V1n / V1s / V2f / V2fs / V3 / V3s, read-only flush, judge seeds, 2 processes) | local sm_120 iteration OK (all stamps filled, gate path runs; not H200 numbers) | box line staged #HOLD (jobs.sh stp) | decides C1 (gate_c1.txt) and reads Kimi's K1 premise (credit lag, tails, weight-wait fraction) |
| M-R2-C1 | B-entry L2 prefetch (design_opus1 section 2 C1): the WS helper, after its last phase-A epilogue, sends the CTA's next 3 B units beyond the ring to L2 in ONE contiguous cp.async.bulk.prefetch.L2 (cand_c1pf.py; OFF codegen twin cand_c1pf_off.py, K = 0 via p.zero) | preflight PASS vs c1b: regs / war unchanged, 0 spills, WGS / fallback identical, +34..42 instr; skinny hot loops reordered (ratio 0.89-1.0; v1 in-loop placement 0.49-0.83 rejected, noinline +12..16 regs rejected); local sm_120 checks OK | box lines staged #HOLD (runs only if the stamp gate says GO) | pending |
| M-R2-C2 | WGS single-pass final via sum-of-squares partials in the B epilogue (design_opus1 section 2 C2) | gate probe (round2/tmpexp/c2probe.py): only the epilogue's shared-memory atomicAdd per token -> WGS spills 0 -> 260 stores / 708 loads, instr +20.9 %, war 3 -> 11 | not run | **REJECTED at preflight** (no register room for any ss work in the WGS epilogue; upholds Kimi's final-pass objection; see FINSS0 / FINC / FIN2 / FFPI) |
| M-R2-K2 | Kimi's K2, define-only: skinny builds OKC_WSB=0 + OKC_WSRF=1 (per-warp slot release, compute-side refill; WSBL tail off) (round2/cand_k2.py) | preflight PASS: regs 143 / 141 / 141, 0 spills, BAR 14 -> 12, **war 2 / 9 / 10 -> 7 / 15 / 15** (slot-empty arrives with LDS in flight: review needed) | box lines staged #HOLD | pending; promotion blocked on the war review |
