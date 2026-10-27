# muse_moe_w4a16

Written 2026-10-27 ~21:10 UTC by the Grok documentation lane. Numbers are copied from the cited source. Judge checks are cross-node (believe a single-check delta only above **2%**, tail 3%; `dev/research/NOISE_LEDGER_2026-10-27.md:39`). In-prepare paired labs are the trustworthy A/B. H200 dev-box runs are a different node from the judge. Local sm_120 (5070 Ti) is correctness only.

`h200/BOARD.json` still pins this row to `cand_r19_fc.py` / job `9578a411` / judge 1.93 (`h200/BOARD.json:24-32`). That matches the live board below. The decode pin in the same file does not (see `decode_layer.md`).

## Current state

Live board (`okc leaderboard muse_moe_w4a16 --json`, 2026-10-27):

| | |
|---|---|
| Rank | 244 / 930 (243 ahead). Leader Abarbir12 **2.6196×**. `to_first` **1.3573** |
| File | `problems/moe_w4a16/cand_r19_fc.py` (md5 `7e0bf974e0e6c79fbde194302c82d191`; NOTES short `7e0bf974`) |
| Scored job | `9578a411f18646a5` **1.93×** (leaderboard prints 1.93; root NOTES **1.930× [1.901, 1.959]**). `value` 6968.03 µs. 9 attempts |
| Exact-file check | `5b993804feaf4d88` **1.928× [1.899, 1.957]**, 5/5, prepare 105.2 s (`problems/moe_w4a16/NOTES.md:658`) |
| What it is | r18_fc plus mkw hot/cold hybrid at buckets 256/512/1024 and one-pass W128 for bs 1025–2048. Buckets 1–128 unchanged |
| Reviews | Kimi CLEAN (`dev/research/kimi_presubmit_moe_r19fc.md`) and Grok 4.7 CLEAN (`problems/moe_w4a16/REVIEW_grok_r19fc.md`). Submitted (`NOTES.md:566-569`) |

`problems/moe_w4a16/submission.py` md5 `dded76ec66ac846ec5bda7cdba314030` is **not** this file.

Best candidate not on the board: **`r20/cand_r20_fc.py`** (md5 `06c8d8f01d680730ffd6bbef7a021610`).

| file | md5 (short) | check | score | review |
|---|---|---|---|---|
| `r20/cand_r20_fc.py` | `06c8d8f0` | `8bac3aa1cd0a4af0` | **1.9754× [1.946, 2.005]**, 5/5. bs128 211.6 µs 2.186×, bs256 268.5 µs 2.323×. Sweep on judge 91+181 sizes, worst 4.0e-4 vs r19. wsk prepare 46.4 s | Kimi + Grok fc-delta CLEAN (`NOTES.md:656-657`). **Not submitted.** H200 soak (item S) is the remaining gate (`NOTES.md:45-73`) |
| `r20/cand_r20_fb.py` | `a507374d` | `c66627ca60e141bb` | **1.9775× [1.948, 2.007]** | same kernel family as fc; fence+coop+WS_MINBS. Superseded by fc's prepare sweep |
| `r20/cand_r20_fa.py` | `82ac212a` | `e197b55008564161` | **2.0025× [1.973, 2.033]** | **Do not submit.** Missing `fence.proxy.async.shared::cta` on the consumer WAR (`NOTES.md:635`, Astra). FA/FB/FC differ by node noise; root NOTES mean ≈ 1.985× vs row 1.930× (`NOTES.md:655`) |

Three draws of one kernel: FA 2.0025 / FB 1.9775 / FC 1.9754. The +2.8% vs the 1.930 row is above the 2% MoE threshold (`NOTES.md:655`). Still not a swap until the soak passes.

In-flight lanes (do not edit `r21/` or `r21k/`):

| owner | folder | goal | budget | state at KB write |
|---|---|---|---|---|
| Opus 4.5 / claude-opus-5-5, thread still running | `problems/moe_w4a16/r21/` | fsk: fused split-K column strips for bs ≤ 64. One persistent CTA/SM, TMA producer + 16 mma.sync consumers. Base is r20_fc minus wsk/mkw in the lab | ≤ 3 MoE checks before 00:00 UTC 10-28, then ≤ 4 until 12:00 UTC (`NOTES.md:669`) | Design `DESIGN_r21.md`. Local sm_120 twin `r21/t_fsk.py` ALL OK (`NOTES.md:12-15`). Lab file `r21/cand_r21b_lab.py` (md5 `77b92636` in the handoff; file mtime 21:05). **No judge job id** in `r21/*.md`. Hypotheses H1–H5 written before the check (`NOTES.md:28-40`) |
| Kimi K3.1 Pro, thread still running | `problems/moe_w4a16/r21k/` | zgc: keep r20_fc GEMMs; K2 epilogue writes z and a grid-wide flat combine. Removes K3. Adopt only if paired ratio ≤ 0.97 | ≤ 2 checks today, then ≤ 4 (`NOTES.md:669`) | `DESIGN_r21k.md` + `cand_r21k_zgc.py` and `cand_r21k_zgc_lab.py` on disk (mtime 21:04–21:07). `r21k/NOTES.md:11-15` still says "none yet / no candidate". **CONFLICT** (notes vs files). No check id |

Scale-index compression (M10) is a separate verifying pair (DeepSeek + Grok), not an implementation lane. Status VERIFYING (`dev/research/ideas/BACKLOG_2026-10-27.md:55`).

## TRIED ledger

### Lineage (what actually moved the geomean)

| id | idea | variant / where | evidence | result | verdict | why | revisit-if | source |
|---|---|---|---|---|---|---|---|---|
| M-C1 | Fused 3-kernel NVFP4 MoE | `cand_tune1.py` | judge `71d70249eb764712` | **1.229× [1.211, 1.248]**. x-load serialization bug found after | REJECTED as shipped; bug fixed in C2 | serialized x loads | — | `problems/moe_w4a16/NOTES.md:1417` |
| M-C2 | x-load fix, 3-op scale, adaptive tile, 62-variant sweep | `cand_tune2.py` | judge `8a9a84f4e8104117` | **1.571× [1.547, 1.594]** | ADOPTED into C3/F1 | first real fused win | — | `:1418` |
| M-C3 | + x L1 prefetch knob + cooperative single kernel | `cand_tune3.py` | judge `304f643c1aef4ac6` | **1.574× [1.550, 1.598]**. Cooperative path never won | ADOPTED table; coop path REJECTED | coop path did not win the sweep | — | `:1419` |
| M-F1 | Frozen C3 table, TUNE=False | `cand_tune3_frozen.py` | judge `b8e6315041e5495d` | **1.589× [1.565, 1.613]**. bs1 36.9 µs 2.10× … bs256 375.5 µs 1.65× | ADOPTED then superseded | first submit-shaped freeze | — | `:1420` |
| M-NW | BF16 post-norm weight stays BF16 (rules) | `cand_tune3_frozen_bf16nw.py` | judge `296cb7621caf47f3` | **1.578× [1.554, 1.601]** | ADOPTED as the rules-clean base | Kimi: storing BF16 weights as FP32 | — | `:1543-1548` |
| M-R8 | K3 y-load hoist bug fixed; cp.async at bs128/256 | `cand_r8_f1cpa.py` | lab `a4e2cc35372e4944` **1.642×**; exact `22f682fdee9147f0` **1.635×** | both ~1.64× | ADOPTED | r5/r6/r7 self-test failed → silent Marlin ~1.00× | — | `:1388`, `:1567-1631` |
| M-R11 | xs / register-ring table | `cand_r11_f3.py` | judge `1d9780b0f6f24c10` | **1.677× [1.652, 1.702]** | ADOPTED (F3) | F1 1.672, F2 1.660 were worse or noise | — | `:1724` |
| M-R14 | K2 prologue kept above `griddepcontrol.wait` + selective U2 | `cand_r14_fm.py` | judge `3c73ea2804d64be1` | **1.694× [1.669, 1.720]** | ADOPTED | ptxas had sunk W2 loads on sm_90 | — | `:1384` |
| M-R15 | 2 row-blocks / warp (RB2) at bs1/8/16/32 | `cand_r15_f1.py` | judge `6d87ac45ffac4ea3` | **1.746× [1.720, 1.772]** | ADOPTED | halves x-load work per weight byte | — | `:1380` |
| M-R17 | DFL lazy flush + a4k1L3 at 256/512 | `cand_r17_fe.py` | judge `0c5cbce7f30d48c7` | **1.796× [1.769, 1.823]** | ADOPTED (was the row; board then 1.741) | K1 releases per expert; K2 polls. Spill-free vs r16 DF | — | `:1231`, `:1090` |
| M-R18 | L13 dequant (9 int ops / word) | `cand_r18_fb.py` | check `e5a844c557104e52` **1.900×**; scored `388ba81a` **1.912×** later withdrawn for r18_fc **1.898×** (`c03d2023784f4176`) | +~0.10× over r17 | ADOPTED into r19 base | lossless; 2 fewer FMA-pipe ops | — | `:909`, `NOTES.md:549` |
| M-R19 | mkw W128 hot/cold hybrid | `cand_r19_fc.py` | check `5b993804` **1.928×**; scored `9578a411` **1.930×** | **board** | ADOPTED | paired bs256 −33.7/−35.0 µs (−11%); bs1024 −277 µs (−31%) | — | `:658-665` |
| M-R20 | wsk Fh at buckets 128 and 256 | `r20/cand_r20_fc.py` | `8bac3aa1` **1.9754×** | lead, not the row | ADOPTED as candidate; soak open | warp-specialized wgmma, NC4 KS1 KPS4 S4 NT32 | submit after soak S | `:47-61` |

### Routing, prefetch, launch tax

| id | idea | variant / where | evidence | result | verdict | why | revisit-if | source |
|---|---|---|---|---|---|---|---|---|
| M-PFD | L2 prefetch of own weights | pfd 1–8, per-lane or bulk, round 2 | judge lab `f9f17633f8aa4c82` | worse **3–13%** (bs16 K1 83.9 → 93.5 µs with p1l). Score **1.548×** vs F1 1.589× | REJECTED | extra traffic, not latency-bound | — | `:1493-1499` |
| M-EVF | `evict_first` on weights | same lab | `f9f17633` | neutral to slightly worse | NEUTRAL / drop | no win | — | `:1494` |
| M-W2PF | Prefetch W2 into L2 during K1 | 8–48 MB | `f9f17633` | neutral at best (16MB@2 ties); 8–48 MB@0 worse | REJECTED | — | — | `:1494` |
| M-WARM | Cold vs warm L2 on 1–2 experts | LAB warmcold | `f9f17633` | warm only **5–10%** faster | REFUTED (latency-bound hypothesis) | in-SM / issue bound, not DRAM latency | — | `:1495-1497` |
| M-SMS | Cut grid to 132/99/66/33 SMs | LAB smscale | `c59ef1f562db4cb5` | DRAM time and SM time add. At 132 SMs ~1.6 IPC; at 33 SMs ~3.4 IPC | REFUTED (overlap hypothesis) | prefetch depth cannot hide loaded latency | deeper ring was the follow-up; it became CPA | `:1508-1513` |
| M-XLOC | Same 8 tokens on 8 experts vs distinct | LAB xloc | `c59ef1f5` | K1 59.8 vs 67.5 µs (~13% when x misses L1) | measurement | x reuse is real at tiny N | — | `:1514-1515` |
| M-NULL | Routing built once per call (I5) | null-kernel measurement asked | H200 P1: launch+routing **2.6–5.4 µs** over an empty graph | cost confirmed; a build was not adopted | DISPUTED as a build | prologue must stay inside the timed call | only if a measured prologue cut is ≥ 1% and stays in-call | `BACKLOG_2026-10-27.md:52` |
| M-I4 | bs1 "165 tasks / 1.25 wave" | idea list | source read | bs1 K1 already uses 32-row tiles, **~660 tasks** | REFUTED | premise wrong | — | `BACKLOG:94`, `VERIFY_moe` I4 |

### K1

| id | idea | variant / where | evidence | result | verdict | why | revisit-if | source |
|---|---|---|---|---|---|---|---|---|
| M-CPA | cp.async smem weight ring vs register ring | r4 unrolled, then r5 compact | C6/C7 labs; adopted from r8 onward on large bs | deeper rings ruled out at bs ≤ 32 by A's sweep; CPA won at 128/256 after the K3 bugfix | ADOPTED at large bs | register ring wins small N; ring wins when bytes dominate | — | `:1621`, `:1521-1527` |
| M-RB2 | 2 row blocks per warp | r15 F1, bs1/8/16/32 | `6d87ac45` **1.746×** | +2.8% vs r14 1.694 | ADOPTED | x-path was 15–20% at bs16/32 | — | `:1380` |
| M-KS8 | bs1 K2 KS8×RB2 (FA of r17) | 264-CTA grid | in-prepare −0.5..−0.8 µs four times; judge **+2.4 µs twice** | lost | REJECTED | 2 waves once ≥ 3 local experts | — | `:1102-1103` |
| M-CR | Co-resident pipelined K1/K2 | r17 | in-prepare | **+4..+21 µs** | REJECTED | K1 at 1 CTA/SM costs 7–13 µs | — | `:1103` |
| M-RE | Eager per-task flush | r17 | in-prepare | lost (listed with the refuted set) | REJECTED | — | — | `:1104` |
| M-W13 | L1-allocating weight loads W1/W3 | r17 | in-prepare | **+2..+11 µs** | REJECTED | helps only a pure stream | — | `:1104` |
| M-A4-128 | a4k1 at bucket 128 | r17 | in-prepare | **+4.5 µs** | REJECTED | — | — | `:1104-1105` |
| M-A4K1 | dequant-once K1 (KS2 RB2, ≤32-token tiles, 1 CTA/SM) at 256/512 | r17 FE `a4k1L3` | `0c5cbce7` **1.796×** | part of the adopted FE table | ADOPTED at 256/512 | not at bucket 128 | — | `:1095-1098` |
| M-SPILL | r16 DF "release cost" was a spill | sm_90 regprobe | K1 bs256 **+11 µs with DF off**; 7 LDL+2 STL per super-step vs 1 LDL | the +14.7 µs was spill, not the MEMBAR | REFUTED | REL2 or bar.sync in the tail caused the spill | DFL is the fix (adopted) | `:1115-1119` |
| M-I1 | bs256 cold K1 at 2 CTA/SM, dequant once | ncu of the kernel the profile runs | H200 P3: cold K1 **160 µs at 2.49 TB/s**, DRAM 52%, SM 54%, occ 24%, 128 regs, stalls = compute latency | premise not met | REJECTED | r20 Fh already beats the hybrid by 7.6% at bs256 | — | `BACKLOG:48` |
| M-I3 | Stage x once per task at bs ≥ 128 | ncu sector split | H200 P4: x = **19.2%** of weight L2 sectors; ~97% of stalls non-memory | — | REJECTED | below the 25% bar | — | `BACKLOG:49` |

### K2

| id | idea | variant / where | evidence | result | verdict | why | revisit-if | source |
|---|---|---|---|---|---|---|---|---|
| M-U2 | U2 ring unroll on every kernel | round 10 C1 | judge `4f7226a6f4204b68` **1.645×** | worse than F3 1.677× | REJECTED as "everywhere" | icache / code size | selective U2 was kept in FM | `:1760-1762` |
| M-PW | Prologue-wait fix (loads stay above gdc.wait) | round 10 | C1 sweep called PW neutral; FM table kept PW on every register K2 | **1.694×** on `3c73ea28` | ADOPTED in FM | ptxas sink was a real bug | — | `:1754`, `:1384` |
| M-SK | K2 split-K / wave quantization | KS4, r12 stream-K | round 11/12 notes | KS4 **+2.5 µs**; stream-K **neutral** | REJECTED / NEUTRAL | does not close the K2 tail | — | `:970-971` |
| M-K2-1 | K2 at 1 CTA/SM | r17 era | in-prepare | **+20.8 µs** | REJECTED | — | — | `:971` |
| M-FL | FL1 / FL3 poll elision | r17 | in-prepare | DFX **+0.7..+1.3 µs** | REJECTED | — | — | `:970-971` |
| M-IL | IL / IL2 inter layouts | round 10 C4 | `152ae053` timed M **1.694×**; in-prepare IL/IL2 neutral or slightly worse | no table change | NEUTRAL | — | — | `:1809` |
| M-K2ENG | Give K2 the wsk engine before K1 | idea I6 | verifiers | parked inside r20 stage 3 | UNTESTED as a redirect | do not time K2 before the K1 A/B | after fc is the row, one K2-alone column | `BACKLOG:47`, `VERIFY_moe` shortlist |

### Combine

| id | idea | variant / where | evidence | result | verdict | why | revisit-if | source |
|---|---|---|---|---|---|---|---|---|
| M-FZ | Fold combine into K2 (last-arriver, end of CTA) | r3 `fz` | judge `c59ef1f5` | **much slower**: bs16 127→158, bs32 172→221, bs128 295→485, bs256 **380→590 µs** | REJECTED | last CTA serializes the combines | a grid-wide combine that does not serialize (that is r21k zgc, in flight) | `:1506-1507` |
| M-FZ2 | Per-task fused-combine arrival | local | round-2 note | stalls on in-flight ring loads | REJECTED | K3 is only ~0.6–1 µs in the PDL chain, so fusion upside ≤ ~1 µs | — | `:1517-1519` |
| M-FUSE | FEATURES FUSE retest on mkw buckets | not re-run after mkw | backlog M1, second-hand | lost before mkw (ring-load stalls) | UNTESTED on mkw | old loss was the arrival fuse above | only after r20/r21 small-batch settles, and not the last-CTA design | `BACKLOG:46` |
| M-SSQ | Split-H + SSQ epilogue / SGLang TRTLLM K3 | idea M5 | not measured on r20 | — | UNTESTED | after the r20 A/B | if combine is still ≥ 9 µs after zgc/fsk | `BACKLOG:50` |

### DFL / in-grid sync

| id | idea | variant / where | evidence | result | verdict | why | revisit-if | source |
|---|---|---|---|---|---|---|---|---|
| M-DF-SPILL | Fat DF (DFg/DFw/DFd/DFz) inside the HMMA loop | r16 | sm_90 regprobe | spills; K1-alone +11 µs at bs256 with DF off | REJECTED | register allocation, not the fence | — | `:1115-1119` |
| M-DFL | Lean flush: counts precomputed, `__syncthreads` in phase_loop, no REL2 | `cand_r17_fe.py` | `0c5cbce7` **1.796×**. Poison 0/5, NOPOLL control 5/5. Sanitizers 0 | adopted | ADOPTED | keeps the board's 128-reg allocation | — | `:1098-1108` |
| M-HANG | Plain-launched in-grid polling off the judge | serving tiny probe | local sm_120 prepare **hung** | — | BLOCKED off-judge | co-residency is not guaranteed without a cooperative launch | serving must use DF-off or `cudaLaunchAttributeCooperative` | `NOTES.md:662` |
| M-COOP | Cooperative attribute on wsk | fc vs ordinary launch | paired lab `940fe6badaf345a0` | C11−C10 at bs128 **+0.15 / +0.21 µs**, bs256 **−0.00 / +0.02 µs**. Bitwise equal | ADOPTED (free) | H17 holds: coop ≤ 1 µs. The 2–3 µs cross-machine gap was node noise | — | `:171-177` |
| M-FENCE | `fence.proxy.async.shared::cta` before consumer empty arrive | fb/fc, 12 arrives | SASS audit; score FA 2.0025 vs FB 1.9775 vs FC 1.9754 | contract fix, not an observed bug. Score delta is node noise | ADOPTED in fc | PTX requires it for LDS → async-proxy overwrite. Astra/Argon/Grok | do not ship FA | `:94-100`, `NOTES.md:635` |
| M-SWEEP | Prepare launches every cooperative grid before enable | fc, 272 sizes | `8bac3aa1` sweep ran, worst 4.0e-4 | refusal keeps r19 for that bucket | ADOPTED | a refusal inside capture invalidates the capture | — | `:196-205` |

### mkw / wsk

| id | idea | variant / where | evidence | result | verdict | why | revisit-if | source |
|---|---|---|---|---|---|---|---|---|
| M-MKW | ckw-style W128 hot/cold | r19 FC | paired lab inside the r19 checks; exact `5b993804` | bs256 **−11%**, bs1024 **−31%**, bs1536 **−40%**. mkw alone loses at ≤ 512 if it replaces the whole bucket (latency, 8 warps/SM) | ADOPTED as hybrid | hot experts only | — | `:663-665`, `NOTES.md:555` |
| M-WSK-SM | wsk at bs 8–64 | r20e lab | judge `7ad9029cfd134216` (timed path is r19, **1.932×**) | Fh vs B: bs8 **+9.3/+9.5**, bs16 **+10.8/+13.4**, bs32 **+1.6/+2.5**, bs48 **+1.0/+1.1**, bs64 **+0.3/−2.1** µs. No bucket qualifies | REJECTED in this shape | task granularity vs x traffic. KS1 tasks ~20 µs, 4–5 per CTA | only a redesign (fsk / zgc), not another NT/KPS tweak | `:125-155` |
| M-WSK-BIG | Fh at 128 and 256 | H200 P1c + judge FC | P1c: bs256 **−30.6/−28.4 µs (−10.9%/−10.2%)** vs FC hybrid; bs128 **−6.4%**. Judge FC bs128 2.186×, bs256 2.323× | wins | ADOPTED in fc for bs ≥ 91 (128) and ≥ 182 (256) | WS_MINBS 91: bs 65–90 stay on r19 (Fc/Fk lost at bs64) | — | `NOTES.md:602`, `:91-93`, `:59` |
| M-NT64 | NT64 (Fp/Fq) vs Fh | r20e | `7ad9029c` | Fh beats Fq at normal 128 (**+9.8 µs** for Fq), 181, 256 (**+5.8 µs**). Fq wins at bs362 (**−12.2 µs, −3.8%**) and on skew (bs255 Fq 150 µs) | REJECTED at scored shapes | hot experts > 32 tokens only at the top of the bucket | a bs300 point if a nearby-only split is worth a check | `:146-148` |
| M-SKEW | Fh vs r19 hybrid on skewed bs255 | r20e | `7ad9029c` | B 286.9 µs (≈ SGLang 293), H 192.4, Fh 200.7, HWh 193.4, Fq 150.2. Fh is 4% behind H, not ≥ 10% | REJECTED (H14). Keep Fh | the 1.019× cliff was the **r18 board path**, not r19/r20 | — | `:143-145`, `NOTES.md:650` |
| M-KPS | Deeper ring, smaller stages (KPS2 S8 vs KPS4 S4) | r20 | design + r20e Fm/Fn | KPS4 S4 beats KPS2 S8. Fm/Fn stay **+6 µs** behind B at bs16 | REJECTED | — | — | `:84`, `:150-151` |
| M-SCALE4 | Share one scale per k64 via a 4-byte x permutation | designed, not built | static accounting | K1 x-warps pay what consumers save | REJECTED as a build | free only for K2 | — | `:83`, `:210-212` |
| M-TMA-J | Contiguous TMA vs LDG on a judge node | r20b | judge `78ea6fad54d24821` (timed FC **1.933×**) | 512 MB: LDG **4.31–4.37**, TMA ≥ 8 KB **4.38–4.41 TB/s** | measurement | this is a contiguous copy, not the touched-expert pattern | fsk H1: touched-expert TMA must beat ~3.6 before bs≥16 can win | `:522`, `dev/kl_probe/moe_feed_2026-10-27.md:19-22` |
| M-FEED | Flat LDG of touched experts on the judge | r16-era LABSTREAM + weight-only probe | moe_feed, checked against logs | **3.5–3.7 TB/s** touched; weight-only **3.57**. Rental `dram_cuda` 4.40 is **not** a judge node | measurement | steady feed is already at the judge's flat-read rate | do not plan from 4.4 TB/s | `moe_feed:19-22`, `NOTES.md:671` |

### Compression / dequant

| id | idea | variant / where | evidence | result | verdict | why | revisit-if | source |
|---|---|---|---|---|---|---|---|---|
| M-DQ9 | NVFP4 dequant under 9 int ops / 32-bit word | exhaustive layout search | 92.6M + 734k configs, **0 hits** under 8 ops | L13's 9 ops is optimal in that family | REFUTED | SASS: 9 dequant + 2 scale + 4 HMUL2 + ~5 overhead | — | `:206-209` |
| M-DQL | 4-op fake dequant | r18b lab probes | `profiles/cand_r18b_lab.2d362ba7…` via moe_feed | **−4.3% to −5.6%** at bs16/32 K1/K2, on the **older 11-op** dequant | measurement | upper bound; L13 has less left (≤ 1 op) | — | `dev/kl_probe/moe_feed_2026-10-27.md:13-16,65-68` |
| M-HS | Drop half the scale HMUL2s | same | r18b | **−1.6% to −2.6%** | measurement | small | — | `moe_feed:65-68` |
| M-CODES | Entropy-code the 4-bit codes | kernel boards | measured **4.000 bits** (randint 0..255) | — | REJECTED on kernel boards | uniform by construction | only a real checkpoint histogram | `BACKLOG:57`, `NOTES.md:673` |
| M-SC | Lossless E4M3 scale index | scales ≈ 11% of bytes; **3.715 bits**, 31 values, top 16 = 98.69% | offline count | −2.8…−5.4% bytes claimed | UNTESTED in a kernel | two verifiers still running | after VERIFY_bundling agrees, and only if the LUT is ≤ the byte win | `BACKLOG:55`, `NOTES.md:673` |
| M-FP8 | FP8 weight bank | idea L3 | verifier | **3.43% error** and **+78% bytes** | BLOCKED (rules) + REJECTED | lossy prepare bank | — | `BACKLOG:94` |
| M-L1IMG | Drop in a production NVFP4 SM90 MoE from the image | survey | image kernel is MXFP4 / SM100 / Humming; Marlin JIT > 300 s | no legal drop-in | BLOCKED | the baseline already is the image kernel | — | `BACKLOG:94` |
| M-YBF | Store `y` as BF16 | idea M6 / I9 | not measured as a score | ~+0.3% claimed | UNTESTED | ride-along only | a paired lab, not a check | `BACKLOG:51` |

### Sync bugs and protocol (measured as correctness, not score)

| id | idea | variant / where | evidence | result | verdict | why | revisit-if | source |
|---|---|---|---|---|---|---|---|---|
| M-K3BUG | K3 y loads hoisted above `griddepcontrol.wait` on sm_90 | r5a / r6c8 / r6_c3t | self-test failed → Marlin, ~1.00× | fixed in r8; lab **1.642×** | REJECTED until fixed; then ADOPTED | silent fallback | any new K3 must keep loads below the wait; SASS-check it | `:1388`, `:1568` |
| M-SINK | K2 W2 prologue sunk below gdc.wait | r14 FM | judge `3c73ea2804d64be1` | **1.694×** after the fix | ADOPTED | ptxas on sm_90 | — | `:1384` |
| M-DUP | Duplicate local expert gate credited to first slot | r4/r5 K3 | local eager and graph | PASS on duplicate-expert routings | ADOPTED | REVIEW_EARLY finding 1 | — | `:1528-1529` |
| M-SOAKBUG | Local soak "75% mismatches" | `r20/rev/soak_graph.py` first run | rerun **0 / 2,000** at 6 scored shapes, twice, plus nearby | script bug, not a kernel bug | REFUTED as a kernel fault | pool held dead input dicts | keep inputs alive; H200 soak still required | `:190-195` |

Row count in the tables above: **70**.

## Do not retry

Structural losses only. Noise and single-node ties are in REVISIT, not here.

- Own-weight L2 prefetch (pfd): 3–13% slower. `f9f17633`.
- Fold-combine into the last CTA (`fz`): bs256 380→590 µs. `c59ef1f5`.
- Fat in-loop DF (r16 DFg/DFw/DFd/DFz): it spills; the "+14.7 µs release" was the spill. DFL replaced it.
- bs1 K2 KS8×RB2, co-resident K1/K2, L1-allocating W loads, a4k1 at bucket 128, K2 at 1 CTA/SM. `:1102-1105`, `:971`.
- U2 unroll on every kernel: 1.645× vs F3 1.677×. `4f7226a6`.
- NVFP4 dequant below 9 int ops/word: 0 layouts in the searched family. `:206-209`.
- wsk Fh (this persistent TMA+wgmma shape) at bs 8–64: no size ≥ 1% mean and median faster than the board. `7ad9029c`.
- NT64 at the scored 128/181/256 points: Fh wins. `7ad9029c`.
- KPS2 S8 instead of KPS4 S4. `:84`.
- Entropy-coding the 4-bit **codes** on these kernel boards: H = 4.000. `BACKLOG:57`.
- FP8 weight bank and any lossy prepare cache. Rules.
- Shipping **FA** (unfenced consumer WAR), even though its check printed 2.0025×. Contract break; FB/FC are the fenced text.
- Planning from the rental box's 4.40 TB/s. Judge flat reads of these experts are 3.5–3.7. `moe_feed:19-22`.
- I4 wave-quantization story (165 tasks). Source has ~660.
- bs256 "dequant-once at 2 CTA/SM" as specified in I1: the cold kernel is already compute-latency bound at 2.49 TB/s, and Fh beats that hybrid. `BACKLOG:48`.
- Staging x once at bs ≥ 128: x is 19.2% of weight L2 sectors. `BACKLOG:49`.
- Production-image NVFP4 kernel swap: no legal SM90 W4A16 drop-in. `BACKLOG:94`.

## REVISIT

Ranked. Expected gains are the source's numbers, not a new estimate.

1. **Submit r20_fc after the H200 soak.** Promising because three judge draws sit at 1.975–2.003× vs the 1.930 row (~+2.8%, above the 2% bar) and the paired H200 P1c cut is −6.4% at bs128 and −10.2/−10.9% at bs256 vs the r19 hybrid. Trigger: soak S prints `SOAK ALL OK` on `cand_r20_fc.py` (4,000 replays × 6 scored shapes, plus the flush pass). Cheapest next step: the command already in `NOTES.md:237-247`. Then Yannic. Do not submit FA.
2. **fsk (r21) only if the judge TMA probe beats ~3.6 TB/s on the touched experts.** The steady LDG feed is already 3.57. A contiguous 512 MB TMA did 4.38–4.41 on a judge node (`78ea6fad`), but that is not the expert pattern. Expected: the design's bs1–8 win is ramp/tail/combine; bs≥16 needs H1 (TMA ≥ 3.9 at bs16/32 vs Lc ≤ 3.7) and H4. Trigger: lab r21b returns. Cheapest measurement: that lab, hypotheses already written (`NOTES.md:28-40`). If H1 fails, stop the feed story and keep only bs1–8.
3. **zgc (r21k) grid-wide combine.** Combine spans on the r19 profile are 4.1 / 9.2 / 20.4 / 16.8 µs at bs1/8/16/32 and include PDL wait, so they are an upper bound (`DESIGN_r21k.md`). The old fuse lost because the last CTA serialized the work; zgc's last arriver only reduces 128–256 floats. Trigger: paired in-prepare ratio ≤ 0.97 on bs 1–64, K1 math unchanged. Cheapest measurement: the lab file already on disk (`cand_r21k_zgc_lab.py`), one check after the local gate is green. No judge id yet.
4. **Lossless E4M3 scale index (M10).** Scales are ~11% of the stream and measure 3.715 bits / 31 values. Claimed −2.8…−5.4% bytes, and the feed is the limiter at small bs. Trigger: both verifiers agree the LUT op cost is smaller than the byte cut, on held-out seeds. Cheapest measurement: finish the offline count, then one paired loads-only probe, not a new GEMM. `BACKLOG:55`.
5. **Nearby-only NT64 from ~bs300.** Fq won bs362 by −3.8% and won skew (150 µs vs Fh 200.7). It lost the scored 256 point. Trigger: a bs300 paired point shows ≥ 1% mean and median, and the scored shapes stay on Fh. One lab row. `:146-148`.
6. **Fence-half cost on the H200 (lab L).** Coop is settled at ≤ 0.2 µs (`940fe6ba`). The per-stage fence is still unsplit. Expected: small. Trigger: an H200 hour. File: rebuild `cand_r20fb_lab.py` from fc + `fbl_post.py`. `:70-74`.
7. **K2 on the wsk engine (stage 3), kept as its own column.** Design forecast ~2.29× if it lands; the 2.56 stack was arithmetic on dropped factors (`VERIFY_moe` I12, `BACKLOG:99`). Trigger: fc is the row and a K2-alone column beats Fh by the design's bar. Not before.
8. **mkw real-HW memcheck** at 256/512/1024. Correctness, not a score. Out of memory on the full prepare; needs a slim driver. `:87`.
9. **bf16 `y` ride-along (M6).** ~+0.3% claimed, unverified. Only as a column inside a check that is already running.

## Lessons / rules learned

- **K3 / K2 loads must stay below `griddepcontrol.wait` on sm_90.** ptxas will sink them. The failure mode is a prepare self-test miss and a silent Marlin fallback that scores ~1.00×, not a CUDA error. `:1388`, `:1568`.
- **`fence.proxy.async.shared::cta` before the empty arrive** when a generic LDS feeds an async-proxy bulk overwrite. SASS data dependence can hide the bug. Astra's earlier "CORRECT" on this obligation was withdrawn. `NOTES.md:635`. Dormant PT/BK branches too: every lane, not only lane 0 after an elided `__syncwarp`. `:102-104`.
- **Cooperative launch + prepare sweep.** A refused cooperative launch inside a capture invalidates the capture. Grid = SMs × occupancy is the documented limit, and fc still launches every dispatchable size eagerly before the bucket is enabled. `:105-111`, `:196-205`.
- **In-grid DFL polling hangs if the grid is not co-resident.** Seen locally in the serving probe. On the judge, cooperative or "do not use DF" . `NOTES.md:662`.
- **Soak inputs must stay alive.** The first fb soak reported 75% mismatches because graphs replayed freed storage. Fixed run was 0/2000. The H200 soak is still the submit gate; local sm_120 is not. `:190-195`.
- **Do not read a single geomean across nodes.** FA/FB/FC are one kernel at 2.0025 / 1.9775 / 1.9754. MoE threshold is 2% (3% tail). Printed CI ±1.5% is intra-run only. `NOISE_LEDGER:39`, `:24`.
- **Same-path shapes still move** because routing is re-drawn. Per-shape swings up to ~8% are in the ledger's prefill/MoE tail note. Prefer a paired lab. `NOISE_LEDGER:11`.
- **sm_120 cannot run a4 K1 at bs ≥ 35 or W128 at S=8.** Those paths are judge-only. A local ALL OK does not cover them. `:694-696`, `:1090`.
- **4.4 TB/s is the rental box, or a contiguous copy.** Touched-expert LDG on the judge is ~3.6. `moe_feed:19-22`.
- **Code-size spills are the usual "sync cost".** r16's DF release cost was LDL/STL in the HMMA loop. Bisect before blaming the fence. `:1115-1119`.
- **Prepare stays under 300 s, and a cold Marlin JIT is ~217 s.** r19's late board-build failure path is ~57+217 ≈ 274 s. Close. `:724-726`.
- **First-slot rule for duplicate experts** is part of correctness, not a speed hack. `:1528-1529`.
- **Judge nvcc is strict about the PTX proxy fence even when SASS looks ordered.** Contract fixes belong in the frozen file before submit. `:94-100`.

## Agent context

### Early fused engine (2026-10-23 → 10-24)

Several agents, folders `problems/moe_w4a16/` plus `r8/`–`r9judge/`. C1→F1→r8. Final state of that era: `cand_r8_f1cpa.py` at 1.635–1.642× after the K3 hoist fix. Open thread then was CPA depth, which later rounds took. Fuller context: `NOTES.md` from `:1414` downward and the Round 8 section `:1567`.

Resume: start from r8's lean table, not from r5/r6/r7 sources. Those still have the K3 bug (`:1388`).

### Round 9–11 fused table (r11 F3 → r14 FM → r15 F1)

Agent on 2026-10-24, folders `r10/`–`r15/`. End: `cand_r15_f1.py` check `6d87ac45` **1.746×**, RB2 at small bs. TMA weight rings were measured and refuted in that round (`:1380`). Handoff: `h200/notes/moe_w4a16_round6.md` (named from `:1380`).

Resume: RB2 stays. Do not put TMA rings back on the old register-ring K1. The next file that beat this was r17, not another tile tweak.

### r17 DFL (2026-10-25)

Folder `r17/`. `cand_r17_fe.py` md5 `a4dbc158`, check `0c5cbce7` **1.796×**. Opus pre-submit CLEAN (`PRESUBMIT_opus_r17fe.md`, cited `:1090`). Sanitizers clean; a4 at bs≥35 is judge-only.

Resume: DFL is the sync design. Do not put bar.sync or REL2 back into the HMMA loop. The 1 check kept for stage B became the r17f re-tune; later rounds superseded the table via L13.

### r18 L13 (2026-10-26)

Folder `r18/`. `cand_r18_fb.py` md5 `4b2445a9`, check `e5a844c5` **1.900×**. Scored `388ba81a` **1.912×**, then withdrawn when r18_fc scored `c03d2023` **1.898×** (`NOTES.md:549`). Opus pre-submit CLEAN (`:909`).

Resume: L13 is the dequant. The 9-op floor search (later, in r20) says do not hunt another layout in that family.

### r19 mkw — board row (2026-10-27, ~10:20–12:59 UTC)

Opus. Folder `r19/`. Handoff `:656-726`. File `cand_r19_fc.py`. Check `5b993804` 1.928×, scored `9578a411` **1.930×**, rank now 244. Reviews: Kimi + Grok CLEAN. Real-HW memcheck of the large buckets was still open (`:87`).

Resume: this is the row. Buckets 1–128 are the r18 path. Changes at bs≤64 belong in r21/r21k, not in another mkw threshold, unless a paired lab beats r19 on those sizes. mkw's second copy is ~0.9 GB and is legal here; serving cannot hold it (`NOTES.md:672`).

### r20 wsk (2026-10-27, ~12:23–20:30 UTC)

Opus, ended to save Claude usage. Folder `r20/`. Handoff is the top of `NOTES.md` (`:45-87`) plus DESIGN_r20.md. Submit candidate `cand_r20_fc.py`, check `8bac3aa1` **1.9754×**, double-clean, **soak not run**. Dead ends are the "do not retry" wsk bullets above.

Thread: [MoE warp-specialized wgmma kernel](t3-thread://v1/thread:provider:claudeAgent:native-thread:provider-thread%3Aprovider%3AclaudeAgent%3Anative-thread%3Apending%253Arun%253Athread%253Aacb87d51-f3e8-4f63-8392-01ca5884cb7e%253Aordinal%253A1%3Aafa3bf2f2743f2ab6) (idle at KB write; the handoff says the session ended).

Resume: do not retune NT or KPS. Either soak-and-submit fc, or work small batch in r21/r21k. Port into decode replaces mkw256; do not stack both modules (~44 s extra prepare on a 213.8 s decode prepare — that note lives in the decode file).

### r21 fsk and r21k zgc (in flight, not a final handoff)

See the in-flight table. Threads: [Opus: MoE small-batch redesign (bs 1–128)](t3-thread://v1/thread:delegated-task:command%3Amcp%3A9e2ab479-8caf-4e95-8734-2f9e7873c3ab%3Adelegate-task%3Aopus-moe-smallbatch-redesign-2026-10-27-r1) and [Kimi K3.1 Pro: MoE small-batch race vs Opus (r21k)](t3-thread://v1/thread:delegated-task:command%3Amcp%3A9e2ab479-8caf-4e95-8734-2f9e7873c3ab%3Adelegate-task%3Akimi-moe-smallbatch-race-2026-10-27-r1). Both were running at 20:07 UTC. r21k NOTES lags the tree.

Resume: read `DESIGN_r21.md` / `DESIGN_r21k.md` and the H1–H5 rule before adding a check. fsk continues only if H5 holds at bs1 or bs8 by ≥ 5%, or H1 and H4 both hold (`NOTES.md:37-40`).
