# moe_fused hard5: exact static uid → CTA → SM mapping, and unit-cost variance (bs16, bs32)

Written by Grok Bot on 2026-10-29 at about 04:55 CET, answering "Can you give me the exact static uid -> SM mapping and the unit-cost variance numbers before 10?"

**Subject:** `cand_vj_hard5.py`, md5 `b5569bc70a0da5ef1d3fef82457d7996`. `cand_const_phase.py` is the same file except for the module-name line. Every line number below refers to this file.

**Method:** I read the code and the existing result files only. No GPU run, no okc, no git. I re-implemented the range math in Python (`wgs.py`, `worked.py`, `mc.py`; box path /workspace/uidmap) and checked it against measured data.

**Tags:**
- **MEASURED**: read from a GPU job log or record file (job id given).
- **MODELED**: the kernel's own cost model (`OKC_WGSA/B` tables, or unit counts).
- **DERIVED**: my computation from code and/or measured data.
- **VERIFIED**: a DERIVED quantity that matches a MEASURED quantity exactly.

## 0. Short answer

1. **The mapping is fully static and closed-form, but only from uid to CTA (blockIdx.x).** Given the routing, every uid's CTA, its execution order, and, for split units, which CTA finishes it, are fixed (§1, §2). **The CTA→SM step is not static.** The hardware block scheduler picks the SM. The kernel never reads `%smid`; in the whole file, `%globaltimer` appears only in `gtimer` (l.703).
   - The launch is cooperative with grid = SM count = 132, and `__launch_bounds__(NTL,1)` holds it to 1 CTA per SM. So the CTA→SM map is a **bijection**, but an unknown one, and it may differ from launch to launch (§3).
2. **bs16 → MID build (skinny/split).**
   - uid = 16-row block `rb` of job `j`. Phase A has 512 uids per job (8 intermediate columns each); phase B has 256 (16 output columns each).
   - CTA c gets the contiguous uid range `[⌊nS·c/132⌋, ⌊nS·(c+1)/132⌋)`. Every unit has the same modeled cost, so this is 50–51 units per CTA (A) and 25–26 (B) for a typical 12–13-job draw.
   - No K split and no finisher. An expert with more than 8 tokens becomes extra jobs (it re-streams its weights).
3. **bs32 → WGS build (stream-K).**
   - The atom is a stage: a 256-row unit × a 256-wide K slice. One unit is 16 stages; there are 512 stages per job in A and 256 in B.
   - CTA c gets a **cost-weighted** contiguous stage range. With bs32 lab routing (14 jobs, all nt = 1) that is 54–55 stages (A) and 27–28 (B).
   - **120 of 448 A units and 120 of 224 B units are split across 2 CTAs.** A: the last arriver finishes. B: the CTA holding stage 0 finishes.
   - **VERIFIED:** my re-implementation reproduces the measured per-CTA stage counts of all 132 CTAs × 9 datasets exactly.
4. **Variance, MODELED.**
   - bs16: every unit has the same cost, so unit-cost CV = 0 and per-CTA load max/mean = 1.011.
   - bs32: stage cost CV is 6.1% (A) and 2.9% (B) over random routings, but per-CTA modeled load max/mean is only 1.011 (A) and 1.022 (B).
5. **Variance, MEASURED.** Per-CTA phase time, medians over 5 reps:
   - bs16 (job 0285): A_done spread 3.3 µs (CV ≈ 1.5%); B_done spread 3.8 µs.
   - bs32 (job 0353): phase-A CV 4.6%, spread 16.5 µs; phase-B CV 8.6%, spread 13.2 µs.
   - **The bs32 phase-A spread is almost all split geometry, not unit cost** (DERIVED from MEASURED). The 52 CTAs with a 7–13-stage leading partial and a ≥9-stage trailing partial average 90.4 µs. The other 80 average 83.3 µs, a +7.2 µs gap. Inside each class the sd is only 1.1–1.2 µs, below the 1.6 µs rep-to-rep noise of a single CTA.
6. **No measured per-unit or per-stage cost exists anywhere in the results.** The finest measurement is per-CTA per phase. §6 specifies the instrumentation that would get per-unit costs; it was not run.

## 1. Build selection and launch (both batch sizes)

| item | value | cite |
|---|---|---|
| defines per build | MAIN = NW16, FAST1=0, EPI4=0, WGS=1; TINY (≤4); TINY2 (≤8); MID (≤16) = TINY + SPLIT=1, WS=1; `MID_MAX_M=16` | l.4229–4238 |
| build chosen by bs | bs ≤ 16 → MID (bs16 = MID); otherwise MAIN/WGS (bs32 = WGS) | l.4493–4502 |
| grid | `multi_processor_count` = **132** on H200 | l.4445 |
| launch | cooperative (`g_okc_coop=1`), cooperative attribute set | l.3748, l.3811–3833 |
| occupancy | `__launch_bounds__(NTL,1)`: 1 CTA per SM | l.3314 |
| timers | `gtimer` = `%globaltimer` (l.703); `DBG(k)` writes `p.dbg[blockIdx.x*8+k]` (l.706); no `%smid` anywhere | l.703–706 |

## 2a. bs16 (MID build): uid → CTA

**Jobs** (l.800–842, SPLIT=1, `SK_T=OKC_SKT=8` at l.565/570). Each touched local expert e (ascending) with m_e tokens becomes `nsj = ceil(m_e/8)` jobs. Job q of expert e covers token slots `[8q, 8q + min(8, m_e − 8q))` of e's list. "A split expert re-streams its weights" (l.815). No fat jobs (`nF = 0`). Jobs are numbered j = 0…njS−1 in that order.

**uid** (unit id), per phase:
- Phase A: `v = j·RB_A + rb`, with RB_A = 512 (l.574) and rb ∈ [0,512). It computes intermediate columns `[8rb, 8rb+8)` of job j: gate and up interleaved, 16 W13 rows (l.1326 and siblings write `inter[... ID + rb*8 + gg]`).
- Phase B: `v = j·RB_B + rb`, with RB_B = 256 and rb ∈ [0,256). It computes output columns `[16rb, 16rb+16)`.
- Decode: `j = njF + v / rbs`, `rb = v mod rbs` (l.1029, l.1178).

**uid → CTA** (`run_phase` l.3256–3290 with FATSTATIC=1 (l.423); `skinny_split` l.2552–2580 with nF = 0; `muldiv_g` l.658–664 = exact ⌊a·c/G⌋):

```
nS   = njS · rbs                      (rbs = 512 for A, 256 for B)
v0(c) = ⌊nS · c / 132⌋,  v1(c) = ⌊nS · (c+1) / 132⌋        CTA c runs uids [v0, v1) in ascending order
CTA of uid v = largest c with ⌊nS·c/132⌋ ≤ v
```

- Dynamic pool: off (`dyn_pool = 0`). SKDYN needs `!OKC_TINY || OKC_TDYN`, and `OKC_TDYN = 0` (l.388–394, l.580). TINY with nF > 0 traps.
- The WS-helper ranges use the same formula (l.3489–3496). The cross-phase prefill uses the phase-B split (l.3270–3279).
- **No K split, so no finisher and no fixup:** each uid is computed whole by one CTA.
- Cross-CTA dependency: a phase-B unit of job j waits for `ld_acquire(doneA + j) ≥ RB_A`, i.e. all 512 A units of job j (l.1205, l.1507, l.2335).

### 2a-worked. bs16 example

**Routing used (DERIVED):** CPU `torch.Generator` draw of `reference.generate_input(16, 'ep8', seed=4259, dist='normal')`. I picked it as the first seed ≥ 4258 with a split expert. The judge and job 0285 draw on CUDA, so this is a draw from the same distribution, not their exact routing. Local counts m_e: e1=1, e5=1, e6=1, e7=1, e9=1, e13=10, e24=16, e25=1, e26=1, e28=6, e30=1. That gives pairs = 40, touched = 11, jobs njS = 13.

| job j | expert e | chunk q | tokens (slots in e's list) | phase-A uids | phase-B uids |
|---:|---:|---:|---|---|---|
| 0 | 1 | 0 | [0,1) n=1 | [0,512) | [0,256) |
| 1 | 5 | 0 | [0,1) n=1 | [512,1024) | [256,512) |
| 2 | 6 | 0 | [0,1) n=1 | [1024,1536) | [512,768) |
| 3 | 7 | 0 | [0,1) n=1 | [1536,2048) | [768,1024) |
| 4 | 9 | 0 | [0,1) n=1 | [2048,2560) | [1024,1280) |
| 5 | 13 | 0 | [0,8) n=8 **split expert** | [2560,3072) | [1280,1536) |
| 6 | 13 | 1 | [8,10) n=2 **split expert** | [3072,3584) | [1536,1792) |
| 7 | 24 | 0 | [0,8) n=8 **split expert** | [3584,4096) | [1792,2048) |
| 8 | 24 | 1 | [8,16) n=8 **split expert** | [4096,4608) | [2048,2304) |
| 9 | 25 | 0 | [0,1) n=1 | [4608,5120) | [2304,2560) |
| 10 | 26 | 0 | [0,1) n=1 | [5120,5632) | [2560,2816) |
| 11 | 28 | 0 | [0,6) n=6 | [5632,6144) | [2816,3072) |
| 12 | 30 | 0 | [0,1) n=1 | [6144,6656) | [3072,3328) |

nS_A = 512·13 = 6656, so 50.424 uids per CTA (50 or 51). nS_B = 256·13 = 3328, so 25.212 (25 or 26).

| CTA | A uids [v0,v1) | n | A content | B uids [v0,v1) | n | B content |
|---:|---|---:|---|---|---:|---|
| 0 | [0,50) | 50 | j0(e1,q0) rb 0-49 = inter cols 0-399 | [0,25) | 25 | j0(e1,q0) rb 0-24 = out cols 0-399 |
| 1 | [50,100) | 50 | j0(e1,q0) rb 50-99 = inter cols 400-799 | [25,50) | 25 | j0(e1,q0) rb 25-49 = out cols 400-799 |
| 2 | [100,151) | 51 | j0(e1,q0) rb 100-150 = inter cols 800-1207 | [50,75) | 25 | j0(e1,q0) rb 50-74 = out cols 800-1199 |
| 3 | [151,201) | 50 | j0(e1,q0) rb 151-200 = inter cols 1208-1607 | [75,100) | 25 | j0(e1,q0) rb 75-99 = out cols 1200-1599 |
| 50 | [2521,2571) | 50 | j4(e9,q0) rb 473-511 = inter cols 3784-4095; j5(e13,q0) rb 0-10 = inter cols 0-87 | [1260,1285) | 25 | j4(e9,q0) rb 236-255 = out cols 3776-4095; j5(e13,q0) rb 0-4 = out cols 0-79 |
| 91 | [4588,4639) | 51 | j8(e24,q1) rb 492-511 = inter cols 3936-4095; j9(e25,q0) rb 0-30 = inter cols 0-247 | [2294,2319) | 25 | j8(e24,q1) rb 246-255 = out cols 3936-4095; j9(e25,q0) rb 0-14 = out cols 0-239 |
| 128 | [6454,6504) | 50 | j12(e30,q0) rb 310-359 = inter cols 2480-2879 | [3227,3252) | 25 | j12(e30,q0) rb 155-179 = out cols 2480-2879 |
| 129 | [6504,6555) | 51 | j12(e30,q0) rb 360-410 = inter cols 2880-3287 | [3252,3277) | 25 | j12(e30,q0) rb 180-204 = out cols 2880-3279 |
| 130 | [6555,6605) | 50 | j12(e30,q0) rb 411-460 = inter cols 3288-3687 | [3277,3302) | 25 | j12(e30,q0) rb 205-229 = out cols 3280-3679 |
| 131 | [6605,6656) | 51 | j12(e30,q0) rb 461-511 = inter cols 3688-4095 | [3302,3328) | 26 | j12(e30,q0) rb 230-255 = out cols 3680-4095 |

CTAs touching the split experts' jobs (e13 → j5,j6; e24 → j7,j8): 50–91 (42 CTAs). Each chunk is its own job, so e24's whole W13 (8192 rows) is streamed twice, once per 8-token chunk.
For comparison, CPU seed 4258 (no split expert) gives 21 pairs and 11 jobs: nS_A = 5632 (42–43 per CTA), nS_B = 2816 (21–22). The full 132-row table for seed 4259 is in Appendix A.

**Distribution over routings** (DERIVED, CPU-generator Monte Carlo, N = 5000 seeds, `generate_input(16)`):

| | value |
|---|---|
| touched experts | mean 11.93, sd 2.44 (min 2, max 21) |
| pairs | 25.8 ± 4.3 |
| jobs njS | 12.26 ± 2.26 (min 4, max 21) |
| uids per CTA, A | 512·njS/132 ≈ 47.6 mean |
| experts split (m_e > 8) | 0.33 per draw (0–3) |
| CTAs whose A range spans 2 jobs | 7.0 ± 5.5 (0–18) |

## 2b. bs32 (WGS build): uid → CTA, split units, finisher

**Jobs:** one per touched local expert, in ascending order. `jC[j] = m_e` (at bs32 m_e ≤ 32 < FT_T = 64, l.573). n-tiles `nt = (m_e+7)>>3`.

**uid**, per phase:
- Global stage index `gs` (A: `[0, 512·nJ)`, B: `[0, 256·nJ)`). Unit `u = gs>>4`, K-stage `s = gs&15`, covering K columns `[256s, 256s+256)`.
- Job `j = u>>5` (A) or `u>>4` (B). Unit in job `ub = u&31` (A: W13 256 rows = intermediate columns `[128ub, 128ub+128)`) or `u&15` (B: output columns `[256ub, 256ub+256)`). See l.3162–3194 (`UBL = PB ? 4 : 5`).

**Cost model and ranges** (MODELED, l.2612–2630, l.3197–3220):

```
cost_A(nt) = OKC_WGSA[nt-1] = 112,135,140,158,173,185,200,207      (per stage)
cost_B(nt) = OKC_WGSB[nt-1] = 100,104,115,123,132,144,156,174
prefix_A[j] = Σ_{i<j} 512·cost_A(nt_i),  prefix_B[j] = Σ_{i<j} 256·cost_B(nt_i),  tot = prefix[nJ]
stage_at(x) = (j << (9-pb)) + ⌊(x − prefix[j]) / cost(nt_j)⌋   with j = last job, prefix[j] ≤ x
g0(c) = stage_at(⌊tot·c/132⌋)  ;  g1(c) = stage_at(⌊tot·(c+1)/132⌋), except g1(131) = nJ·512 (A) / nJ·256 (B)
```

- 32-bit arithmetic, with no overflow up to bs256.
- `wgs_ranges` is called by the x producer (WGSPR = 1, l.2641).
- **Inverse (CTA holding stage s), `wgs_cta_of` l.3241–3250:** the largest c with ⌊tot·c/132⌋ < prefix[j] + (s_in_job+1)·cost.

**Execution order inside a CTA** (`wgs_split` l.2793–2796, WGSREORD = 1 at l.2635; loop l.3162–3194):
- Phase A first runs the trailing partial unit `[ue, g1)` (ue = first stage of the unit holding g1−1), then `[g0, ue)` in order.
- Phase B runs `[g0, g1)` in order.

**Split units and finisher** (l.3170, `wgs_flush` l.2976–3040, `OKC_WGSDFIN = 2` at l.2644):
- A segment covering fewer than 16 stages of a unit is a partial. Its fixup `slot` is the CTA holding the unit's stage 0: `slot = blockIdx` if s0 == 0, else `wgs_cta_of(u<<4)`.
- Each partial does `red.global.add` into the fixup buffer.
- **Phase A:** no designated finisher. Each share adds and then bumps a counter with `atom.acq_rel`. The share whose add brings the count to 16 stages (the **last arriver**) reads back and runs the epilogue (SiLU·up → bf16 inter). It then releases `doneAs[j*16 + (ub>>1)]`.
- **Phase B:** the **designated finisher is the share with s0 == 0** (the lower CTA). It waits until the fixup count reaches 16 − its own stages; the other share does `red.release`.
- Phase-B producers wait for `doneAs[j*16+st] ≥ 8` (l.2859): 2 A units × 4 warpgroups.
- At bs32, each CTA has ≥ 27 stages per phase (more than 16), so a unit is shared by at most 2 CTAs.

### 2b-worked. bs32 example (lab routing of job 0353, VERIFIED against MEASURED per-CTA stage counts)

**Routing used:** the routing of WGSFIT job 0353 (hard5, `generate_input(32, seed=4274)`, CUDA). Its exact job list can be rebuilt from the MEASURED per-CTA stage counts (`packA`/`packB`): 14 jobs, all nt = 1, i.e. m_e ≤ 8 for every touched expert. Expert ids are not recorded; job j is the j-th touched local expert in ascending order. The re-implemented range math (below) reproduces the measured packA and packB of all 132 CTAs exactly, for all 5 reps (VERIFIED).

tot_A = 14·512·112 = 802816; tot_B = 14·256·100 = 358400. Stages: A = 7168 (= 448 units × 16), B = 3584 (= 224 units × 16).

| CTA | A [g0,g1) | #st | A execution order (u = 256-row unit, s = 256-wide K stage) | B [g0,g1) | #st | B execution order |
|---:|---|---:|---|---|---:|---|
| 0 | [0,54) | 54 | u3(j0.U3, inter 384-511) s0-5 SPLIT slot=0 finisher=last arriver → u0(j0.U0, inter 0-127) s0-15 → u1(j0.U1, inter 128-255) s0-15 → u2(j0.U2, inter 256-383) s0-15 | [0,27) | 27 | u0(j0.U0, out 0-255) s0-15 → u1(j0.U1, out 256-511) s0-10 SPLIT slot=0 FINISHER |
| 1 | [54,108) | 54 | u6(j0.U6, inter 768-895) s0-11 SPLIT slot=1 finisher=last arriver → u3(j0.U3, inter 384-511) s6-15 SPLIT slot=0 finisher=last arriver → u4(j0.U4, inter 512-639) s0-15 → u5(j0.U5, inter 640-767) s0-15 | [27,54) | 27 | u1(j0.U1, out 256-511) s11-15 SPLIT slot=0 adds, no finish → u2(j0.U2, out 512-767) s0-15 → u3(j0.U3, out 768-1023) s0-5 SPLIT slot=1 FINISHER |
| 2 | [108,162) | 54 | u10(j0.U10, inter 1280-1407) s0-1 SPLIT slot=2 finisher=last arriver → u6(j0.U6, inter 768-895) s12-15 SPLIT slot=1 finisher=last arriver → u7(j0.U7, inter 896-1023) s0-15 → u8(j0.U8, inter 1024-1151) s0-15 → u9(j0.U9, inter 1152-1279) s0-15 | [54,81) | 27 | u3(j0.U3, out 768-1023) s6-15 SPLIT slot=1 adds, no finish → u4(j0.U4, out 1024-1279) s0-15 → u5(j0.U5, out 1280-1535) s0-0 SPLIT slot=2 FINISHER |
| 3 | [162,217) | 55 | u13(j0.U13, inter 1664-1791) s0-8 SPLIT slot=3 finisher=last arriver → u10(j0.U10, inter 1280-1407) s2-15 SPLIT slot=2 finisher=last arriver → u11(j0.U11, inter 1408-1535) s0-15 → u12(j0.U12, inter 1536-1663) s0-15 | [81,108) | 27 | u5(j0.U5, out 1280-1535) s1-15 SPLIT slot=2 adds, no finish → u6(j0.U6, out 1536-1791) s0-11 SPLIT slot=3 FINISHER |
| 128 | [6950,7005) | 55 | u437(j13.U21, inter 2688-2815) s0-12 SPLIT slot=128 finisher=last arriver → u434(j13.U18, inter 2304-2431) s6-15 SPLIT slot=127 finisher=last arriver → u435(j13.U19, inter 2432-2559) s0-15 → u436(j13.U20, inter 2560-2687) s0-15 | [3475,3502) | 27 | u217(j13.U9, out 2304-2559) s3-15 SPLIT slot=127 adds, no finish → u218(j13.U10, out 2560-2815) s0-13 SPLIT slot=128 FINISHER |
| 129 | [7005,7059) | 54 | u441(j13.U25, inter 3200-3327) s0-2 SPLIT slot=129 finisher=last arriver → u437(j13.U21, inter 2688-2815) s13-15 SPLIT slot=128 finisher=last arriver → u438(j13.U22, inter 2816-2943) s0-15 → u439(j13.U23, inter 2944-3071) s0-15 → u440(j13.U24, inter 3072-3199) s0-15 | [3502,3529) | 27 | u218(j13.U10, out 2560-2815) s14-15 SPLIT slot=128 adds, no finish → u219(j13.U11, out 2816-3071) s0-15 → u220(j13.U12, out 3072-3327) s0-8 SPLIT slot=129 FINISHER |
| 130 | [7059,7113) | 54 | u444(j13.U28, inter 3584-3711) s0-8 SPLIT slot=130 finisher=last arriver → u441(j13.U25, inter 3200-3327) s3-15 SPLIT slot=129 finisher=last arriver → u442(j13.U26, inter 3328-3455) s0-15 → u443(j13.U27, inter 3456-3583) s0-15 | [3529,3556) | 27 | u220(j13.U12, out 3072-3327) s9-15 SPLIT slot=129 adds, no finish → u221(j13.U13, out 3328-3583) s0-15 → u222(j13.U14, out 3584-3839) s0-3 SPLIT slot=130 FINISHER |
| 131 | [7113,7168) | 55 | u444(j13.U28, inter 3584-3711) s9-15 SPLIT slot=130 finisher=last arriver → u445(j13.U29, inter 3712-3839) s0-15 → u446(j13.U30, inter 3840-3967) s0-15 → u447(j13.U31, inter 3968-4095) s0-15 | [3556,3584) | 28 | u222(j13.U14, out 3584-3839) s4-15 SPLIT slot=130 adds, no finish → u223(j13.U15, out 3840-4095) s0-15 |

Split units, phase A: **120** of 448 units. Each is shared by exactly 2 CTAs (stages per CTA ≥ 16 here). Format: u(first-share CTA → second-share CTA @ cut stage). First five: u3(CTA0→CTA1 @s6), u6(CTA1→CTA2 @s12), u10(CTA2→CTA3 @s2), u13(CTA3→CTA4 @s9), u16(CTA4→CTA5 @s15); last three: u437(CTA128→CTA129 @s13), u441(CTA129→CTA130 @s3), u444(CTA130→CTA131 @s9).
Split units, phase B: **120** of 224 units. Each is shared by exactly 2 CTAs (stages per CTA ≥ 16 here). Format: u(first-share CTA → second-share CTA @ cut stage). First five: u1(CTA0→CTA1 @s11), u3(CTA1→CTA2 @s6), u5(CTA2→CTA3 @s1), u6(CTA3→CTA4 @s12), u8(CTA4→CTA5 @s7); last three: u218(CTA128→CTA129 @s14), u220(CTA129→CTA130 @s9), u222(CTA130→CTA131 @s4).
The full 132-row table is in Appendix B.

**Distribution over routings** (DERIVED, MC N = 5000, `generate_input(32)`):

| | value |
|---|---|
| touched = jobs | 15.88 ± 2.84 (6–26) |
| pairs | 49.8 ± 8.3 |
| m_e | mean 3.13, sd 4.13, CV 1.32, max 32 |
| job n-tile mix | nt1 94.2%, nt2 3.7%, nt3 1.1%, nt4 1.1% |
| split units A | 121.4 ± 5.4 (16–131) |
| split units B | 121.6 ± 4.3 (88–131) |

At bs32, nearly every CTA boundary cuts a unit (131 boundaries, up to 131 split units).

**Other measured layouts** (VERIFIED, same code path), as reconstructed n-tile sequences:
- bs128 (0353): 23 jobs, [2, 7, 1×21].
- bs256 (0353): 28 jobs, [5,2,3,2,2,3,2,2,2,2,3,2,4,2,3, 1×13].
- Decode-harness sets in 0415 (T32/T128/T256): their job order is interleaved by expert, so they are not hard5 layouts; I used them only as context.

## 3. CTA → SM

**This step cannot be given exactly.** No file records it, and the code does not fix it.

What the code does guarantee:
- 132 CTAs, cooperative launch, 1 CTA per SM. All CTAs are co-resident, each on a different SM; every SM gets exactly one CTA.
- The block-index → SM-id assignment is done by the hardware/driver scheduler. It is commonly, but not guaranteed, a round-robin over GPCs/TPCs, so blockIdx c and c+1 usually land in different GPCs. The kernel does not depend on it. It is not recorded (no `%smid` read, l.703 is the only special-register timer), and it can change between launches.

**What the data says about SM effects** (DERIVED from MEASURED 0353 bs32):
- After removing the split-geometry effect (§5.2), the CTA-to-CTA sd is 1.1–1.2 µs (A).
- The rep-to-rep sd of one CTA is 1.6 µs. Rep-to-rep correlation of per-CTA time is 0.85 (A) and 0.69 (B), but that is almost all explained by geometry, which is identical across reps.
- So there is **no detectable persistent per-SM (or per-blockIdx) speed effect** beyond about 1 µs.

To get an exact map for a given run, add `asm("mov.u32 %0, %%smid;")` into `p.dbg[blockIdx.x*8+0]` (§6).

## 4. Unit-cost variance, MODELED

| | bs16 (MID) | bs32 (WGS) |
|---|---|---|
| per-unit modeled cost | constant; every uid = 16 rows × full K, so **CV = 0 by construction** | per stage: A = cost_A(nt) ∈ {112,135,140,158,…}, B = cost_B(nt) ∈ {100,104,115,123,…} |
| unit cost over routings (stage-weighted, MC N = 5000) | n/a (CV 0) | A: mean 113.63, sd 6.92, **CV 6.09%**, min 112, max 158. B: mean 100.55, sd 2.90, **CV 2.88%**, min 100, max 123 |
| tokens per job (a work proxy the model ignores) | mean 2.10, sd 1.75, **CV 0.83**, 1–8 | m_e CV 1.32 (cost only sees nt) |
| per-CTA modeled load, max/mean | **1.0106** ± 0.0058 (max 1.031), integer rounding of 47–51 units | A **1.0113** ± 0.0066 (max 1.038); B **1.0215** ± 0.012 (max 1.076) |
| lab routing, per-CTA stages | n/a | A 54/55 (max/mean 1.0128); B 27/28 |
| modeled per-CTA cost CV (MEASURED sets 0353/0415) | n/a | 0.3–2.5% |

**How the tables compare with fitted µs per stage** (MEASURED fit, 0353 log `WGSFIT_FIT bs256`, intercept 63.8 µs A / 39.6 µs B):
- A: nt1 0.748, nt2 0.805, nt3 0.844, nt4 0.933, nt5 0.999 µs/stage. Ratio to nt1: 1 : 1.08 : 1.13 : 1.25 : 1.34.
- The table's ratios are 1 : 1.21 : 1.25 : 1.41 : 1.54. The table is steeper than the bs256 fit, but it is tuned for end-to-end time, not for the fit.
- B (bs256): 0.496, 0.590, 0.616, 0.678, 0.717.
- bs32 alone cannot be fitted per nt (all nt1): A 2.55 µs/stage with intercept −52 (degenerate, because the stage count only varies 54–55), rmse 3.91. B rmse 3.40.

## 5. Variance, MEASURED (per CTA, per phase; no per-unit data exists)

### 5.1 bs16 MID: job 0285

hard5 + DEBUG phase stamps; H200, host computeinstance-e00vwce8ptjwj23dad; 2026-10-28 08:51 CET; seed 4242+bs, 5 cold-L2 graph replays. Per-CTA min / median / max in µs from launch, median over reps.

| bs | A_done | B_done | phase A (after route) | phase B | event time (debug build) |
|---|---|---|---|---|---|
| 1 | 19.2 / 21.9 / 24.6 | 32.3 / 34.3 / 34.8 | 16.6–22.0 | 9.7–14.3 | 39.8 |
| 8 | 48.4 / 50.9 / 54.0 | 76.3 / 78.1 / 79.6 | 45.6–51.5 | 23.8–28.7 | 85.2 |
| **16** | **52.48 / 54.27 / 55.81** (spread 3.3, max−med 1.5) | **80.38 / 81.92 / 84.22** (spread 3.8) | 49.4–52.5 (med 51.2) | 26.1–28.9 (med 27.6) | 90.0 (final stamp 85.5–86.8) |
| 32 | 75.5 / 79.4 / 84.2 | 107.0 / 112.4 / 117.2 | 73.2–81.7 | 30.5–38.1 | 125.0 |
| 128 | 111.6 / 121.9 / 127.5 | 169.0 / 175.6 / 180.7 | 108.5–124.4 | 49.9–62.2 | 189.4 |
| 256 | 138.5 / 146.3 / 158.2 | 206.8 / 215.4 / 223.0 | 134.7–154.4 | 62.2–76.0 | 234.0 |

**DERIVED:**
- bs16 phase A takes ~51 µs for ~48 uids per CTA, about **1.07 µs per uid** (CTA-level average, includes gather and ring fill).
- The 3.1 µs phase-A spread is ~6% of the phase. Of that, ±1 uid of rounding accounts for ~1.1 µs (MODELED max/mean 1.011 × 51 µs ≈ 0.55 µs above the mean).
- The rest, about 2 µs, is unexplained by the model and has no per-unit data. Candidates are CTAs straddling 2 jobs (2 x-gathers) and placement, but these are hypotheses.

### 5.2 bs32 WGS: job 0353

hard5 + DEBUG + WGSFIT; H200, same host; 2026-10-28 11:21–11:22 CET; seed 4274 (4242+32), 5 reps. Per-CTA phase times; statistics are medians over reps.

| set | mean µs | sd | CV | min / med / max | spread (rep range) | max−med | µs/stage (CV) | rep-rep corr |
|---|---|---|---|---|---|---|---|---|
| bs32 A | 85.68 | 3.96 | 4.62% | 79.49 / 84.10 / 97.28 | 16.54 (14.0–18.5) | 12.64 | 1.578 (4.42%) | 0.85 |
| bs32 B | 38.79 | 3.28 | 8.55% | 33.57 / 38.14 / 46.75 | 13.22 | 9.06 | 1.429 (8.7%) | 0.69 |
| bs128 A | 123.40 | 3.32 | 2.69% | | 21.41 | 8.37 | | |
| bs128 B | 56.42 | | 4.06% | | 13.89 | 9.07 | | |
| bs256 A | 150.38 | 5.85 | 3.89% | | 24.29 | 11.79 | | |
| bs256 B | 69.91 | | 4.73% | | 15.49 | 10.22 | | |

Notes on the measurements:
- Phase A = DBG slot 2 − slot 1, so it includes gather, ranges and phase A.
- Phase B = slot 3 − slot 2, so it **includes the doneA waits**.
- Residual sd after the per-nt cost fit (DERIVED): bs32 A 3.49, bs128 A 3.08, bs256 A 5.51 µs. The cost model explains little of the per-CTA spread.

**Split-geometry decomposition, bs32** (DERIVED from MEASURED 0353 + VERIFIED ranges). Definitions: lead = number of stages in the CTA's leading partial (the second share of a split unit, run last in A); trail = stages of its trailing partial (first share, run first).

| class | rule | CTAs | A mean | sd of CTA means | min–max | B mean | B sd |
|---|---|---|---|---|---|---|---|
| slow-A | 7 ≤ lead ≤ 13 and trail ≥ 9 | 52 | **90.43** | 1.23 | 87.82–93.29 | 36.19 | 0.94 |
| fast-A | all others | 80 | **83.26** | 1.09 | 80.74–86.40 | 40.82 | 2.22 |
| noise | median within-CTA rep-to-rep sd | | 1.63 (A) | | | 1.45 (B) | |

- So **~7.2 µs of the 16.5 µs phase-A spread is geometry.** The class rule explains 1 − (1.15/3.96)² ≈ 90% of the per-CTA A variance.
- The modeled cost differs by at most 1 stage (1.3%) between CTAs.
- B mirrors A: CTAs that finished A late spend less time in B, because B ends roughly together and B_us absorbs A's skew.
- Mechanism (hypothesis, not measured): the last-arriver A finisher. A CTA whose second share of a unit is mid-sized lands its add near the time the other share's CTA finishes. It therefore often becomes the last arriver and pays the readback + epilogue (128 inter columns × 8 tokens) **at its phase end**, exposed.
- Elsewhere (bs128/256, 0415 sets) the effect is weaker: lead = 0 CTAs (no partial to finish) are 1.5–4 µs faster.

### 5.3 Context sets (MEASURED, not hard5 layouts)

- 0415 decode-harness WGS, exact routing. A spread / B spread in µs:
  - T32: 3.20 / 5.70 and 6.18 / 7.74
  - T128: 9.18 / 11.39 and 12.70 / 10.30
  - T256: 16.16 / 12.61 and 14.34 / 12.58
- Residual sd after cost fit, A: T32 0.34–0.86, T128 2.2–2.4, T256 3.3–4.0.
- Skinny-tail numbers from hard3 0443 and the Kimi 0415 table are as reported in 29b.

## 6. Per-unit costs: not measured. Instrumentation to get them

No log or record file has per-uid, per-stage or per-segment timing. `OKC_WGSPROF` (l.2632) has per-warpgroup cycle counters (drain, fixup, epilogue) per CTA, but no result file contains a WGSPROF run.

Proposed instrumentation (not run; it needs a debug GPU job):

1. **SM id:** in the route prologue, `mov.u32 %smid` and `%nsmid` into `p.dbg[c*8+0]` (DEBUG only). This gives the per-launch CTA→SM map.
2. **WGS (bs32), per segment:** in `wgs_phase` (l.3162–3194), have the consumer warpgroup's thread 0 record `{u, s0, s1, t_start = gtimer()}` before `wgs_seg` and `t_end` after it. For split segments, also record `t_flush_start/t_flush_end` around the fixup add, wait and readback in `wgs_flush`, plus a 1-bit "I was the finisher".
   - Buffer: `p.dbg2[c][phase][≤8 segments][4 × u64]` (≤ 8 KB per CTA). At most 6 segments per CTA per phase at bs32.
3. **MID (bs16), per uid:** stamp when the consumer finishes each uid (after its mbarrier) into `p.dbg2[c][phase][≤64]`, about 51+26 stamps per CTA. Also stamp the doneA spin entry and exit (l.1205/1507/2335), to separate wait time from compute.
4. **Analysis:** per-uid cost = t_end − t_start. Regress on (nt, tokens, job-boundary flag, split/finisher flag, smid), and report CV and quantiles of unit cost. The globaltimer resolution is about 32 ns on Hopper, enough for 16-stage units (~1.5 µs × 16).
5. **Cost:** DEBUG build only; about 2 global stores per segment. Run it on the H200 with the same seeds 4242+bs (bs16 and bs32), 5 reps, so results line up with 0285/0353.

## 7. Files used

- PC repo `problems/moe_w4a16/constant/results/`:
  - `0353-wgsfit.log` and `wgs_fit_records.json` (job 0353);
  - `0285-phase.log` (job 0285);
  - `phase_exact.json` (0415 decode, context only).
- Box: /workspace/uidmap/{wgs.py, recon.py, mc.py, worked.py, gen.py, mc_5000 output}.

## Appendix A: bs16 MID, CPU seed 4259, all 132 CTAs (DERIVED)

| CTA | A uids | A content | B uids | B content |
|---:|---|---|---|---|
| 0 | [0,50) | j0(e1,q0) rb 0-49 = inter cols 0-399 | [0,25) | j0(e1,q0) rb 0-24 = out cols 0-399 |
| 1 | [50,100) | j0(e1,q0) rb 50-99 = inter cols 400-799 | [25,50) | j0(e1,q0) rb 25-49 = out cols 400-799 |
| 2 | [100,151) | j0(e1,q0) rb 100-150 = inter cols 800-1207 | [50,75) | j0(e1,q0) rb 50-74 = out cols 800-1199 |
| 3 | [151,201) | j0(e1,q0) rb 151-200 = inter cols 1208-1607 | [75,100) | j0(e1,q0) rb 75-99 = out cols 1200-1599 |
| 4 | [201,252) | j0(e1,q0) rb 201-251 = inter cols 1608-2015 | [100,126) | j0(e1,q0) rb 100-125 = out cols 1600-2015 |
| 5 | [252,302) | j0(e1,q0) rb 252-301 = inter cols 2016-2415 | [126,151) | j0(e1,q0) rb 126-150 = out cols 2016-2415 |
| 6 | [302,352) | j0(e1,q0) rb 302-351 = inter cols 2416-2815 | [151,176) | j0(e1,q0) rb 151-175 = out cols 2416-2815 |
| 7 | [352,403) | j0(e1,q0) rb 352-402 = inter cols 2816-3223 | [176,201) | j0(e1,q0) rb 176-200 = out cols 2816-3215 |
| 8 | [403,453) | j0(e1,q0) rb 403-452 = inter cols 3224-3623 | [201,226) | j0(e1,q0) rb 201-225 = out cols 3216-3615 |
| 9 | [453,504) | j0(e1,q0) rb 453-503 = inter cols 3624-4031 | [226,252) | j0(e1,q0) rb 226-251 = out cols 3616-4031 |
| 10 | [504,554) | j0(e1,q0) rb 504-511 = inter cols 4032-4095; j1(e5,q0) rb 0-41 = inter cols 0-335 | [252,277) | j0(e1,q0) rb 252-255 = out cols 4032-4095; j1(e5,q0) rb 0-20 = out cols 0-335 |
| 11 | [554,605) | j1(e5,q0) rb 42-92 = inter cols 336-743 | [277,302) | j1(e5,q0) rb 21-45 = out cols 336-735 |
| 12 | [605,655) | j1(e5,q0) rb 93-142 = inter cols 744-1143 | [302,327) | j1(e5,q0) rb 46-70 = out cols 736-1135 |
| 13 | [655,705) | j1(e5,q0) rb 143-192 = inter cols 1144-1543 | [327,352) | j1(e5,q0) rb 71-95 = out cols 1136-1535 |
| 14 | [705,756) | j1(e5,q0) rb 193-243 = inter cols 1544-1951 | [352,378) | j1(e5,q0) rb 96-121 = out cols 1536-1951 |
| 15 | [756,806) | j1(e5,q0) rb 244-293 = inter cols 1952-2351 | [378,403) | j1(e5,q0) rb 122-146 = out cols 1952-2351 |
| 16 | [806,857) | j1(e5,q0) rb 294-344 = inter cols 2352-2759 | [403,428) | j1(e5,q0) rb 147-171 = out cols 2352-2751 |
| 17 | [857,907) | j1(e5,q0) rb 345-394 = inter cols 2760-3159 | [428,453) | j1(e5,q0) rb 172-196 = out cols 2752-3151 |
| 18 | [907,958) | j1(e5,q0) rb 395-445 = inter cols 3160-3567 | [453,479) | j1(e5,q0) rb 197-222 = out cols 3152-3567 |
| 19 | [958,1008) | j1(e5,q0) rb 446-495 = inter cols 3568-3967 | [479,504) | j1(e5,q0) rb 223-247 = out cols 3568-3967 |
| 20 | [1008,1058) | j1(e5,q0) rb 496-511 = inter cols 3968-4095; j2(e6,q0) rb 0-33 = inter cols 0-271 | [504,529) | j1(e5,q0) rb 248-255 = out cols 3968-4095; j2(e6,q0) rb 0-16 = out cols 0-271 |
| 21 | [1058,1109) | j2(e6,q0) rb 34-84 = inter cols 272-679 | [529,554) | j2(e6,q0) rb 17-41 = out cols 272-671 |
| 22 | [1109,1159) | j2(e6,q0) rb 85-134 = inter cols 680-1079 | [554,579) | j2(e6,q0) rb 42-66 = out cols 672-1071 |
| 23 | [1159,1210) | j2(e6,q0) rb 135-185 = inter cols 1080-1487 | [579,605) | j2(e6,q0) rb 67-92 = out cols 1072-1487 |
| 24 | [1210,1260) | j2(e6,q0) rb 186-235 = inter cols 1488-1887 | [605,630) | j2(e6,q0) rb 93-117 = out cols 1488-1887 |
| 25 | [1260,1311) | j2(e6,q0) rb 236-286 = inter cols 1888-2295 | [630,655) | j2(e6,q0) rb 118-142 = out cols 1888-2287 |
| 26 | [1311,1361) | j2(e6,q0) rb 287-336 = inter cols 2296-2695 | [655,680) | j2(e6,q0) rb 143-167 = out cols 2288-2687 |
| 27 | [1361,1411) | j2(e6,q0) rb 337-386 = inter cols 2696-3095 | [680,705) | j2(e6,q0) rb 168-192 = out cols 2688-3087 |
| 28 | [1411,1462) | j2(e6,q0) rb 387-437 = inter cols 3096-3503 | [705,731) | j2(e6,q0) rb 193-218 = out cols 3088-3503 |
| 29 | [1462,1512) | j2(e6,q0) rb 438-487 = inter cols 3504-3903 | [731,756) | j2(e6,q0) rb 219-243 = out cols 3504-3903 |
| 30 | [1512,1563) | j2(e6,q0) rb 488-511 = inter cols 3904-4095; j3(e7,q0) rb 0-26 = inter cols 0-215 | [756,781) | j2(e6,q0) rb 244-255 = out cols 3904-4095; j3(e7,q0) rb 0-12 = out cols 0-207 |
| 31 | [1563,1613) | j3(e7,q0) rb 27-76 = inter cols 216-615 | [781,806) | j3(e7,q0) rb 13-37 = out cols 208-607 |
| 32 | [1613,1664) | j3(e7,q0) rb 77-127 = inter cols 616-1023 | [806,832) | j3(e7,q0) rb 38-63 = out cols 608-1023 |
| 33 | [1664,1714) | j3(e7,q0) rb 128-177 = inter cols 1024-1423 | [832,857) | j3(e7,q0) rb 64-88 = out cols 1024-1423 |
| 34 | [1714,1764) | j3(e7,q0) rb 178-227 = inter cols 1424-1823 | [857,882) | j3(e7,q0) rb 89-113 = out cols 1424-1823 |
| 35 | [1764,1815) | j3(e7,q0) rb 228-278 = inter cols 1824-2231 | [882,907) | j3(e7,q0) rb 114-138 = out cols 1824-2223 |
| 36 | [1815,1865) | j3(e7,q0) rb 279-328 = inter cols 2232-2631 | [907,932) | j3(e7,q0) rb 139-163 = out cols 2224-2623 |
| 37 | [1865,1916) | j3(e7,q0) rb 329-379 = inter cols 2632-3039 | [932,958) | j3(e7,q0) rb 164-189 = out cols 2624-3039 |
| 38 | [1916,1966) | j3(e7,q0) rb 380-429 = inter cols 3040-3439 | [958,983) | j3(e7,q0) rb 190-214 = out cols 3040-3439 |
| 39 | [1966,2016) | j3(e7,q0) rb 430-479 = inter cols 3440-3839 | [983,1008) | j3(e7,q0) rb 215-239 = out cols 3440-3839 |
| 40 | [2016,2067) | j3(e7,q0) rb 480-511 = inter cols 3840-4095; j4(e9,q0) rb 0-18 = inter cols 0-151 | [1008,1033) | j3(e7,q0) rb 240-255 = out cols 3840-4095; j4(e9,q0) rb 0-8 = out cols 0-143 |
| 41 | [2067,2117) | j4(e9,q0) rb 19-68 = inter cols 152-551 | [1033,1058) | j4(e9,q0) rb 9-33 = out cols 144-543 |
| 42 | [2117,2168) | j4(e9,q0) rb 69-119 = inter cols 552-959 | [1058,1084) | j4(e9,q0) rb 34-59 = out cols 544-959 |
| 43 | [2168,2218) | j4(e9,q0) rb 120-169 = inter cols 960-1359 | [1084,1109) | j4(e9,q0) rb 60-84 = out cols 960-1359 |
| 44 | [2218,2269) | j4(e9,q0) rb 170-220 = inter cols 1360-1767 | [1109,1134) | j4(e9,q0) rb 85-109 = out cols 1360-1759 |
| 45 | [2269,2319) | j4(e9,q0) rb 221-270 = inter cols 1768-2167 | [1134,1159) | j4(e9,q0) rb 110-134 = out cols 1760-2159 |
| 46 | [2319,2369) | j4(e9,q0) rb 271-320 = inter cols 2168-2567 | [1159,1184) | j4(e9,q0) rb 135-159 = out cols 2160-2559 |
| 47 | [2369,2420) | j4(e9,q0) rb 321-371 = inter cols 2568-2975 | [1184,1210) | j4(e9,q0) rb 160-185 = out cols 2560-2975 |
| 48 | [2420,2470) | j4(e9,q0) rb 372-421 = inter cols 2976-3375 | [1210,1235) | j4(e9,q0) rb 186-210 = out cols 2976-3375 |
| 49 | [2470,2521) | j4(e9,q0) rb 422-472 = inter cols 3376-3783 | [1235,1260) | j4(e9,q0) rb 211-235 = out cols 3376-3775 |
| 50 | [2521,2571) | j4(e9,q0) rb 473-511 = inter cols 3784-4095; j5(e13,q0) rb 0-10 = inter cols 0-87 | [1260,1285) | j4(e9,q0) rb 236-255 = out cols 3776-4095; j5(e13,q0) rb 0-4 = out cols 0-79 |
| 51 | [2571,2622) | j5(e13,q0) rb 11-61 = inter cols 88-495 | [1285,1311) | j5(e13,q0) rb 5-30 = out cols 80-495 |
| 52 | [2622,2672) | j5(e13,q0) rb 62-111 = inter cols 496-895 | [1311,1336) | j5(e13,q0) rb 31-55 = out cols 496-895 |
| 53 | [2672,2722) | j5(e13,q0) rb 112-161 = inter cols 896-1295 | [1336,1361) | j5(e13,q0) rb 56-80 = out cols 896-1295 |
| 54 | [2722,2773) | j5(e13,q0) rb 162-212 = inter cols 1296-1703 | [1361,1386) | j5(e13,q0) rb 81-105 = out cols 1296-1695 |
| 55 | [2773,2823) | j5(e13,q0) rb 213-262 = inter cols 1704-2103 | [1386,1411) | j5(e13,q0) rb 106-130 = out cols 1696-2095 |
| 56 | [2823,2874) | j5(e13,q0) rb 263-313 = inter cols 2104-2511 | [1411,1437) | j5(e13,q0) rb 131-156 = out cols 2096-2511 |
| 57 | [2874,2924) | j5(e13,q0) rb 314-363 = inter cols 2512-2911 | [1437,1462) | j5(e13,q0) rb 157-181 = out cols 2512-2911 |
| 58 | [2924,2975) | j5(e13,q0) rb 364-414 = inter cols 2912-3319 | [1462,1487) | j5(e13,q0) rb 182-206 = out cols 2912-3311 |
| 59 | [2975,3025) | j5(e13,q0) rb 415-464 = inter cols 3320-3719 | [1487,1512) | j5(e13,q0) rb 207-231 = out cols 3312-3711 |
| 60 | [3025,3075) | j5(e13,q0) rb 465-511 = inter cols 3720-4095; j6(e13,q1) rb 0-2 = inter cols 0-23 | [1512,1537) | j5(e13,q0) rb 232-255 = out cols 3712-4095; j6(e13,q1) rb 0-0 = out cols 0-15 |
| 61 | [3075,3126) | j6(e13,q1) rb 3-53 = inter cols 24-431 | [1537,1563) | j6(e13,q1) rb 1-26 = out cols 16-431 |
| 62 | [3126,3176) | j6(e13,q1) rb 54-103 = inter cols 432-831 | [1563,1588) | j6(e13,q1) rb 27-51 = out cols 432-831 |
| 63 | [3176,3227) | j6(e13,q1) rb 104-154 = inter cols 832-1239 | [1588,1613) | j6(e13,q1) rb 52-76 = out cols 832-1231 |
| 64 | [3227,3277) | j6(e13,q1) rb 155-204 = inter cols 1240-1639 | [1613,1638) | j6(e13,q1) rb 77-101 = out cols 1232-1631 |
| 65 | [3277,3328) | j6(e13,q1) rb 205-255 = inter cols 1640-2047 | [1638,1664) | j6(e13,q1) rb 102-127 = out cols 1632-2047 |
| 66 | [3328,3378) | j6(e13,q1) rb 256-305 = inter cols 2048-2447 | [1664,1689) | j6(e13,q1) rb 128-152 = out cols 2048-2447 |
| 67 | [3378,3428) | j6(e13,q1) rb 306-355 = inter cols 2448-2847 | [1689,1714) | j6(e13,q1) rb 153-177 = out cols 2448-2847 |
| 68 | [3428,3479) | j6(e13,q1) rb 356-406 = inter cols 2848-3255 | [1714,1739) | j6(e13,q1) rb 178-202 = out cols 2848-3247 |
| 69 | [3479,3529) | j6(e13,q1) rb 407-456 = inter cols 3256-3655 | [1739,1764) | j6(e13,q1) rb 203-227 = out cols 3248-3647 |
| 70 | [3529,3580) | j6(e13,q1) rb 457-507 = inter cols 3656-4063 | [1764,1790) | j6(e13,q1) rb 228-253 = out cols 3648-4063 |
| 71 | [3580,3630) | j6(e13,q1) rb 508-511 = inter cols 4064-4095; j7(e24,q0) rb 0-45 = inter cols 0-367 | [1790,1815) | j6(e13,q1) rb 254-255 = out cols 4064-4095; j7(e24,q0) rb 0-22 = out cols 0-367 |
| 72 | [3630,3680) | j7(e24,q0) rb 46-95 = inter cols 368-767 | [1815,1840) | j7(e24,q0) rb 23-47 = out cols 368-767 |
| 73 | [3680,3731) | j7(e24,q0) rb 96-146 = inter cols 768-1175 | [1840,1865) | j7(e24,q0) rb 48-72 = out cols 768-1167 |
| 74 | [3731,3781) | j7(e24,q0) rb 147-196 = inter cols 1176-1575 | [1865,1890) | j7(e24,q0) rb 73-97 = out cols 1168-1567 |
| 75 | [3781,3832) | j7(e24,q0) rb 197-247 = inter cols 1576-1983 | [1890,1916) | j7(e24,q0) rb 98-123 = out cols 1568-1983 |
| 76 | [3832,3882) | j7(e24,q0) rb 248-297 = inter cols 1984-2383 | [1916,1941) | j7(e24,q0) rb 124-148 = out cols 1984-2383 |
| 77 | [3882,3933) | j7(e24,q0) rb 298-348 = inter cols 2384-2791 | [1941,1966) | j7(e24,q0) rb 149-173 = out cols 2384-2783 |
| 78 | [3933,3983) | j7(e24,q0) rb 349-398 = inter cols 2792-3191 | [1966,1991) | j7(e24,q0) rb 174-198 = out cols 2784-3183 |
| 79 | [3983,4033) | j7(e24,q0) rb 399-448 = inter cols 3192-3591 | [1991,2016) | j7(e24,q0) rb 199-223 = out cols 3184-3583 |
| 80 | [4033,4084) | j7(e24,q0) rb 449-499 = inter cols 3592-3999 | [2016,2042) | j7(e24,q0) rb 224-249 = out cols 3584-3999 |
| 81 | [4084,4134) | j7(e24,q0) rb 500-511 = inter cols 4000-4095; j8(e24,q1) rb 0-37 = inter cols 0-303 | [2042,2067) | j7(e24,q0) rb 250-255 = out cols 4000-4095; j8(e24,q1) rb 0-18 = out cols 0-303 |
| 82 | [4134,4185) | j8(e24,q1) rb 38-88 = inter cols 304-711 | [2067,2092) | j8(e24,q1) rb 19-43 = out cols 304-703 |
| 83 | [4185,4235) | j8(e24,q1) rb 89-138 = inter cols 712-1111 | [2092,2117) | j8(e24,q1) rb 44-68 = out cols 704-1103 |
| 84 | [4235,4286) | j8(e24,q1) rb 139-189 = inter cols 1112-1519 | [2117,2143) | j8(e24,q1) rb 69-94 = out cols 1104-1519 |
| 85 | [4286,4336) | j8(e24,q1) rb 190-239 = inter cols 1520-1919 | [2143,2168) | j8(e24,q1) rb 95-119 = out cols 1520-1919 |
| 86 | [4336,4386) | j8(e24,q1) rb 240-289 = inter cols 1920-2319 | [2168,2193) | j8(e24,q1) rb 120-144 = out cols 1920-2319 |
| 87 | [4386,4437) | j8(e24,q1) rb 290-340 = inter cols 2320-2727 | [2193,2218) | j8(e24,q1) rb 145-169 = out cols 2320-2719 |
| 88 | [4437,4487) | j8(e24,q1) rb 341-390 = inter cols 2728-3127 | [2218,2243) | j8(e24,q1) rb 170-194 = out cols 2720-3119 |
| 89 | [4487,4538) | j8(e24,q1) rb 391-441 = inter cols 3128-3535 | [2243,2269) | j8(e24,q1) rb 195-220 = out cols 3120-3535 |
| 90 | [4538,4588) | j8(e24,q1) rb 442-491 = inter cols 3536-3935 | [2269,2294) | j8(e24,q1) rb 221-245 = out cols 3536-3935 |
| 91 | [4588,4639) | j8(e24,q1) rb 492-511 = inter cols 3936-4095; j9(e25,q0) rb 0-30 = inter cols 0-247 | [2294,2319) | j8(e24,q1) rb 246-255 = out cols 3936-4095; j9(e25,q0) rb 0-14 = out cols 0-239 |
| 92 | [4639,4689) | j9(e25,q0) rb 31-80 = inter cols 248-647 | [2319,2344) | j9(e25,q0) rb 15-39 = out cols 240-639 |
| 93 | [4689,4739) | j9(e25,q0) rb 81-130 = inter cols 648-1047 | [2344,2369) | j9(e25,q0) rb 40-64 = out cols 640-1039 |
| 94 | [4739,4790) | j9(e25,q0) rb 131-181 = inter cols 1048-1455 | [2369,2395) | j9(e25,q0) rb 65-90 = out cols 1040-1455 |
| 95 | [4790,4840) | j9(e25,q0) rb 182-231 = inter cols 1456-1855 | [2395,2420) | j9(e25,q0) rb 91-115 = out cols 1456-1855 |
| 96 | [4840,4891) | j9(e25,q0) rb 232-282 = inter cols 1856-2263 | [2420,2445) | j9(e25,q0) rb 116-140 = out cols 1856-2255 |
| 97 | [4891,4941) | j9(e25,q0) rb 283-332 = inter cols 2264-2663 | [2445,2470) | j9(e25,q0) rb 141-165 = out cols 2256-2655 |
| 98 | [4941,4992) | j9(e25,q0) rb 333-383 = inter cols 2664-3071 | [2470,2496) | j9(e25,q0) rb 166-191 = out cols 2656-3071 |
| 99 | [4992,5042) | j9(e25,q0) rb 384-433 = inter cols 3072-3471 | [2496,2521) | j9(e25,q0) rb 192-216 = out cols 3072-3471 |
| 100 | [5042,5092) | j9(e25,q0) rb 434-483 = inter cols 3472-3871 | [2521,2546) | j9(e25,q0) rb 217-241 = out cols 3472-3871 |
| 101 | [5092,5143) | j9(e25,q0) rb 484-511 = inter cols 3872-4095; j10(e26,q0) rb 0-22 = inter cols 0-183 | [2546,2571) | j9(e25,q0) rb 242-255 = out cols 3872-4095; j10(e26,q0) rb 0-10 = out cols 0-175 |
| 102 | [5143,5193) | j10(e26,q0) rb 23-72 = inter cols 184-583 | [2571,2596) | j10(e26,q0) rb 11-35 = out cols 176-575 |
| 103 | [5193,5244) | j10(e26,q0) rb 73-123 = inter cols 584-991 | [2596,2622) | j10(e26,q0) rb 36-61 = out cols 576-991 |
| 104 | [5244,5294) | j10(e26,q0) rb 124-173 = inter cols 992-1391 | [2622,2647) | j10(e26,q0) rb 62-86 = out cols 992-1391 |
| 105 | [5294,5344) | j10(e26,q0) rb 174-223 = inter cols 1392-1791 | [2647,2672) | j10(e26,q0) rb 87-111 = out cols 1392-1791 |
| 106 | [5344,5395) | j10(e26,q0) rb 224-274 = inter cols 1792-2199 | [2672,2697) | j10(e26,q0) rb 112-136 = out cols 1792-2191 |
| 107 | [5395,5445) | j10(e26,q0) rb 275-324 = inter cols 2200-2599 | [2697,2722) | j10(e26,q0) rb 137-161 = out cols 2192-2591 |
| 108 | [5445,5496) | j10(e26,q0) rb 325-375 = inter cols 2600-3007 | [2722,2748) | j10(e26,q0) rb 162-187 = out cols 2592-3007 |
| 109 | [5496,5546) | j10(e26,q0) rb 376-425 = inter cols 3008-3407 | [2748,2773) | j10(e26,q0) rb 188-212 = out cols 3008-3407 |
| 110 | [5546,5597) | j10(e26,q0) rb 426-476 = inter cols 3408-3815 | [2773,2798) | j10(e26,q0) rb 213-237 = out cols 3408-3807 |
| 111 | [5597,5647) | j10(e26,q0) rb 477-511 = inter cols 3816-4095; j11(e28,q0) rb 0-14 = inter cols 0-119 | [2798,2823) | j10(e26,q0) rb 238-255 = out cols 3808-4095; j11(e28,q0) rb 0-6 = out cols 0-111 |
| 112 | [5647,5697) | j11(e28,q0) rb 15-64 = inter cols 120-519 | [2823,2848) | j11(e28,q0) rb 7-31 = out cols 112-511 |
| 113 | [5697,5748) | j11(e28,q0) rb 65-115 = inter cols 520-927 | [2848,2874) | j11(e28,q0) rb 32-57 = out cols 512-927 |
| 114 | [5748,5798) | j11(e28,q0) rb 116-165 = inter cols 928-1327 | [2874,2899) | j11(e28,q0) rb 58-82 = out cols 928-1327 |
| 115 | [5798,5849) | j11(e28,q0) rb 166-216 = inter cols 1328-1735 | [2899,2924) | j11(e28,q0) rb 83-107 = out cols 1328-1727 |
| 116 | [5849,5899) | j11(e28,q0) rb 217-266 = inter cols 1736-2135 | [2924,2949) | j11(e28,q0) rb 108-132 = out cols 1728-2127 |
| 117 | [5899,5950) | j11(e28,q0) rb 267-317 = inter cols 2136-2543 | [2949,2975) | j11(e28,q0) rb 133-158 = out cols 2128-2543 |
| 118 | [5950,6000) | j11(e28,q0) rb 318-367 = inter cols 2544-2943 | [2975,3000) | j11(e28,q0) rb 159-183 = out cols 2544-2943 |
| 119 | [6000,6050) | j11(e28,q0) rb 368-417 = inter cols 2944-3343 | [3000,3025) | j11(e28,q0) rb 184-208 = out cols 2944-3343 |
| 120 | [6050,6101) | j11(e28,q0) rb 418-468 = inter cols 3344-3751 | [3025,3050) | j11(e28,q0) rb 209-233 = out cols 3344-3743 |
| 121 | [6101,6151) | j11(e28,q0) rb 469-511 = inter cols 3752-4095; j12(e30,q0) rb 0-6 = inter cols 0-55 | [3050,3075) | j11(e28,q0) rb 234-255 = out cols 3744-4095; j12(e30,q0) rb 0-2 = out cols 0-47 |
| 122 | [6151,6202) | j12(e30,q0) rb 7-57 = inter cols 56-463 | [3075,3101) | j12(e30,q0) rb 3-28 = out cols 48-463 |
| 123 | [6202,6252) | j12(e30,q0) rb 58-107 = inter cols 464-863 | [3101,3126) | j12(e30,q0) rb 29-53 = out cols 464-863 |
| 124 | [6252,6303) | j12(e30,q0) rb 108-158 = inter cols 864-1271 | [3126,3151) | j12(e30,q0) rb 54-78 = out cols 864-1263 |
| 125 | [6303,6353) | j12(e30,q0) rb 159-208 = inter cols 1272-1671 | [3151,3176) | j12(e30,q0) rb 79-103 = out cols 1264-1663 |
| 126 | [6353,6403) | j12(e30,q0) rb 209-258 = inter cols 1672-2071 | [3176,3201) | j12(e30,q0) rb 104-128 = out cols 1664-2063 |
| 127 | [6403,6454) | j12(e30,q0) rb 259-309 = inter cols 2072-2479 | [3201,3227) | j12(e30,q0) rb 129-154 = out cols 2064-2479 |
| 128 | [6454,6504) | j12(e30,q0) rb 310-359 = inter cols 2480-2879 | [3227,3252) | j12(e30,q0) rb 155-179 = out cols 2480-2879 |
| 129 | [6504,6555) | j12(e30,q0) rb 360-410 = inter cols 2880-3287 | [3252,3277) | j12(e30,q0) rb 180-204 = out cols 2880-3279 |
| 130 | [6555,6605) | j12(e30,q0) rb 411-460 = inter cols 3288-3687 | [3277,3302) | j12(e30,q0) rb 205-229 = out cols 3280-3679 |
| 131 | [6605,6656) | j12(e30,q0) rb 461-511 = inter cols 3688-4095 | [3302,3328) | j12(e30,q0) rb 230-255 = out cols 3680-4095 |

## Appendix B: bs32 WGS, 0353 lab routing, all 132 CTAs (VERIFIED stage counts)

| CTA | A [g0,g1) | A order | B [g0,g1) | B order |
|---:|---|---|---|---|
| 0 | [0,54) | u3(j0.U3, inter 384-511) s0-5 SPLIT slot=0 finisher=last arriver → u0(j0.U0, inter 0-127) s0-15 → u1(j0.U1, inter 128-255) s0-15 → u2(j0.U2, inter 256-383) s0-15 | [0,27) | u0(j0.U0, out 0-255) s0-15 → u1(j0.U1, out 256-511) s0-10 SPLIT slot=0 FINISHER |
| 1 | [54,108) | u6(j0.U6, inter 768-895) s0-11 SPLIT slot=1 finisher=last arriver → u3(j0.U3, inter 384-511) s6-15 SPLIT slot=0 finisher=last arriver → u4(j0.U4, inter 512-639) s0-15 → u5(j0.U5, inter 640-767) s0-15 | [27,54) | u1(j0.U1, out 256-511) s11-15 SPLIT slot=0 adds, no finish → u2(j0.U2, out 512-767) s0-15 → u3(j0.U3, out 768-1023) s0-5 SPLIT slot=1 FINISHER |
| 2 | [108,162) | u10(j0.U10, inter 1280-1407) s0-1 SPLIT slot=2 finisher=last arriver → u6(j0.U6, inter 768-895) s12-15 SPLIT slot=1 finisher=last arriver → u7(j0.U7, inter 896-1023) s0-15 → u8(j0.U8, inter 1024-1151) s0-15 → u9(j0.U9, inter 1152-1279) s0-15 | [54,81) | u3(j0.U3, out 768-1023) s6-15 SPLIT slot=1 adds, no finish → u4(j0.U4, out 1024-1279) s0-15 → u5(j0.U5, out 1280-1535) s0-0 SPLIT slot=2 FINISHER |
| 3 | [162,217) | u13(j0.U13, inter 1664-1791) s0-8 SPLIT slot=3 finisher=last arriver → u10(j0.U10, inter 1280-1407) s2-15 SPLIT slot=2 finisher=last arriver → u11(j0.U11, inter 1408-1535) s0-15 → u12(j0.U12, inter 1536-1663) s0-15 | [81,108) | u5(j0.U5, out 1280-1535) s1-15 SPLIT slot=2 adds, no finish → u6(j0.U6, out 1536-1791) s0-11 SPLIT slot=3 FINISHER |
| 4 | [217,271) | u16(j0.U16, inter 2048-2175) s0-14 SPLIT slot=4 finisher=last arriver → u13(j0.U13, inter 1664-1791) s9-15 SPLIT slot=3 finisher=last arriver → u14(j0.U14, inter 1792-1919) s0-15 → u15(j0.U15, inter 1920-2047) s0-15 | [108,135) | u6(j0.U6, out 1536-1791) s12-15 SPLIT slot=3 adds, no finish → u7(j0.U7, out 1792-2047) s0-15 → u8(j0.U8, out 2048-2303) s0-6 SPLIT slot=4 FINISHER |
| 5 | [271,325) | u20(j0.U20, inter 2560-2687) s0-4 SPLIT slot=5 finisher=last arriver → u16(j0.U16, inter 2048-2175) s15-15 SPLIT slot=4 finisher=last arriver → u17(j0.U17, inter 2176-2303) s0-15 → u18(j0.U18, inter 2304-2431) s0-15 → u19(j0.U19, inter 2432-2559) s0-15 | [135,162) | u8(j0.U8, out 2048-2303) s7-15 SPLIT slot=4 adds, no finish → u9(j0.U9, out 2304-2559) s0-15 → u10(j0.U10, out 2560-2815) s0-1 SPLIT slot=5 FINISHER |
| 6 | [325,380) | u23(j0.U23, inter 2944-3071) s0-11 SPLIT slot=6 finisher=last arriver → u20(j0.U20, inter 2560-2687) s5-15 SPLIT slot=5 finisher=last arriver → u21(j0.U21, inter 2688-2815) s0-15 → u22(j0.U22, inter 2816-2943) s0-15 | [162,190) | u10(j0.U10, out 2560-2815) s2-15 SPLIT slot=5 adds, no finish → u11(j0.U11, out 2816-3071) s0-13 SPLIT slot=6 FINISHER |
| 7 | [380,434) | u27(j0.U27, inter 3456-3583) s0-1 SPLIT slot=7 finisher=last arriver → u23(j0.U23, inter 2944-3071) s12-15 SPLIT slot=6 finisher=last arriver → u24(j0.U24, inter 3072-3199) s0-15 → u25(j0.U25, inter 3200-3327) s0-15 → u26(j0.U26, inter 3328-3455) s0-15 | [190,217) | u11(j0.U11, out 2816-3071) s14-15 SPLIT slot=6 adds, no finish → u12(j0.U12, out 3072-3327) s0-15 → u13(j0.U13, out 3328-3583) s0-8 SPLIT slot=7 FINISHER |
| 8 | [434,488) | u30(j0.U30, inter 3840-3967) s0-7 SPLIT slot=8 finisher=last arriver → u27(j0.U27, inter 3456-3583) s2-15 SPLIT slot=7 finisher=last arriver → u28(j0.U28, inter 3584-3711) s0-15 → u29(j0.U29, inter 3712-3839) s0-15 | [217,244) | u13(j0.U13, out 3328-3583) s9-15 SPLIT slot=7 adds, no finish → u14(j0.U14, out 3584-3839) s0-15 → u15(j0.U15, out 3840-4095) s0-3 SPLIT slot=8 FINISHER |
| 9 | [488,543) | u33(j1.U1, inter 128-255) s0-14 SPLIT slot=9 finisher=last arriver → u30(j0.U30, inter 3840-3967) s8-15 SPLIT slot=8 finisher=last arriver → u31(j0.U31, inter 3968-4095) s0-15 → u32(j1.U0, inter 0-127) s0-15 | [244,271) | u15(j0.U15, out 3840-4095) s4-15 SPLIT slot=8 adds, no finish → u16(j1.U0, out 0-255) s0-14 SPLIT slot=9 FINISHER |
| 10 | [543,597) | u37(j1.U5, inter 640-767) s0-4 SPLIT slot=10 finisher=last arriver → u33(j1.U1, inter 128-255) s15-15 SPLIT slot=9 finisher=last arriver → u34(j1.U2, inter 256-383) s0-15 → u35(j1.U3, inter 384-511) s0-15 → u36(j1.U4, inter 512-639) s0-15 | [271,298) | u16(j1.U0, out 0-255) s15-15 SPLIT slot=9 adds, no finish → u17(j1.U1, out 256-511) s0-15 → u18(j1.U2, out 512-767) s0-9 SPLIT slot=10 FINISHER |
| 11 | [597,651) | u40(j1.U8, inter 1024-1151) s0-10 SPLIT slot=11 finisher=last arriver → u37(j1.U5, inter 640-767) s5-15 SPLIT slot=10 finisher=last arriver → u38(j1.U6, inter 768-895) s0-15 → u39(j1.U7, inter 896-1023) s0-15 | [298,325) | u18(j1.U2, out 512-767) s10-15 SPLIT slot=10 adds, no finish → u19(j1.U3, out 768-1023) s0-15 → u20(j1.U4, out 1024-1279) s0-4 SPLIT slot=11 FINISHER |
| 12 | [651,705) | u44(j1.U12, inter 1536-1663) s0-0 SPLIT slot=12 finisher=last arriver → u40(j1.U8, inter 1024-1151) s11-15 SPLIT slot=11 finisher=last arriver → u41(j1.U9, inter 1152-1279) s0-15 → u42(j1.U10, inter 1280-1407) s0-15 → u43(j1.U11, inter 1408-1535) s0-15 | [325,352) | u20(j1.U4, out 1024-1279) s5-15 SPLIT slot=11 adds, no finish → u21(j1.U5, out 1280-1535) s0-15 |
| 13 | [705,760) | u47(j1.U15, inter 1920-2047) s0-7 SPLIT slot=13 finisher=last arriver → u44(j1.U12, inter 1536-1663) s1-15 SPLIT slot=12 finisher=last arriver → u45(j1.U13, inter 1664-1791) s0-15 → u46(j1.U14, inter 1792-1919) s0-15 | [352,380) | u22(j1.U6, out 1536-1791) s0-15 → u23(j1.U7, out 1792-2047) s0-11 SPLIT slot=13 FINISHER |
| 14 | [760,814) | u50(j1.U18, inter 2304-2431) s0-13 SPLIT slot=14 finisher=last arriver → u47(j1.U15, inter 1920-2047) s8-15 SPLIT slot=13 finisher=last arriver → u48(j1.U16, inter 2048-2175) s0-15 → u49(j1.U17, inter 2176-2303) s0-15 | [380,407) | u23(j1.U7, out 1792-2047) s12-15 SPLIT slot=13 adds, no finish → u24(j1.U8, out 2048-2303) s0-15 → u25(j1.U9, out 2304-2559) s0-6 SPLIT slot=14 FINISHER |
| 15 | [814,868) | u54(j1.U22, inter 2816-2943) s0-3 SPLIT slot=15 finisher=last arriver → u50(j1.U18, inter 2304-2431) s14-15 SPLIT slot=14 finisher=last arriver → u51(j1.U19, inter 2432-2559) s0-15 → u52(j1.U20, inter 2560-2687) s0-15 → u53(j1.U21, inter 2688-2815) s0-15 | [407,434) | u25(j1.U9, out 2304-2559) s7-15 SPLIT slot=14 adds, no finish → u26(j1.U10, out 2560-2815) s0-15 → u27(j1.U11, out 2816-3071) s0-1 SPLIT slot=15 FINISHER |
| 16 | [868,923) | u57(j1.U25, inter 3200-3327) s0-10 SPLIT slot=16 finisher=last arriver → u54(j1.U22, inter 2816-2943) s4-15 SPLIT slot=15 finisher=last arriver → u55(j1.U23, inter 2944-3071) s0-15 → u56(j1.U24, inter 3072-3199) s0-15 | [434,461) | u27(j1.U11, out 2816-3071) s2-15 SPLIT slot=15 adds, no finish → u28(j1.U12, out 3072-3327) s0-12 SPLIT slot=16 FINISHER |
| 17 | [923,977) | u61(j1.U29, inter 3712-3839) s0-0 SPLIT slot=17 finisher=last arriver → u57(j1.U25, inter 3200-3327) s11-15 SPLIT slot=16 finisher=last arriver → u58(j1.U26, inter 3328-3455) s0-15 → u59(j1.U27, inter 3456-3583) s0-15 → u60(j1.U28, inter 3584-3711) s0-15 | [461,488) | u28(j1.U12, out 3072-3327) s13-15 SPLIT slot=16 adds, no finish → u29(j1.U13, out 3328-3583) s0-15 → u30(j1.U14, out 3584-3839) s0-7 SPLIT slot=17 FINISHER |
| 18 | [977,1031) | u64(j2.U0, inter 0-127) s0-6 SPLIT slot=18 finisher=last arriver → u61(j1.U29, inter 3712-3839) s1-15 SPLIT slot=17 finisher=last arriver → u62(j1.U30, inter 3840-3967) s0-15 → u63(j1.U31, inter 3968-4095) s0-15 | [488,515) | u30(j1.U14, out 3584-3839) s8-15 SPLIT slot=17 adds, no finish → u31(j1.U15, out 3840-4095) s0-15 → u32(j2.U0, out 0-255) s0-2 SPLIT slot=18 FINISHER |
| 19 | [1031,1086) | u67(j2.U3, inter 384-511) s0-13 SPLIT slot=19 finisher=last arriver → u64(j2.U0, inter 0-127) s7-15 SPLIT slot=18 finisher=last arriver → u65(j2.U1, inter 128-255) s0-15 → u66(j2.U2, inter 256-383) s0-15 | [515,543) | u32(j2.U0, out 0-255) s3-15 SPLIT slot=18 adds, no finish → u33(j2.U1, out 256-511) s0-14 SPLIT slot=19 FINISHER |
| 20 | [1086,1140) | u71(j2.U7, inter 896-1023) s0-3 SPLIT slot=20 finisher=last arriver → u67(j2.U3, inter 384-511) s14-15 SPLIT slot=19 finisher=last arriver → u68(j2.U4, inter 512-639) s0-15 → u69(j2.U5, inter 640-767) s0-15 → u70(j2.U6, inter 768-895) s0-15 | [543,570) | u33(j2.U1, out 256-511) s15-15 SPLIT slot=19 adds, no finish → u34(j2.U2, out 512-767) s0-15 → u35(j2.U3, out 768-1023) s0-9 SPLIT slot=20 FINISHER |
| 21 | [1140,1194) | u74(j2.U10, inter 1280-1407) s0-9 SPLIT slot=21 finisher=last arriver → u71(j2.U7, inter 896-1023) s4-15 SPLIT slot=20 finisher=last arriver → u72(j2.U8, inter 1024-1151) s0-15 → u73(j2.U9, inter 1152-1279) s0-15 | [570,597) | u35(j2.U3, out 768-1023) s10-15 SPLIT slot=20 adds, no finish → u36(j2.U4, out 1024-1279) s0-15 → u37(j2.U5, out 1280-1535) s0-4 SPLIT slot=21 FINISHER |
| 22 | [1194,1248) | u74(j2.U10, inter 1280-1407) s10-15 SPLIT slot=21 finisher=last arriver → u75(j2.U11, inter 1408-1535) s0-15 → u76(j2.U12, inter 1536-1663) s0-15 → u77(j2.U13, inter 1664-1791) s0-15 | [597,624) | u37(j2.U5, out 1280-1535) s5-15 SPLIT slot=21 adds, no finish → u38(j2.U6, out 1536-1791) s0-15 |
| 23 | [1248,1303) | u81(j2.U17, inter 2176-2303) s0-6 SPLIT slot=23 finisher=last arriver → u78(j2.U14, inter 1792-1919) s0-15 → u79(j2.U15, inter 1920-2047) s0-15 → u80(j2.U16, inter 2048-2175) s0-15 | [624,651) | u39(j2.U7, out 1792-2047) s0-15 → u40(j2.U8, out 2048-2303) s0-10 SPLIT slot=23 FINISHER |
| 24 | [1303,1357) | u84(j2.U20, inter 2560-2687) s0-12 SPLIT slot=24 finisher=last arriver → u81(j2.U17, inter 2176-2303) s7-15 SPLIT slot=23 finisher=last arriver → u82(j2.U18, inter 2304-2431) s0-15 → u83(j2.U19, inter 2432-2559) s0-15 | [651,678) | u40(j2.U8, out 2048-2303) s11-15 SPLIT slot=23 adds, no finish → u41(j2.U9, out 2304-2559) s0-15 → u42(j2.U10, out 2560-2815) s0-5 SPLIT slot=24 FINISHER |
| 25 | [1357,1411) | u88(j2.U24, inter 3072-3199) s0-2 SPLIT slot=25 finisher=last arriver → u84(j2.U20, inter 2560-2687) s13-15 SPLIT slot=24 finisher=last arriver → u85(j2.U21, inter 2688-2815) s0-15 → u86(j2.U22, inter 2816-2943) s0-15 → u87(j2.U23, inter 2944-3071) s0-15 | [678,705) | u42(j2.U10, out 2560-2815) s6-15 SPLIT slot=24 adds, no finish → u43(j2.U11, out 2816-3071) s0-15 → u44(j2.U12, out 3072-3327) s0-0 SPLIT slot=25 FINISHER |
| 26 | [1411,1466) | u91(j2.U27, inter 3456-3583) s0-9 SPLIT slot=26 finisher=last arriver → u88(j2.U24, inter 3072-3199) s3-15 SPLIT slot=25 finisher=last arriver → u89(j2.U25, inter 3200-3327) s0-15 → u90(j2.U26, inter 3328-3455) s0-15 | [705,733) | u44(j2.U12, out 3072-3327) s1-15 SPLIT slot=25 adds, no finish → u45(j2.U13, out 3328-3583) s0-12 SPLIT slot=26 FINISHER |
| 27 | [1466,1520) | u91(j2.U27, inter 3456-3583) s10-15 SPLIT slot=26 finisher=last arriver → u92(j2.U28, inter 3584-3711) s0-15 → u93(j2.U29, inter 3712-3839) s0-15 → u94(j2.U30, inter 3840-3967) s0-15 | [733,760) | u45(j2.U13, out 3328-3583) s13-15 SPLIT slot=26 adds, no finish → u46(j2.U14, out 3584-3839) s0-15 → u47(j2.U15, out 3840-4095) s0-7 SPLIT slot=27 FINISHER |
| 28 | [1520,1574) | u98(j3.U2, inter 256-383) s0-5 SPLIT slot=28 finisher=last arriver → u95(j2.U31, inter 3968-4095) s0-15 → u96(j3.U0, inter 0-127) s0-15 → u97(j3.U1, inter 128-255) s0-15 | [760,787) | u47(j2.U15, out 3840-4095) s8-15 SPLIT slot=27 adds, no finish → u48(j3.U0, out 0-255) s0-15 → u49(j3.U1, out 256-511) s0-2 SPLIT slot=28 FINISHER |
| 29 | [1574,1629) | u101(j3.U5, inter 640-767) s0-12 SPLIT slot=29 finisher=last arriver → u98(j3.U2, inter 256-383) s6-15 SPLIT slot=28 finisher=last arriver → u99(j3.U3, inter 384-511) s0-15 → u100(j3.U4, inter 512-639) s0-15 | [787,814) | u49(j3.U1, out 256-511) s3-15 SPLIT slot=28 adds, no finish → u50(j3.U2, out 512-767) s0-13 SPLIT slot=29 FINISHER |
| 30 | [1629,1683) | u105(j3.U9, inter 1152-1279) s0-2 SPLIT slot=30 finisher=last arriver → u101(j3.U5, inter 640-767) s13-15 SPLIT slot=29 finisher=last arriver → u102(j3.U6, inter 768-895) s0-15 → u103(j3.U7, inter 896-1023) s0-15 → u104(j3.U8, inter 1024-1151) s0-15 | [814,841) | u50(j3.U2, out 512-767) s14-15 SPLIT slot=29 adds, no finish → u51(j3.U3, out 768-1023) s0-15 → u52(j3.U4, out 1024-1279) s0-8 SPLIT slot=30 FINISHER |
| 31 | [1683,1737) | u108(j3.U12, inter 1536-1663) s0-8 SPLIT slot=31 finisher=last arriver → u105(j3.U9, inter 1152-1279) s3-15 SPLIT slot=30 finisher=last arriver → u106(j3.U10, inter 1280-1407) s0-15 → u107(j3.U11, inter 1408-1535) s0-15 | [841,868) | u52(j3.U4, out 1024-1279) s9-15 SPLIT slot=30 adds, no finish → u53(j3.U5, out 1280-1535) s0-15 → u54(j3.U6, out 1536-1791) s0-3 SPLIT slot=31 FINISHER |
| 32 | [1737,1792) | u108(j3.U12, inter 1536-1663) s9-15 SPLIT slot=31 finisher=last arriver → u109(j3.U13, inter 1664-1791) s0-15 → u110(j3.U14, inter 1792-1919) s0-15 → u111(j3.U15, inter 1920-2047) s0-15 | [868,896) | u54(j3.U6, out 1536-1791) s4-15 SPLIT slot=31 adds, no finish → u55(j3.U7, out 1792-2047) s0-15 |
| 33 | [1792,1846) | u115(j3.U19, inter 2432-2559) s0-5 SPLIT slot=33 finisher=last arriver → u112(j3.U16, inter 2048-2175) s0-15 → u113(j3.U17, inter 2176-2303) s0-15 → u114(j3.U18, inter 2304-2431) s0-15 | [896,923) | u56(j3.U8, out 2048-2303) s0-15 → u57(j3.U9, out 2304-2559) s0-10 SPLIT slot=33 FINISHER |
| 34 | [1846,1900) | u118(j3.U22, inter 2816-2943) s0-11 SPLIT slot=34 finisher=last arriver → u115(j3.U19, inter 2432-2559) s6-15 SPLIT slot=33 finisher=last arriver → u116(j3.U20, inter 2560-2687) s0-15 → u117(j3.U21, inter 2688-2815) s0-15 | [923,950) | u57(j3.U9, out 2304-2559) s11-15 SPLIT slot=33 adds, no finish → u58(j3.U10, out 2560-2815) s0-15 → u59(j3.U11, out 2816-3071) s0-5 SPLIT slot=34 FINISHER |
| 35 | [1900,1954) | u122(j3.U26, inter 3328-3455) s0-1 SPLIT slot=35 finisher=last arriver → u118(j3.U22, inter 2816-2943) s12-15 SPLIT slot=34 finisher=last arriver → u119(j3.U23, inter 2944-3071) s0-15 → u120(j3.U24, inter 3072-3199) s0-15 → u121(j3.U25, inter 3200-3327) s0-15 | [950,977) | u59(j3.U11, out 2816-3071) s6-15 SPLIT slot=34 adds, no finish → u60(j3.U12, out 3072-3327) s0-15 → u61(j3.U13, out 3328-3583) s0-0 SPLIT slot=35 FINISHER |
| 36 | [1954,2009) | u125(j3.U29, inter 3712-3839) s0-8 SPLIT slot=36 finisher=last arriver → u122(j3.U26, inter 3328-3455) s2-15 SPLIT slot=35 finisher=last arriver → u123(j3.U27, inter 3456-3583) s0-15 → u124(j3.U28, inter 3584-3711) s0-15 | [977,1004) | u61(j3.U13, out 3328-3583) s1-15 SPLIT slot=35 adds, no finish → u62(j3.U14, out 3584-3839) s0-11 SPLIT slot=36 FINISHER |
| 37 | [2009,2063) | u128(j4.U0, inter 0-127) s0-14 SPLIT slot=37 finisher=last arriver → u125(j3.U29, inter 3712-3839) s9-15 SPLIT slot=36 finisher=last arriver → u126(j3.U30, inter 3840-3967) s0-15 → u127(j3.U31, inter 3968-4095) s0-15 | [1004,1031) | u62(j3.U14, out 3584-3839) s12-15 SPLIT slot=36 adds, no finish → u63(j3.U15, out 3840-4095) s0-15 → u64(j4.U0, out 0-255) s0-6 SPLIT slot=37 FINISHER |
| 38 | [2063,2117) | u132(j4.U4, inter 512-639) s0-4 SPLIT slot=38 finisher=last arriver → u128(j4.U0, inter 0-127) s15-15 SPLIT slot=37 finisher=last arriver → u129(j4.U1, inter 128-255) s0-15 → u130(j4.U2, inter 256-383) s0-15 → u131(j4.U3, inter 384-511) s0-15 | [1031,1058) | u64(j4.U0, out 0-255) s7-15 SPLIT slot=37 adds, no finish → u65(j4.U1, out 256-511) s0-15 → u66(j4.U2, out 512-767) s0-1 SPLIT slot=38 FINISHER |
| 39 | [2117,2172) | u135(j4.U7, inter 896-1023) s0-11 SPLIT slot=39 finisher=last arriver → u132(j4.U4, inter 512-639) s5-15 SPLIT slot=38 finisher=last arriver → u133(j4.U5, inter 640-767) s0-15 → u134(j4.U6, inter 768-895) s0-15 | [1058,1086) | u66(j4.U2, out 512-767) s2-15 SPLIT slot=38 adds, no finish → u67(j4.U3, out 768-1023) s0-13 SPLIT slot=39 FINISHER |
| 40 | [2172,2226) | u139(j4.U11, inter 1408-1535) s0-1 SPLIT slot=40 finisher=last arriver → u135(j4.U7, inter 896-1023) s12-15 SPLIT slot=39 finisher=last arriver → u136(j4.U8, inter 1024-1151) s0-15 → u137(j4.U9, inter 1152-1279) s0-15 → u138(j4.U10, inter 1280-1407) s0-15 | [1086,1113) | u67(j4.U3, out 768-1023) s14-15 SPLIT slot=39 adds, no finish → u68(j4.U4, out 1024-1279) s0-15 → u69(j4.U5, out 1280-1535) s0-8 SPLIT slot=40 FINISHER |
| 41 | [2226,2280) | u142(j4.U14, inter 1792-1919) s0-7 SPLIT slot=41 finisher=last arriver → u139(j4.U11, inter 1408-1535) s2-15 SPLIT slot=40 finisher=last arriver → u140(j4.U12, inter 1536-1663) s0-15 → u141(j4.U13, inter 1664-1791) s0-15 | [1113,1140) | u69(j4.U5, out 1280-1535) s9-15 SPLIT slot=40 adds, no finish → u70(j4.U6, out 1536-1791) s0-15 → u71(j4.U7, out 1792-2047) s0-3 SPLIT slot=41 FINISHER |
| 42 | [2280,2335) | u145(j4.U17, inter 2176-2303) s0-14 SPLIT slot=42 finisher=last arriver → u142(j4.U14, inter 1792-1919) s8-15 SPLIT slot=41 finisher=last arriver → u143(j4.U15, inter 1920-2047) s0-15 → u144(j4.U16, inter 2048-2175) s0-15 | [1140,1167) | u71(j4.U7, out 1792-2047) s4-15 SPLIT slot=41 adds, no finish → u72(j4.U8, out 2048-2303) s0-14 SPLIT slot=42 FINISHER |
| 43 | [2335,2389) | u149(j4.U21, inter 2688-2815) s0-4 SPLIT slot=43 finisher=last arriver → u145(j4.U17, inter 2176-2303) s15-15 SPLIT slot=42 finisher=last arriver → u146(j4.U18, inter 2304-2431) s0-15 → u147(j4.U19, inter 2432-2559) s0-15 → u148(j4.U20, inter 2560-2687) s0-15 | [1167,1194) | u72(j4.U8, out 2048-2303) s15-15 SPLIT slot=42 adds, no finish → u73(j4.U9, out 2304-2559) s0-15 → u74(j4.U10, out 2560-2815) s0-9 SPLIT slot=43 FINISHER |
| 44 | [2389,2443) | u152(j4.U24, inter 3072-3199) s0-10 SPLIT slot=44 finisher=last arriver → u149(j4.U21, inter 2688-2815) s5-15 SPLIT slot=43 finisher=last arriver → u150(j4.U22, inter 2816-2943) s0-15 → u151(j4.U23, inter 2944-3071) s0-15 | [1194,1221) | u74(j4.U10, out 2560-2815) s10-15 SPLIT slot=43 adds, no finish → u75(j4.U11, out 2816-3071) s0-15 → u76(j4.U12, out 3072-3327) s0-4 SPLIT slot=44 FINISHER |
| 45 | [2443,2497) | u156(j4.U28, inter 3584-3711) s0-0 SPLIT slot=45 finisher=last arriver → u152(j4.U24, inter 3072-3199) s11-15 SPLIT slot=44 finisher=last arriver → u153(j4.U25, inter 3200-3327) s0-15 → u154(j4.U26, inter 3328-3455) s0-15 → u155(j4.U27, inter 3456-3583) s0-15 | [1221,1248) | u76(j4.U12, out 3072-3327) s5-15 SPLIT slot=44 adds, no finish → u77(j4.U13, out 3328-3583) s0-15 |
| 46 | [2497,2552) | u159(j4.U31, inter 3968-4095) s0-7 SPLIT slot=46 finisher=last arriver → u156(j4.U28, inter 3584-3711) s1-15 SPLIT slot=45 finisher=last arriver → u157(j4.U29, inter 3712-3839) s0-15 → u158(j4.U30, inter 3840-3967) s0-15 | [1248,1276) | u78(j4.U14, out 3584-3839) s0-15 → u79(j4.U15, out 3840-4095) s0-11 SPLIT slot=46 FINISHER |
| 47 | [2552,2606) | u162(j5.U2, inter 256-383) s0-13 SPLIT slot=47 finisher=last arriver → u159(j4.U31, inter 3968-4095) s8-15 SPLIT slot=46 finisher=last arriver → u160(j5.U0, inter 0-127) s0-15 → u161(j5.U1, inter 128-255) s0-15 | [1276,1303) | u79(j4.U15, out 3840-4095) s12-15 SPLIT slot=46 adds, no finish → u80(j5.U0, out 0-255) s0-15 → u81(j5.U1, out 256-511) s0-6 SPLIT slot=47 FINISHER |
| 48 | [2606,2660) | u166(j5.U6, inter 768-895) s0-3 SPLIT slot=48 finisher=last arriver → u162(j5.U2, inter 256-383) s14-15 SPLIT slot=47 finisher=last arriver → u163(j5.U3, inter 384-511) s0-15 → u164(j5.U4, inter 512-639) s0-15 → u165(j5.U5, inter 640-767) s0-15 | [1303,1330) | u81(j5.U1, out 256-511) s7-15 SPLIT slot=47 adds, no finish → u82(j5.U2, out 512-767) s0-15 → u83(j5.U3, out 768-1023) s0-1 SPLIT slot=48 FINISHER |
| 49 | [2660,2715) | u169(j5.U9, inter 1152-1279) s0-10 SPLIT slot=49 finisher=last arriver → u166(j5.U6, inter 768-895) s4-15 SPLIT slot=48 finisher=last arriver → u167(j5.U7, inter 896-1023) s0-15 → u168(j5.U8, inter 1024-1151) s0-15 | [1330,1357) | u83(j5.U3, out 768-1023) s2-15 SPLIT slot=48 adds, no finish → u84(j5.U4, out 1024-1279) s0-12 SPLIT slot=49 FINISHER |
| 50 | [2715,2769) | u173(j5.U13, inter 1664-1791) s0-0 SPLIT slot=50 finisher=last arriver → u169(j5.U9, inter 1152-1279) s11-15 SPLIT slot=49 finisher=last arriver → u170(j5.U10, inter 1280-1407) s0-15 → u171(j5.U11, inter 1408-1535) s0-15 → u172(j5.U12, inter 1536-1663) s0-15 | [1357,1384) | u84(j5.U4, out 1024-1279) s13-15 SPLIT slot=49 adds, no finish → u85(j5.U5, out 1280-1535) s0-15 → u86(j5.U6, out 1536-1791) s0-7 SPLIT slot=50 FINISHER |
| 51 | [2769,2823) | u176(j5.U16, inter 2048-2175) s0-6 SPLIT slot=51 finisher=last arriver → u173(j5.U13, inter 1664-1791) s1-15 SPLIT slot=50 finisher=last arriver → u174(j5.U14, inter 1792-1919) s0-15 → u175(j5.U15, inter 1920-2047) s0-15 | [1384,1411) | u86(j5.U6, out 1536-1791) s8-15 SPLIT slot=50 adds, no finish → u87(j5.U7, out 1792-2047) s0-15 → u88(j5.U8, out 2048-2303) s0-2 SPLIT slot=51 FINISHER |
| 52 | [2823,2878) | u179(j5.U19, inter 2432-2559) s0-13 SPLIT slot=52 finisher=last arriver → u176(j5.U16, inter 2048-2175) s7-15 SPLIT slot=51 finisher=last arriver → u177(j5.U17, inter 2176-2303) s0-15 → u178(j5.U18, inter 2304-2431) s0-15 | [1411,1439) | u88(j5.U8, out 2048-2303) s3-15 SPLIT slot=51 adds, no finish → u89(j5.U9, out 2304-2559) s0-14 SPLIT slot=52 FINISHER |
| 53 | [2878,2932) | u183(j5.U23, inter 2944-3071) s0-3 SPLIT slot=53 finisher=last arriver → u179(j5.U19, inter 2432-2559) s14-15 SPLIT slot=52 finisher=last arriver → u180(j5.U20, inter 2560-2687) s0-15 → u181(j5.U21, inter 2688-2815) s0-15 → u182(j5.U22, inter 2816-2943) s0-15 | [1439,1466) | u89(j5.U9, out 2304-2559) s15-15 SPLIT slot=52 adds, no finish → u90(j5.U10, out 2560-2815) s0-15 → u91(j5.U11, out 2816-3071) s0-9 SPLIT slot=53 FINISHER |
| 54 | [2932,2986) | u186(j5.U26, inter 3328-3455) s0-9 SPLIT slot=54 finisher=last arriver → u183(j5.U23, inter 2944-3071) s4-15 SPLIT slot=53 finisher=last arriver → u184(j5.U24, inter 3072-3199) s0-15 → u185(j5.U25, inter 3200-3327) s0-15 | [1466,1493) | u91(j5.U11, out 2816-3071) s10-15 SPLIT slot=53 adds, no finish → u92(j5.U12, out 3072-3327) s0-15 → u93(j5.U13, out 3328-3583) s0-4 SPLIT slot=54 FINISHER |
| 55 | [2986,3040) | u186(j5.U26, inter 3328-3455) s10-15 SPLIT slot=54 finisher=last arriver → u187(j5.U27, inter 3456-3583) s0-15 → u188(j5.U28, inter 3584-3711) s0-15 → u189(j5.U29, inter 3712-3839) s0-15 | [1493,1520) | u93(j5.U13, out 3328-3583) s5-15 SPLIT slot=54 adds, no finish → u94(j5.U14, out 3584-3839) s0-15 |
| 56 | [3040,3095) | u193(j6.U1, inter 128-255) s0-6 SPLIT slot=56 finisher=last arriver → u190(j5.U30, inter 3840-3967) s0-15 → u191(j5.U31, inter 3968-4095) s0-15 → u192(j6.U0, inter 0-127) s0-15 | [1520,1547) | u95(j5.U15, out 3840-4095) s0-15 → u96(j6.U0, out 0-255) s0-10 SPLIT slot=56 FINISHER |
| 57 | [3095,3149) | u196(j6.U4, inter 512-639) s0-12 SPLIT slot=57 finisher=last arriver → u193(j6.U1, inter 128-255) s7-15 SPLIT slot=56 finisher=last arriver → u194(j6.U2, inter 256-383) s0-15 → u195(j6.U3, inter 384-511) s0-15 | [1547,1574) | u96(j6.U0, out 0-255) s11-15 SPLIT slot=56 adds, no finish → u97(j6.U1, out 256-511) s0-15 → u98(j6.U2, out 512-767) s0-5 SPLIT slot=57 FINISHER |
| 58 | [3149,3203) | u200(j6.U8, inter 1024-1151) s0-2 SPLIT slot=58 finisher=last arriver → u196(j6.U4, inter 512-639) s13-15 SPLIT slot=57 finisher=last arriver → u197(j6.U5, inter 640-767) s0-15 → u198(j6.U6, inter 768-895) s0-15 → u199(j6.U7, inter 896-1023) s0-15 | [1574,1601) | u98(j6.U2, out 512-767) s6-15 SPLIT slot=57 adds, no finish → u99(j6.U3, out 768-1023) s0-15 → u100(j6.U4, out 1024-1279) s0-0 SPLIT slot=58 FINISHER |
| 59 | [3203,3258) | u203(j6.U11, inter 1408-1535) s0-9 SPLIT slot=59 finisher=last arriver → u200(j6.U8, inter 1024-1151) s3-15 SPLIT slot=58 finisher=last arriver → u201(j6.U9, inter 1152-1279) s0-15 → u202(j6.U10, inter 1280-1407) s0-15 | [1601,1629) | u100(j6.U4, out 1024-1279) s1-15 SPLIT slot=58 adds, no finish → u101(j6.U5, out 1280-1535) s0-12 SPLIT slot=59 FINISHER |
| 60 | [3258,3312) | u203(j6.U11, inter 1408-1535) s10-15 SPLIT slot=59 finisher=last arriver → u204(j6.U12, inter 1536-1663) s0-15 → u205(j6.U13, inter 1664-1791) s0-15 → u206(j6.U14, inter 1792-1919) s0-15 | [1629,1656) | u101(j6.U5, out 1280-1535) s13-15 SPLIT slot=59 adds, no finish → u102(j6.U6, out 1536-1791) s0-15 → u103(j6.U7, out 1792-2047) s0-7 SPLIT slot=60 FINISHER |
| 61 | [3312,3366) | u210(j6.U18, inter 2304-2431) s0-5 SPLIT slot=61 finisher=last arriver → u207(j6.U15, inter 1920-2047) s0-15 → u208(j6.U16, inter 2048-2175) s0-15 → u209(j6.U17, inter 2176-2303) s0-15 | [1656,1683) | u103(j6.U7, out 1792-2047) s8-15 SPLIT slot=60 adds, no finish → u104(j6.U8, out 2048-2303) s0-15 → u105(j6.U9, out 2304-2559) s0-2 SPLIT slot=61 FINISHER |
| 62 | [3366,3421) | u213(j6.U21, inter 2688-2815) s0-12 SPLIT slot=62 finisher=last arriver → u210(j6.U18, inter 2304-2431) s6-15 SPLIT slot=61 finisher=last arriver → u211(j6.U19, inter 2432-2559) s0-15 → u212(j6.U20, inter 2560-2687) s0-15 | [1683,1710) | u105(j6.U9, out 2304-2559) s3-15 SPLIT slot=61 adds, no finish → u106(j6.U10, out 2560-2815) s0-13 SPLIT slot=62 FINISHER |
| 63 | [3421,3475) | u217(j6.U25, inter 3200-3327) s0-2 SPLIT slot=63 finisher=last arriver → u213(j6.U21, inter 2688-2815) s13-15 SPLIT slot=62 finisher=last arriver → u214(j6.U22, inter 2816-2943) s0-15 → u215(j6.U23, inter 2944-3071) s0-15 → u216(j6.U24, inter 3072-3199) s0-15 | [1710,1737) | u106(j6.U10, out 2560-2815) s14-15 SPLIT slot=62 adds, no finish → u107(j6.U11, out 2816-3071) s0-15 → u108(j6.U12, out 3072-3327) s0-8 SPLIT slot=63 FINISHER |
| 64 | [3475,3529) | u220(j6.U28, inter 3584-3711) s0-8 SPLIT slot=64 finisher=last arriver → u217(j6.U25, inter 3200-3327) s3-15 SPLIT slot=63 finisher=last arriver → u218(j6.U26, inter 3328-3455) s0-15 → u219(j6.U27, inter 3456-3583) s0-15 | [1737,1764) | u108(j6.U12, out 3072-3327) s9-15 SPLIT slot=63 adds, no finish → u109(j6.U13, out 3328-3583) s0-15 → u110(j6.U14, out 3584-3839) s0-3 SPLIT slot=64 FINISHER |
| 65 | [3529,3584) | u220(j6.U28, inter 3584-3711) s9-15 SPLIT slot=64 finisher=last arriver → u221(j6.U29, inter 3712-3839) s0-15 → u222(j6.U30, inter 3840-3967) s0-15 → u223(j6.U31, inter 3968-4095) s0-15 | [1764,1792) | u110(j6.U14, out 3584-3839) s4-15 SPLIT slot=64 adds, no finish → u111(j6.U15, out 3840-4095) s0-15 |
| 66 | [3584,3638) | u227(j7.U3, inter 384-511) s0-5 SPLIT slot=66 finisher=last arriver → u224(j7.U0, inter 0-127) s0-15 → u225(j7.U1, inter 128-255) s0-15 → u226(j7.U2, inter 256-383) s0-15 | [1792,1819) | u112(j7.U0, out 0-255) s0-15 → u113(j7.U1, out 256-511) s0-10 SPLIT slot=66 FINISHER |
| 67 | [3638,3692) | u230(j7.U6, inter 768-895) s0-11 SPLIT slot=67 finisher=last arriver → u227(j7.U3, inter 384-511) s6-15 SPLIT slot=66 finisher=last arriver → u228(j7.U4, inter 512-639) s0-15 → u229(j7.U5, inter 640-767) s0-15 | [1819,1846) | u113(j7.U1, out 256-511) s11-15 SPLIT slot=66 adds, no finish → u114(j7.U2, out 512-767) s0-15 → u115(j7.U3, out 768-1023) s0-5 SPLIT slot=67 FINISHER |
| 68 | [3692,3746) | u234(j7.U10, inter 1280-1407) s0-1 SPLIT slot=68 finisher=last arriver → u230(j7.U6, inter 768-895) s12-15 SPLIT slot=67 finisher=last arriver → u231(j7.U7, inter 896-1023) s0-15 → u232(j7.U8, inter 1024-1151) s0-15 → u233(j7.U9, inter 1152-1279) s0-15 | [1846,1873) | u115(j7.U3, out 768-1023) s6-15 SPLIT slot=67 adds, no finish → u116(j7.U4, out 1024-1279) s0-15 → u117(j7.U5, out 1280-1535) s0-0 SPLIT slot=68 FINISHER |
| 69 | [3746,3801) | u237(j7.U13, inter 1664-1791) s0-8 SPLIT slot=69 finisher=last arriver → u234(j7.U10, inter 1280-1407) s2-15 SPLIT slot=68 finisher=last arriver → u235(j7.U11, inter 1408-1535) s0-15 → u236(j7.U12, inter 1536-1663) s0-15 | [1873,1900) | u117(j7.U5, out 1280-1535) s1-15 SPLIT slot=68 adds, no finish → u118(j7.U6, out 1536-1791) s0-11 SPLIT slot=69 FINISHER |
| 70 | [3801,3855) | u240(j7.U16, inter 2048-2175) s0-14 SPLIT slot=70 finisher=last arriver → u237(j7.U13, inter 1664-1791) s9-15 SPLIT slot=69 finisher=last arriver → u238(j7.U14, inter 1792-1919) s0-15 → u239(j7.U15, inter 1920-2047) s0-15 | [1900,1927) | u118(j7.U6, out 1536-1791) s12-15 SPLIT slot=69 adds, no finish → u119(j7.U7, out 1792-2047) s0-15 → u120(j7.U8, out 2048-2303) s0-6 SPLIT slot=70 FINISHER |
| 71 | [3855,3909) | u244(j7.U20, inter 2560-2687) s0-4 SPLIT slot=71 finisher=last arriver → u240(j7.U16, inter 2048-2175) s15-15 SPLIT slot=70 finisher=last arriver → u241(j7.U17, inter 2176-2303) s0-15 → u242(j7.U18, inter 2304-2431) s0-15 → u243(j7.U19, inter 2432-2559) s0-15 | [1927,1954) | u120(j7.U8, out 2048-2303) s7-15 SPLIT slot=70 adds, no finish → u121(j7.U9, out 2304-2559) s0-15 → u122(j7.U10, out 2560-2815) s0-1 SPLIT slot=71 FINISHER |
| 72 | [3909,3964) | u247(j7.U23, inter 2944-3071) s0-11 SPLIT slot=72 finisher=last arriver → u244(j7.U20, inter 2560-2687) s5-15 SPLIT slot=71 finisher=last arriver → u245(j7.U21, inter 2688-2815) s0-15 → u246(j7.U22, inter 2816-2943) s0-15 | [1954,1982) | u122(j7.U10, out 2560-2815) s2-15 SPLIT slot=71 adds, no finish → u123(j7.U11, out 2816-3071) s0-13 SPLIT slot=72 FINISHER |
| 73 | [3964,4018) | u251(j7.U27, inter 3456-3583) s0-1 SPLIT slot=73 finisher=last arriver → u247(j7.U23, inter 2944-3071) s12-15 SPLIT slot=72 finisher=last arriver → u248(j7.U24, inter 3072-3199) s0-15 → u249(j7.U25, inter 3200-3327) s0-15 → u250(j7.U26, inter 3328-3455) s0-15 | [1982,2009) | u123(j7.U11, out 2816-3071) s14-15 SPLIT slot=72 adds, no finish → u124(j7.U12, out 3072-3327) s0-15 → u125(j7.U13, out 3328-3583) s0-8 SPLIT slot=73 FINISHER |
| 74 | [4018,4072) | u254(j7.U30, inter 3840-3967) s0-7 SPLIT slot=74 finisher=last arriver → u251(j7.U27, inter 3456-3583) s2-15 SPLIT slot=73 finisher=last arriver → u252(j7.U28, inter 3584-3711) s0-15 → u253(j7.U29, inter 3712-3839) s0-15 | [2009,2036) | u125(j7.U13, out 3328-3583) s9-15 SPLIT slot=73 adds, no finish → u126(j7.U14, out 3584-3839) s0-15 → u127(j7.U15, out 3840-4095) s0-3 SPLIT slot=74 FINISHER |
| 75 | [4072,4127) | u257(j8.U1, inter 128-255) s0-14 SPLIT slot=75 finisher=last arriver → u254(j7.U30, inter 3840-3967) s8-15 SPLIT slot=74 finisher=last arriver → u255(j7.U31, inter 3968-4095) s0-15 → u256(j8.U0, inter 0-127) s0-15 | [2036,2063) | u127(j7.U15, out 3840-4095) s4-15 SPLIT slot=74 adds, no finish → u128(j8.U0, out 0-255) s0-14 SPLIT slot=75 FINISHER |
| 76 | [4127,4181) | u261(j8.U5, inter 640-767) s0-4 SPLIT slot=76 finisher=last arriver → u257(j8.U1, inter 128-255) s15-15 SPLIT slot=75 finisher=last arriver → u258(j8.U2, inter 256-383) s0-15 → u259(j8.U3, inter 384-511) s0-15 → u260(j8.U4, inter 512-639) s0-15 | [2063,2090) | u128(j8.U0, out 0-255) s15-15 SPLIT slot=75 adds, no finish → u129(j8.U1, out 256-511) s0-15 → u130(j8.U2, out 512-767) s0-9 SPLIT slot=76 FINISHER |
| 77 | [4181,4235) | u264(j8.U8, inter 1024-1151) s0-10 SPLIT slot=77 finisher=last arriver → u261(j8.U5, inter 640-767) s5-15 SPLIT slot=76 finisher=last arriver → u262(j8.U6, inter 768-895) s0-15 → u263(j8.U7, inter 896-1023) s0-15 | [2090,2117) | u130(j8.U2, out 512-767) s10-15 SPLIT slot=76 adds, no finish → u131(j8.U3, out 768-1023) s0-15 → u132(j8.U4, out 1024-1279) s0-4 SPLIT slot=77 FINISHER |
| 78 | [4235,4289) | u268(j8.U12, inter 1536-1663) s0-0 SPLIT slot=78 finisher=last arriver → u264(j8.U8, inter 1024-1151) s11-15 SPLIT slot=77 finisher=last arriver → u265(j8.U9, inter 1152-1279) s0-15 → u266(j8.U10, inter 1280-1407) s0-15 → u267(j8.U11, inter 1408-1535) s0-15 | [2117,2144) | u132(j8.U4, out 1024-1279) s5-15 SPLIT slot=77 adds, no finish → u133(j8.U5, out 1280-1535) s0-15 |
| 79 | [4289,4344) | u271(j8.U15, inter 1920-2047) s0-7 SPLIT slot=79 finisher=last arriver → u268(j8.U12, inter 1536-1663) s1-15 SPLIT slot=78 finisher=last arriver → u269(j8.U13, inter 1664-1791) s0-15 → u270(j8.U14, inter 1792-1919) s0-15 | [2144,2172) | u134(j8.U6, out 1536-1791) s0-15 → u135(j8.U7, out 1792-2047) s0-11 SPLIT slot=79 FINISHER |
| 80 | [4344,4398) | u274(j8.U18, inter 2304-2431) s0-13 SPLIT slot=80 finisher=last arriver → u271(j8.U15, inter 1920-2047) s8-15 SPLIT slot=79 finisher=last arriver → u272(j8.U16, inter 2048-2175) s0-15 → u273(j8.U17, inter 2176-2303) s0-15 | [2172,2199) | u135(j8.U7, out 1792-2047) s12-15 SPLIT slot=79 adds, no finish → u136(j8.U8, out 2048-2303) s0-15 → u137(j8.U9, out 2304-2559) s0-6 SPLIT slot=80 FINISHER |
| 81 | [4398,4452) | u278(j8.U22, inter 2816-2943) s0-3 SPLIT slot=81 finisher=last arriver → u274(j8.U18, inter 2304-2431) s14-15 SPLIT slot=80 finisher=last arriver → u275(j8.U19, inter 2432-2559) s0-15 → u276(j8.U20, inter 2560-2687) s0-15 → u277(j8.U21, inter 2688-2815) s0-15 | [2199,2226) | u137(j8.U9, out 2304-2559) s7-15 SPLIT slot=80 adds, no finish → u138(j8.U10, out 2560-2815) s0-15 → u139(j8.U11, out 2816-3071) s0-1 SPLIT slot=81 FINISHER |
| 82 | [4452,4507) | u281(j8.U25, inter 3200-3327) s0-10 SPLIT slot=82 finisher=last arriver → u278(j8.U22, inter 2816-2943) s4-15 SPLIT slot=81 finisher=last arriver → u279(j8.U23, inter 2944-3071) s0-15 → u280(j8.U24, inter 3072-3199) s0-15 | [2226,2253) | u139(j8.U11, out 2816-3071) s2-15 SPLIT slot=81 adds, no finish → u140(j8.U12, out 3072-3327) s0-12 SPLIT slot=82 FINISHER |
| 83 | [4507,4561) | u285(j8.U29, inter 3712-3839) s0-0 SPLIT slot=83 finisher=last arriver → u281(j8.U25, inter 3200-3327) s11-15 SPLIT slot=82 finisher=last arriver → u282(j8.U26, inter 3328-3455) s0-15 → u283(j8.U27, inter 3456-3583) s0-15 → u284(j8.U28, inter 3584-3711) s0-15 | [2253,2280) | u140(j8.U12, out 3072-3327) s13-15 SPLIT slot=82 adds, no finish → u141(j8.U13, out 3328-3583) s0-15 → u142(j8.U14, out 3584-3839) s0-7 SPLIT slot=83 FINISHER |
| 84 | [4561,4615) | u288(j9.U0, inter 0-127) s0-6 SPLIT slot=84 finisher=last arriver → u285(j8.U29, inter 3712-3839) s1-15 SPLIT slot=83 finisher=last arriver → u286(j8.U30, inter 3840-3967) s0-15 → u287(j8.U31, inter 3968-4095) s0-15 | [2280,2307) | u142(j8.U14, out 3584-3839) s8-15 SPLIT slot=83 adds, no finish → u143(j8.U15, out 3840-4095) s0-15 → u144(j9.U0, out 0-255) s0-2 SPLIT slot=84 FINISHER |
| 85 | [4615,4670) | u291(j9.U3, inter 384-511) s0-13 SPLIT slot=85 finisher=last arriver → u288(j9.U0, inter 0-127) s7-15 SPLIT slot=84 finisher=last arriver → u289(j9.U1, inter 128-255) s0-15 → u290(j9.U2, inter 256-383) s0-15 | [2307,2335) | u144(j9.U0, out 0-255) s3-15 SPLIT slot=84 adds, no finish → u145(j9.U1, out 256-511) s0-14 SPLIT slot=85 FINISHER |
| 86 | [4670,4724) | u295(j9.U7, inter 896-1023) s0-3 SPLIT slot=86 finisher=last arriver → u291(j9.U3, inter 384-511) s14-15 SPLIT slot=85 finisher=last arriver → u292(j9.U4, inter 512-639) s0-15 → u293(j9.U5, inter 640-767) s0-15 → u294(j9.U6, inter 768-895) s0-15 | [2335,2362) | u145(j9.U1, out 256-511) s15-15 SPLIT slot=85 adds, no finish → u146(j9.U2, out 512-767) s0-15 → u147(j9.U3, out 768-1023) s0-9 SPLIT slot=86 FINISHER |
| 87 | [4724,4778) | u298(j9.U10, inter 1280-1407) s0-9 SPLIT slot=87 finisher=last arriver → u295(j9.U7, inter 896-1023) s4-15 SPLIT slot=86 finisher=last arriver → u296(j9.U8, inter 1024-1151) s0-15 → u297(j9.U9, inter 1152-1279) s0-15 | [2362,2389) | u147(j9.U3, out 768-1023) s10-15 SPLIT slot=86 adds, no finish → u148(j9.U4, out 1024-1279) s0-15 → u149(j9.U5, out 1280-1535) s0-4 SPLIT slot=87 FINISHER |
| 88 | [4778,4832) | u298(j9.U10, inter 1280-1407) s10-15 SPLIT slot=87 finisher=last arriver → u299(j9.U11, inter 1408-1535) s0-15 → u300(j9.U12, inter 1536-1663) s0-15 → u301(j9.U13, inter 1664-1791) s0-15 | [2389,2416) | u149(j9.U5, out 1280-1535) s5-15 SPLIT slot=87 adds, no finish → u150(j9.U6, out 1536-1791) s0-15 |
| 89 | [4832,4887) | u305(j9.U17, inter 2176-2303) s0-6 SPLIT slot=89 finisher=last arriver → u302(j9.U14, inter 1792-1919) s0-15 → u303(j9.U15, inter 1920-2047) s0-15 → u304(j9.U16, inter 2048-2175) s0-15 | [2416,2443) | u151(j9.U7, out 1792-2047) s0-15 → u152(j9.U8, out 2048-2303) s0-10 SPLIT slot=89 FINISHER |
| 90 | [4887,4941) | u308(j9.U20, inter 2560-2687) s0-12 SPLIT slot=90 finisher=last arriver → u305(j9.U17, inter 2176-2303) s7-15 SPLIT slot=89 finisher=last arriver → u306(j9.U18, inter 2304-2431) s0-15 → u307(j9.U19, inter 2432-2559) s0-15 | [2443,2470) | u152(j9.U8, out 2048-2303) s11-15 SPLIT slot=89 adds, no finish → u153(j9.U9, out 2304-2559) s0-15 → u154(j9.U10, out 2560-2815) s0-5 SPLIT slot=90 FINISHER |
| 91 | [4941,4995) | u312(j9.U24, inter 3072-3199) s0-2 SPLIT slot=91 finisher=last arriver → u308(j9.U20, inter 2560-2687) s13-15 SPLIT slot=90 finisher=last arriver → u309(j9.U21, inter 2688-2815) s0-15 → u310(j9.U22, inter 2816-2943) s0-15 → u311(j9.U23, inter 2944-3071) s0-15 | [2470,2497) | u154(j9.U10, out 2560-2815) s6-15 SPLIT slot=90 adds, no finish → u155(j9.U11, out 2816-3071) s0-15 → u156(j9.U12, out 3072-3327) s0-0 SPLIT slot=91 FINISHER |
| 92 | [4995,5050) | u315(j9.U27, inter 3456-3583) s0-9 SPLIT slot=92 finisher=last arriver → u312(j9.U24, inter 3072-3199) s3-15 SPLIT slot=91 finisher=last arriver → u313(j9.U25, inter 3200-3327) s0-15 → u314(j9.U26, inter 3328-3455) s0-15 | [2497,2525) | u156(j9.U12, out 3072-3327) s1-15 SPLIT slot=91 adds, no finish → u157(j9.U13, out 3328-3583) s0-12 SPLIT slot=92 FINISHER |
| 93 | [5050,5104) | u315(j9.U27, inter 3456-3583) s10-15 SPLIT slot=92 finisher=last arriver → u316(j9.U28, inter 3584-3711) s0-15 → u317(j9.U29, inter 3712-3839) s0-15 → u318(j9.U30, inter 3840-3967) s0-15 | [2525,2552) | u157(j9.U13, out 3328-3583) s13-15 SPLIT slot=92 adds, no finish → u158(j9.U14, out 3584-3839) s0-15 → u159(j9.U15, out 3840-4095) s0-7 SPLIT slot=93 FINISHER |
| 94 | [5104,5158) | u322(j10.U2, inter 256-383) s0-5 SPLIT slot=94 finisher=last arriver → u319(j9.U31, inter 3968-4095) s0-15 → u320(j10.U0, inter 0-127) s0-15 → u321(j10.U1, inter 128-255) s0-15 | [2552,2579) | u159(j9.U15, out 3840-4095) s8-15 SPLIT slot=93 adds, no finish → u160(j10.U0, out 0-255) s0-15 → u161(j10.U1, out 256-511) s0-2 SPLIT slot=94 FINISHER |
| 95 | [5158,5213) | u325(j10.U5, inter 640-767) s0-12 SPLIT slot=95 finisher=last arriver → u322(j10.U2, inter 256-383) s6-15 SPLIT slot=94 finisher=last arriver → u323(j10.U3, inter 384-511) s0-15 → u324(j10.U4, inter 512-639) s0-15 | [2579,2606) | u161(j10.U1, out 256-511) s3-15 SPLIT slot=94 adds, no finish → u162(j10.U2, out 512-767) s0-13 SPLIT slot=95 FINISHER |
| 96 | [5213,5267) | u329(j10.U9, inter 1152-1279) s0-2 SPLIT slot=96 finisher=last arriver → u325(j10.U5, inter 640-767) s13-15 SPLIT slot=95 finisher=last arriver → u326(j10.U6, inter 768-895) s0-15 → u327(j10.U7, inter 896-1023) s0-15 → u328(j10.U8, inter 1024-1151) s0-15 | [2606,2633) | u162(j10.U2, out 512-767) s14-15 SPLIT slot=95 adds, no finish → u163(j10.U3, out 768-1023) s0-15 → u164(j10.U4, out 1024-1279) s0-8 SPLIT slot=96 FINISHER |
| 97 | [5267,5321) | u332(j10.U12, inter 1536-1663) s0-8 SPLIT slot=97 finisher=last arriver → u329(j10.U9, inter 1152-1279) s3-15 SPLIT slot=96 finisher=last arriver → u330(j10.U10, inter 1280-1407) s0-15 → u331(j10.U11, inter 1408-1535) s0-15 | [2633,2660) | u164(j10.U4, out 1024-1279) s9-15 SPLIT slot=96 adds, no finish → u165(j10.U5, out 1280-1535) s0-15 → u166(j10.U6, out 1536-1791) s0-3 SPLIT slot=97 FINISHER |
| 98 | [5321,5376) | u332(j10.U12, inter 1536-1663) s9-15 SPLIT slot=97 finisher=last arriver → u333(j10.U13, inter 1664-1791) s0-15 → u334(j10.U14, inter 1792-1919) s0-15 → u335(j10.U15, inter 1920-2047) s0-15 | [2660,2688) | u166(j10.U6, out 1536-1791) s4-15 SPLIT slot=97 adds, no finish → u167(j10.U7, out 1792-2047) s0-15 |
| 99 | [5376,5430) | u339(j10.U19, inter 2432-2559) s0-5 SPLIT slot=99 finisher=last arriver → u336(j10.U16, inter 2048-2175) s0-15 → u337(j10.U17, inter 2176-2303) s0-15 → u338(j10.U18, inter 2304-2431) s0-15 | [2688,2715) | u168(j10.U8, out 2048-2303) s0-15 → u169(j10.U9, out 2304-2559) s0-10 SPLIT slot=99 FINISHER |
| 100 | [5430,5484) | u342(j10.U22, inter 2816-2943) s0-11 SPLIT slot=100 finisher=last arriver → u339(j10.U19, inter 2432-2559) s6-15 SPLIT slot=99 finisher=last arriver → u340(j10.U20, inter 2560-2687) s0-15 → u341(j10.U21, inter 2688-2815) s0-15 | [2715,2742) | u169(j10.U9, out 2304-2559) s11-15 SPLIT slot=99 adds, no finish → u170(j10.U10, out 2560-2815) s0-15 → u171(j10.U11, out 2816-3071) s0-5 SPLIT slot=100 FINISHER |
| 101 | [5484,5538) | u346(j10.U26, inter 3328-3455) s0-1 SPLIT slot=101 finisher=last arriver → u342(j10.U22, inter 2816-2943) s12-15 SPLIT slot=100 finisher=last arriver → u343(j10.U23, inter 2944-3071) s0-15 → u344(j10.U24, inter 3072-3199) s0-15 → u345(j10.U25, inter 3200-3327) s0-15 | [2742,2769) | u171(j10.U11, out 2816-3071) s6-15 SPLIT slot=100 adds, no finish → u172(j10.U12, out 3072-3327) s0-15 → u173(j10.U13, out 3328-3583) s0-0 SPLIT slot=101 FINISHER |
| 102 | [5538,5593) | u349(j10.U29, inter 3712-3839) s0-8 SPLIT slot=102 finisher=last arriver → u346(j10.U26, inter 3328-3455) s2-15 SPLIT slot=101 finisher=last arriver → u347(j10.U27, inter 3456-3583) s0-15 → u348(j10.U28, inter 3584-3711) s0-15 | [2769,2796) | u173(j10.U13, out 3328-3583) s1-15 SPLIT slot=101 adds, no finish → u174(j10.U14, out 3584-3839) s0-11 SPLIT slot=102 FINISHER |
| 103 | [5593,5647) | u352(j11.U0, inter 0-127) s0-14 SPLIT slot=103 finisher=last arriver → u349(j10.U29, inter 3712-3839) s9-15 SPLIT slot=102 finisher=last arriver → u350(j10.U30, inter 3840-3967) s0-15 → u351(j10.U31, inter 3968-4095) s0-15 | [2796,2823) | u174(j10.U14, out 3584-3839) s12-15 SPLIT slot=102 adds, no finish → u175(j10.U15, out 3840-4095) s0-15 → u176(j11.U0, out 0-255) s0-6 SPLIT slot=103 FINISHER |
| 104 | [5647,5701) | u356(j11.U4, inter 512-639) s0-4 SPLIT slot=104 finisher=last arriver → u352(j11.U0, inter 0-127) s15-15 SPLIT slot=103 finisher=last arriver → u353(j11.U1, inter 128-255) s0-15 → u354(j11.U2, inter 256-383) s0-15 → u355(j11.U3, inter 384-511) s0-15 | [2823,2850) | u176(j11.U0, out 0-255) s7-15 SPLIT slot=103 adds, no finish → u177(j11.U1, out 256-511) s0-15 → u178(j11.U2, out 512-767) s0-1 SPLIT slot=104 FINISHER |
| 105 | [5701,5756) | u359(j11.U7, inter 896-1023) s0-11 SPLIT slot=105 finisher=last arriver → u356(j11.U4, inter 512-639) s5-15 SPLIT slot=104 finisher=last arriver → u357(j11.U5, inter 640-767) s0-15 → u358(j11.U6, inter 768-895) s0-15 | [2850,2878) | u178(j11.U2, out 512-767) s2-15 SPLIT slot=104 adds, no finish → u179(j11.U3, out 768-1023) s0-13 SPLIT slot=105 FINISHER |
| 106 | [5756,5810) | u363(j11.U11, inter 1408-1535) s0-1 SPLIT slot=106 finisher=last arriver → u359(j11.U7, inter 896-1023) s12-15 SPLIT slot=105 finisher=last arriver → u360(j11.U8, inter 1024-1151) s0-15 → u361(j11.U9, inter 1152-1279) s0-15 → u362(j11.U10, inter 1280-1407) s0-15 | [2878,2905) | u179(j11.U3, out 768-1023) s14-15 SPLIT slot=105 adds, no finish → u180(j11.U4, out 1024-1279) s0-15 → u181(j11.U5, out 1280-1535) s0-8 SPLIT slot=106 FINISHER |
| 107 | [5810,5864) | u366(j11.U14, inter 1792-1919) s0-7 SPLIT slot=107 finisher=last arriver → u363(j11.U11, inter 1408-1535) s2-15 SPLIT slot=106 finisher=last arriver → u364(j11.U12, inter 1536-1663) s0-15 → u365(j11.U13, inter 1664-1791) s0-15 | [2905,2932) | u181(j11.U5, out 1280-1535) s9-15 SPLIT slot=106 adds, no finish → u182(j11.U6, out 1536-1791) s0-15 → u183(j11.U7, out 1792-2047) s0-3 SPLIT slot=107 FINISHER |
| 108 | [5864,5919) | u369(j11.U17, inter 2176-2303) s0-14 SPLIT slot=108 finisher=last arriver → u366(j11.U14, inter 1792-1919) s8-15 SPLIT slot=107 finisher=last arriver → u367(j11.U15, inter 1920-2047) s0-15 → u368(j11.U16, inter 2048-2175) s0-15 | [2932,2959) | u183(j11.U7, out 1792-2047) s4-15 SPLIT slot=107 adds, no finish → u184(j11.U8, out 2048-2303) s0-14 SPLIT slot=108 FINISHER |
| 109 | [5919,5973) | u373(j11.U21, inter 2688-2815) s0-4 SPLIT slot=109 finisher=last arriver → u369(j11.U17, inter 2176-2303) s15-15 SPLIT slot=108 finisher=last arriver → u370(j11.U18, inter 2304-2431) s0-15 → u371(j11.U19, inter 2432-2559) s0-15 → u372(j11.U20, inter 2560-2687) s0-15 | [2959,2986) | u184(j11.U8, out 2048-2303) s15-15 SPLIT slot=108 adds, no finish → u185(j11.U9, out 2304-2559) s0-15 → u186(j11.U10, out 2560-2815) s0-9 SPLIT slot=109 FINISHER |
| 110 | [5973,6027) | u376(j11.U24, inter 3072-3199) s0-10 SPLIT slot=110 finisher=last arriver → u373(j11.U21, inter 2688-2815) s5-15 SPLIT slot=109 finisher=last arriver → u374(j11.U22, inter 2816-2943) s0-15 → u375(j11.U23, inter 2944-3071) s0-15 | [2986,3013) | u186(j11.U10, out 2560-2815) s10-15 SPLIT slot=109 adds, no finish → u187(j11.U11, out 2816-3071) s0-15 → u188(j11.U12, out 3072-3327) s0-4 SPLIT slot=110 FINISHER |
| 111 | [6027,6081) | u380(j11.U28, inter 3584-3711) s0-0 SPLIT slot=111 finisher=last arriver → u376(j11.U24, inter 3072-3199) s11-15 SPLIT slot=110 finisher=last arriver → u377(j11.U25, inter 3200-3327) s0-15 → u378(j11.U26, inter 3328-3455) s0-15 → u379(j11.U27, inter 3456-3583) s0-15 | [3013,3040) | u188(j11.U12, out 3072-3327) s5-15 SPLIT slot=110 adds, no finish → u189(j11.U13, out 3328-3583) s0-15 |
| 112 | [6081,6136) | u383(j11.U31, inter 3968-4095) s0-7 SPLIT slot=112 finisher=last arriver → u380(j11.U28, inter 3584-3711) s1-15 SPLIT slot=111 finisher=last arriver → u381(j11.U29, inter 3712-3839) s0-15 → u382(j11.U30, inter 3840-3967) s0-15 | [3040,3068) | u190(j11.U14, out 3584-3839) s0-15 → u191(j11.U15, out 3840-4095) s0-11 SPLIT slot=112 FINISHER |
| 113 | [6136,6190) | u386(j12.U2, inter 256-383) s0-13 SPLIT slot=113 finisher=last arriver → u383(j11.U31, inter 3968-4095) s8-15 SPLIT slot=112 finisher=last arriver → u384(j12.U0, inter 0-127) s0-15 → u385(j12.U1, inter 128-255) s0-15 | [3068,3095) | u191(j11.U15, out 3840-4095) s12-15 SPLIT slot=112 adds, no finish → u192(j12.U0, out 0-255) s0-15 → u193(j12.U1, out 256-511) s0-6 SPLIT slot=113 FINISHER |
| 114 | [6190,6244) | u390(j12.U6, inter 768-895) s0-3 SPLIT slot=114 finisher=last arriver → u386(j12.U2, inter 256-383) s14-15 SPLIT slot=113 finisher=last arriver → u387(j12.U3, inter 384-511) s0-15 → u388(j12.U4, inter 512-639) s0-15 → u389(j12.U5, inter 640-767) s0-15 | [3095,3122) | u193(j12.U1, out 256-511) s7-15 SPLIT slot=113 adds, no finish → u194(j12.U2, out 512-767) s0-15 → u195(j12.U3, out 768-1023) s0-1 SPLIT slot=114 FINISHER |
| 115 | [6244,6299) | u393(j12.U9, inter 1152-1279) s0-10 SPLIT slot=115 finisher=last arriver → u390(j12.U6, inter 768-895) s4-15 SPLIT slot=114 finisher=last arriver → u391(j12.U7, inter 896-1023) s0-15 → u392(j12.U8, inter 1024-1151) s0-15 | [3122,3149) | u195(j12.U3, out 768-1023) s2-15 SPLIT slot=114 adds, no finish → u196(j12.U4, out 1024-1279) s0-12 SPLIT slot=115 FINISHER |
| 116 | [6299,6353) | u397(j12.U13, inter 1664-1791) s0-0 SPLIT slot=116 finisher=last arriver → u393(j12.U9, inter 1152-1279) s11-15 SPLIT slot=115 finisher=last arriver → u394(j12.U10, inter 1280-1407) s0-15 → u395(j12.U11, inter 1408-1535) s0-15 → u396(j12.U12, inter 1536-1663) s0-15 | [3149,3176) | u196(j12.U4, out 1024-1279) s13-15 SPLIT slot=115 adds, no finish → u197(j12.U5, out 1280-1535) s0-15 → u198(j12.U6, out 1536-1791) s0-7 SPLIT slot=116 FINISHER |
| 117 | [6353,6407) | u400(j12.U16, inter 2048-2175) s0-6 SPLIT slot=117 finisher=last arriver → u397(j12.U13, inter 1664-1791) s1-15 SPLIT slot=116 finisher=last arriver → u398(j12.U14, inter 1792-1919) s0-15 → u399(j12.U15, inter 1920-2047) s0-15 | [3176,3203) | u198(j12.U6, out 1536-1791) s8-15 SPLIT slot=116 adds, no finish → u199(j12.U7, out 1792-2047) s0-15 → u200(j12.U8, out 2048-2303) s0-2 SPLIT slot=117 FINISHER |
| 118 | [6407,6462) | u403(j12.U19, inter 2432-2559) s0-13 SPLIT slot=118 finisher=last arriver → u400(j12.U16, inter 2048-2175) s7-15 SPLIT slot=117 finisher=last arriver → u401(j12.U17, inter 2176-2303) s0-15 → u402(j12.U18, inter 2304-2431) s0-15 | [3203,3231) | u200(j12.U8, out 2048-2303) s3-15 SPLIT slot=117 adds, no finish → u201(j12.U9, out 2304-2559) s0-14 SPLIT slot=118 FINISHER |
| 119 | [6462,6516) | u407(j12.U23, inter 2944-3071) s0-3 SPLIT slot=119 finisher=last arriver → u403(j12.U19, inter 2432-2559) s14-15 SPLIT slot=118 finisher=last arriver → u404(j12.U20, inter 2560-2687) s0-15 → u405(j12.U21, inter 2688-2815) s0-15 → u406(j12.U22, inter 2816-2943) s0-15 | [3231,3258) | u201(j12.U9, out 2304-2559) s15-15 SPLIT slot=118 adds, no finish → u202(j12.U10, out 2560-2815) s0-15 → u203(j12.U11, out 2816-3071) s0-9 SPLIT slot=119 FINISHER |
| 120 | [6516,6570) | u410(j12.U26, inter 3328-3455) s0-9 SPLIT slot=120 finisher=last arriver → u407(j12.U23, inter 2944-3071) s4-15 SPLIT slot=119 finisher=last arriver → u408(j12.U24, inter 3072-3199) s0-15 → u409(j12.U25, inter 3200-3327) s0-15 | [3258,3285) | u203(j12.U11, out 2816-3071) s10-15 SPLIT slot=119 adds, no finish → u204(j12.U12, out 3072-3327) s0-15 → u205(j12.U13, out 3328-3583) s0-4 SPLIT slot=120 FINISHER |
| 121 | [6570,6624) | u410(j12.U26, inter 3328-3455) s10-15 SPLIT slot=120 finisher=last arriver → u411(j12.U27, inter 3456-3583) s0-15 → u412(j12.U28, inter 3584-3711) s0-15 → u413(j12.U29, inter 3712-3839) s0-15 | [3285,3312) | u205(j12.U13, out 3328-3583) s5-15 SPLIT slot=120 adds, no finish → u206(j12.U14, out 3584-3839) s0-15 |
| 122 | [6624,6679) | u417(j13.U1, inter 128-255) s0-6 SPLIT slot=122 finisher=last arriver → u414(j12.U30, inter 3840-3967) s0-15 → u415(j12.U31, inter 3968-4095) s0-15 → u416(j13.U0, inter 0-127) s0-15 | [3312,3339) | u207(j12.U15, out 3840-4095) s0-15 → u208(j13.U0, out 0-255) s0-10 SPLIT slot=122 FINISHER |
| 123 | [6679,6733) | u420(j13.U4, inter 512-639) s0-12 SPLIT slot=123 finisher=last arriver → u417(j13.U1, inter 128-255) s7-15 SPLIT slot=122 finisher=last arriver → u418(j13.U2, inter 256-383) s0-15 → u419(j13.U3, inter 384-511) s0-15 | [3339,3366) | u208(j13.U0, out 0-255) s11-15 SPLIT slot=122 adds, no finish → u209(j13.U1, out 256-511) s0-15 → u210(j13.U2, out 512-767) s0-5 SPLIT slot=123 FINISHER |
| 124 | [6733,6787) | u424(j13.U8, inter 1024-1151) s0-2 SPLIT slot=124 finisher=last arriver → u420(j13.U4, inter 512-639) s13-15 SPLIT slot=123 finisher=last arriver → u421(j13.U5, inter 640-767) s0-15 → u422(j13.U6, inter 768-895) s0-15 → u423(j13.U7, inter 896-1023) s0-15 | [3366,3393) | u210(j13.U2, out 512-767) s6-15 SPLIT slot=123 adds, no finish → u211(j13.U3, out 768-1023) s0-15 → u212(j13.U4, out 1024-1279) s0-0 SPLIT slot=124 FINISHER |
| 125 | [6787,6842) | u427(j13.U11, inter 1408-1535) s0-9 SPLIT slot=125 finisher=last arriver → u424(j13.U8, inter 1024-1151) s3-15 SPLIT slot=124 finisher=last arriver → u425(j13.U9, inter 1152-1279) s0-15 → u426(j13.U10, inter 1280-1407) s0-15 | [3393,3421) | u212(j13.U4, out 1024-1279) s1-15 SPLIT slot=124 adds, no finish → u213(j13.U5, out 1280-1535) s0-12 SPLIT slot=125 FINISHER |
| 126 | [6842,6896) | u427(j13.U11, inter 1408-1535) s10-15 SPLIT slot=125 finisher=last arriver → u428(j13.U12, inter 1536-1663) s0-15 → u429(j13.U13, inter 1664-1791) s0-15 → u430(j13.U14, inter 1792-1919) s0-15 | [3421,3448) | u213(j13.U5, out 1280-1535) s13-15 SPLIT slot=125 adds, no finish → u214(j13.U6, out 1536-1791) s0-15 → u215(j13.U7, out 1792-2047) s0-7 SPLIT slot=126 FINISHER |
| 127 | [6896,6950) | u434(j13.U18, inter 2304-2431) s0-5 SPLIT slot=127 finisher=last arriver → u431(j13.U15, inter 1920-2047) s0-15 → u432(j13.U16, inter 2048-2175) s0-15 → u433(j13.U17, inter 2176-2303) s0-15 | [3448,3475) | u215(j13.U7, out 1792-2047) s8-15 SPLIT slot=126 adds, no finish → u216(j13.U8, out 2048-2303) s0-15 → u217(j13.U9, out 2304-2559) s0-2 SPLIT slot=127 FINISHER |
| 128 | [6950,7005) | u437(j13.U21, inter 2688-2815) s0-12 SPLIT slot=128 finisher=last arriver → u434(j13.U18, inter 2304-2431) s6-15 SPLIT slot=127 finisher=last arriver → u435(j13.U19, inter 2432-2559) s0-15 → u436(j13.U20, inter 2560-2687) s0-15 | [3475,3502) | u217(j13.U9, out 2304-2559) s3-15 SPLIT slot=127 adds, no finish → u218(j13.U10, out 2560-2815) s0-13 SPLIT slot=128 FINISHER |
| 129 | [7005,7059) | u441(j13.U25, inter 3200-3327) s0-2 SPLIT slot=129 finisher=last arriver → u437(j13.U21, inter 2688-2815) s13-15 SPLIT slot=128 finisher=last arriver → u438(j13.U22, inter 2816-2943) s0-15 → u439(j13.U23, inter 2944-3071) s0-15 → u440(j13.U24, inter 3072-3199) s0-15 | [3502,3529) | u218(j13.U10, out 2560-2815) s14-15 SPLIT slot=128 adds, no finish → u219(j13.U11, out 2816-3071) s0-15 → u220(j13.U12, out 3072-3327) s0-8 SPLIT slot=129 FINISHER |
| 130 | [7059,7113) | u444(j13.U28, inter 3584-3711) s0-8 SPLIT slot=130 finisher=last arriver → u441(j13.U25, inter 3200-3327) s3-15 SPLIT slot=129 finisher=last arriver → u442(j13.U26, inter 3328-3455) s0-15 → u443(j13.U27, inter 3456-3583) s0-15 | [3529,3556) | u220(j13.U12, out 3072-3327) s9-15 SPLIT slot=129 adds, no finish → u221(j13.U13, out 3328-3583) s0-15 → u222(j13.U14, out 3584-3839) s0-3 SPLIT slot=130 FINISHER |
| 131 | [7113,7168) | u444(j13.U28, inter 3584-3711) s9-15 SPLIT slot=130 finisher=last arriver → u445(j13.U29, inter 3712-3839) s0-15 → u446(j13.U30, inter 3840-3967) s0-15 → u447(j13.U31, inter 3968-4095) s0-15 | [3556,3584) | u222(j13.U14, out 3584-3839) s4-15 SPLIT slot=130 adds, no finish → u223(j13.U15, out 3840-4095) s0-15 |
