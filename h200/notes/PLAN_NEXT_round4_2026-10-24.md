# NEXT H200 session plan (60 or 120 minutes, whenever Yannic has time)

Refreshed 2026-10-24 ~13:50-14:20 UTC after round 4. **Supersedes `PLAN_SATURDAY.md` and `PLAN_SUNDAY_DRAFT.md`.**
The rental has not happened yet, so this plan assumes a **new VM** (image pull ~9 min). One plan covers both lengths:
`h200/order_next.txt` runs in priority order and has `@cut` marks for 46 min (60-min rental, new VM), 53 min
(60 min, restarted VM with the image cached) and 106 min (120 min, new VM). Everything starts from the **current board
files**, listed in `h200/BOARD.json`. Rules for the session: no `okc check` / `okc submit` from the rental. Every
"submit" outcome is a proposal to Yannic, and each one costs one okc check of the exact file.

## Start (commands unchanged except `--day next`, which is now the default)

```bash
cd ~/Documents/Repos/MuseSparkKernelChallenge
bash h200/ssh_setup.sh                                          # once: key + public key for the Nebius form
bash h200/prep_rental.sh --day next --minutes 60               # okc status of the 5 board runs (read-only), BOARD
                                                                #   pins + drop zones, preflight, the plan (exit 1 = fix first)
# create the VM (PROVIDER_NOTES.md: gpu-h200-sxm, >= 250 GiB disk, user okc); once "Running":
bash h200/ssh_setup.sh --host <public-ip>
bash h200/rental_start.sh okc-h200 --day next --minutes 60     # or --minutes 120
```

`--minutes` is the time from now until you stop the VM. A 60-minute rental gives run_all about 46 minutes (new VM) or
53 minutes (restarted VM). A 120-minute rental gives it about 106 minutes. At the end, or when `progress.log` says
`run_all finished`, **stop the VM in the Nebius console**. Afterwards: `python3 h200/analyze.py
h200/results/okc_h200_<stamp>.tar.gz` writes REPORT.md. Its nearby table now also shows failed checks and the anchors'
d% vs the judge.

## Board files (h200/BOARD.json; the manifest refuses to load if a pin's sha256 differs)

| track | board file (pinned byte-identical) | judge | scored run / exact-file check |
|---|---|---|---|
| bf16_proj | `candidates/bf16_proj/10_r2g.py` (= dev/r2/cand_r2g.py) | 1.270x | 4b919c39 / 90e57196 |
| attention_decode | `candidates/attention_decode/round4/24_r4_frozen_d.py` (= cand_r4_frozen_d.py) | 1.852x | b33a05d0 / 1c880d5c |
| moe_w4a16 | `candidates/moe_w4a16/round4/15_r11_f3.py` (**re-pinned** byte-identical to cand_r11_f3.py; content_hash c92cd948 = 36d19a1c) | 1.677x | 36d19a1c / 1d9780b0 |
| decode_layer | `candidates/decode_layer/round4/41_cand_r4c_frozen.py` (= cand_r4c_frozen.py) | 1.632x | ebcf905a / c853a7a6 |
| prefill_layer | `candidates/prefill_layer/round4/05_cand_r4_f4.py` (= cand_r4_f4.py) | 1.284x (check 1.278x) | 15f2918c (1.284x [1.265, 1.303], profile in the repo) / 1f1d5972 |

**If a board file changes** (for example, a round-5 bf16 or MoE file gets submitted and lands): pin it byte-identically
under `candidates/<track>/`. Then put its path, sha256 and profile glob(s) into BOARD.json and run `bash
h200/preflight.sh`. Entry names stay the same (`<track>.nx.*.board`), so neither the order file nor this plan changes.

## Dry-run totals (2026-10-24 ~14:20 UTC, `preflight.sh` / `run_all --dry-run --plan-name next --order h200/order_next.txt`)

| budget | planned | ends with | not reached |
|---|---|---|---|
| **46 min** (60-min rental, new VM) | **45.8 min** (P0 1.7, P1 2.2, P2 37.6, P3 4.3) | the bf16 round-5 tournament + duel | bulkring and everything after it |
| 53 min (60 min, restarted VM) | 51.8 min | + bulkring, attention r4a duel, bf16 ncu | MoE calib onwards |
| **106 min** (120-min rental, new VM) | **105.1 min** (P0 1.7, P1 18.8, P2 60.1, P3 24.5) | the MoE r13b lab | bf16 SGLang ncu, the cold compiles, lab.* P4 |

All selected experiments together come to 143 min, so the order decides what runs. The drop zones are empty at the
moment, so the bf16 tournament runs round 3's `10_r3f1_tmap.py` instead (140 s plus a 130 s duel). Each round-5 file
adds 140 s (bf16) or 200 s (MoE, plus a 230 s duel). An item that no longer fits is skipped and the next smaller one is
tried, so a full drop zone pushes probes out from the bottom.

## Sequence (r = minutes after run_all starts, 106-minute view; the 46-minute rental stops at the first cut)

| r | item | est | why |
|---|---|---|---|
| 0-1.7 | P0: stats self-test, GPU microbenchmarks vs the judge, Triton smoke | 1.7 m | box vs judge |
| 1.7 | `bf16.nx.calib.board` | 130 s | all 30 shapes vs the judge profile. It fills the SGLang cache and serves as the bf16 tournament's incumbent run |
| 3.8 | `attention.nx.nearby.board` | 340 s | r4d: anchors full d1 / full v1, 8 nearby shapes, 10 edge shapes (SL-full and WV at the tuned-span edge and past it, SL verify at its batch cap of 40 and past it, B48, q_len 4, page 64 + kv_scale, dp heads) |
| 9.5 | `moe.nx.nearby.board` | 280 s | r11_f3: anchors bs16/32, 12 nearby sizes, bs 40/300/362/489/724/1100 (the 512 bucket has never run at its real sizes on an H200) |
| 14.2 | `decode.nx.nearby.board` | 320 s | r4c: anchors d1s/d32s, 6 nearby shapes, T33/T64 (the 64 bucket, never scored), T160 full verify, T1 at ctx 150K |
| 19.5 | `prefill.nx.nearby.board` | 290 s | f4: anchor t4s, 6 nearby shapes, T 1536/7000/7168 at the hybrid/qk bucket edges |
| 24.3 | `bf16.nx.nearby.board` | 200 s | r2g: 40 nearby shapes, 30 reps, every rep checked |
| **27.7** | **cut: every board file has its nearby answer** | | |
| 27.7 | `env.ncu_smoke`, `moe.nx.ncu.board_multi` | 1+3 m | bs1/16/32/256 stall mix (K1/K2/combine) |
| 31.7 | `attention.nx.lab.wv_fence` | 260 s | WGMMA full-verify prototype: fence diagnostic /d /d/b /d/f/b /d/t /d/nf vs h128 / SL |
| 36.0 | `decode.nx.lab.chain_tax` | 110 s | **new** microbenchmark: d1s weight chain as plain / PDL / PDL + pre-stage / megakernel |
| 37.8 | `bf16.nx.t5_bw_ceiling` | 75 s | bandwidth ceiling vs bytes in flight (the "no compression" ceiling) |
| 39.1 | `moe.nx.port_probe_t753` | 110 s | our MoE board kernels vs Marlin at prefill T = 753 / 1506 / 3012 |
| 40.9 | `bf16.nx.tournament_r5` | 140 s/file + 130 s duel | round-5 bf16 files vs the board (r3f1 if round 5 is empty) |
| **~45.5** | **cut: 60-minute rental on a new VM** | | |
| 45.4 | `moe.nx.lab.bulkring` | 75 s | S1 bulk weight ring premise (MoE H1 / decode T1) |
| 46.7 | `attention.nx.duel_r4a_vs_board_d1` | 140 s | R4-2 vs R4-4 SL source on d1 / full d1 (open round-4 A/B, about +1.5%) |
| 49.0 | `bf16.nx.ncu.board_multi` | 150 s | m>=128 cuBLAS tensor % / DRAM % (round-5 H2 premise), lsk/sk/TMA icache |
| **51.5** | **cut: 60-minute rental on a restarted VM** | | |
| 51.5 | `moe.nx.calib.board`, `moe.nx.tournament_r5` | 240 s + 200 s/file + 230 s | MoE calibration (= incumbent run), then the round-5 MoE files |
| 55.5 | `decode/attention/prefill.nx.ncu.board_multi` | 220 + 170 + 260 s | heaviest kernels of each board file (see below) |
| 66.3 | `env.nsys_smoke`, `decode.nx.nsys.board_d1s` | 100 s | real chain gaps / PDL overlap at d1s |
| 68.0 | `attention.nx.ncu.wv_force_v16` | 160 s | WV stall reasons at full v16 (why 2.2 us per 64-key tile) |
| 70.7 | `moe.nx.stress.board_512` | 120 s | 512 bucket at bs 400-724 + bs 1100 skewed, 100 judge-like replays each (a to-do from the round-4 pre-submit review) |
| 72.7 | `bf16.nx.nearby.board_edges` | 120 s | m 33/129/257/300 x 5 layers (first m past each bucket) |
| 74.7 | `attention.nx.calib.board` | 200 s | all 12 shapes vs the judge |
| 78.0 | `prefill.nx.lab.t753_tiles`, `prefill.nx.quack_w4_t753` | 260 + 140 s | T=753 hot experts: small-M quack tiles in the hybrid / dense W4A16 with no dequant |
| 84.7 | `bf16.nx.lsk_bytes` | 75 s | lsk time vs bytes (data for the PARKED compression decision, nothing is built) |
| 85.9 | `prefill.nx.calib.board`, `decode.nx.calib.board` | 230 + 330 s | calibrations (prefill shapes 0/2/5, decode all 12) |
| 95.2 | `prefill.nx.ncu.board_fa3_s7` | 170 s | FA3 at 16K/64K: is it exp (XU) bound? (prefill research T4) |
| **98.1** | **cut 106** (lands near 106 once round-5 files fill the tournaments) | | |
| 98.1 | `moe.nx.lab.r13b_dyn` | 420 s | dynamic task fetching / adaptive widths at bs16 (skip if round 5 answered it) |
| after | cold compiles of the moe / attention / decode / prefill board files, `bf16.nx.ncu.sglang_poo256`, lab.* P4 | | only on resume / spare time |

ncu targets (heaviest kernels from the board profiles): attention: C1 `dec_kernel` at full d32 (182 us), FA3 h128 at
full v32 (284 us), `wv_kernel` + `wv_merge` at full v1 (the merge is 13.5 of 30.9 us), and SL at d1 / v32. MoE:
`moe_gemm` K1/K2 at bs1/16/32/256 (K1 217 us at bs256) and the combine (33 us at bs256). decode: lsk x3 + MoE r8 +
combine at d1s; MoE + skinny at d32s; MoE K1 (150-224 us) + FA3 h128 (287 us) at v16s/v32f. prefill: Marlin at T=753
(682 us = 2/3 of turn 1); hybrid at t4; nvjet (2569 us x3), quack, boundary (830 us) and dequant (553 us) at the
weight-138 shape 5; FA3 at shape 7 (7.6 ms). bf16: qkv m1 lsk, qkv m32 sk, cuBLAS m128/m256 (pooler128 pays a 3 us
splitKreduce), router m256 TMA.

## Top 10 (what the session is for)

1. **attention nearby** (`attention.nx.nearby.board`): WV and SL-full have only ever run on scored shapes on an H200.
   The 10 edge shapes sit exactly where r4d's routing changes.
2. **MoE nearby** (`moe.nx.nearby.board`): the 512 bucket (cp.async x4) and the 257-362 range have never been timed on
   an H200. bs 40 is where every r5-r7 file fell back.
3. **decode nearby** (`decode.nx.nearby.board`): the 64 bucket (T 33-64: cuBLAS, no SL) is never scored. SL, the MoE
   r8 kernels and the lsk / cluster-boundary plans were tuned at the scored T only.
4. **prefill nearby** (`prefill.nx.nearby.board`): the 3012 hybrid at T=1536 and 7000, and quack qk at T=7168.
5. **bf16 calibration + nearby** (`bf16.nx.calib.board`, `bf16.nx.nearby.board`).
6. **MoE ncu bs1/16/32/256** (`moe.nx.ncu.board_multi`): bytes in flight vs dequant issue vs SASS vs granularity tail.
   This is the round-5 bs16/32 question, answered with counters.
7. **attention WGMMA verify fence lab** (`attention.nx.lab.wv_fence`): if BATCH (/b) beats h128 at full v16/v32, WV
   replaces FA3 there (+4-8% attention).
8. **decode chain tax** (`decode.nx.lab.chain_tax`, new code): decides H3 (deep PDL pre-staging, a 1-day build) and H7
   (a persistent megakernel, multi-day).
9. **our MoE kernel at prefill T=753** (`moe.nx.port_probe_t753`): >= 1.20x over Marlin means a port into prefill's
   753 bucket (turn-1 load +12-20%).
10. **bf16 bandwidth ceiling + round-5 tournament** (`bf16.nx.t5_bw_ceiling`, `bf16.nx.tournament_r5`).

## Decision rules (also in each entry's `decides`, so they show up in the planner output and REPORT.md)

**Nearby (all five).** Each run = 2 scored anchors + nearby + edge shapes, paired with SGLang, every rep checked.
- A **failed check** on any shape means a correctness bug off the scored shapes. Tell Yannic first. The track fixes the
  guard / route of that shape class (one local gate plus one okc check of the fixed file) before the contest ends.
- A shape **< 0.97x SGLang** means that shape class goes back to the previous path or to SGLang's kernel at the next
  freeze.
- If every shape is >= 1.00x, the file is submit-safe; nothing to do.
- Anchors with |d| <= 3% vs the judge mean the absolute numbers from this rental can be trusted for that file.
- Track specifics:
  - bf16: geo-mean >= 1.10 and every shape >= 0.97.
  - MoE: `fused` = `fused path ok` and no `selftest_warn`.
  - decode: a shape > 15% below the nearest scored shape's ratio means that bucket's plan needs fixing.
  - prefill: `val_moe16k` / `val_moe3012` = ok; a hybrid / qk shape < 0.97x moves that T range to the neighbouring
    bucket's MoE choice.

**MoE ncu** (research tests 1/2/4):

| finding | next step |
|---|---|
| long_scoreboard on top, DRAM < 70% | bytes in flight (bulk ring) |
| issue > 60%, or math / mio stalls on top | dequant-once |
| no_instruction > 10% | compact SASS |
| K2 at bs16/32 with low SM % | granularity tail (hot-expert split) |

**WV fence lab:**
- /nf ~3x faster at fB16/fB32 means the per-tile fence serializes the ring.
- /b (or /t) is the fix: if it beats h128 (in-sweep fB16 < 164 us, fB32 < 298 us), freeze WV for full v16/v32 with
  `r4/freeze_r4.py`, then one okc check.
- /b not faster than /d means the hypothesis is wrong; read `attention.nx.ncu.wv_force_v16` instead.

**Chain tax:**
- `check=ok` is required.
- h3=CONFIRM (best pre-stage minus PDL <= -6 us): deep pre-stage for o and the T<=8 unpooler slice behind a plan key
  (1 day).
- h7=BUILD (mega <= 60 us and pre-stage minus mega >= 10 us): a persistent d1 layer is worth a multi-day attempt.
- h7=REFUTE: keep the kernel chain.
- Read it with `decode.nx.nsys.board_d1s`: chain share C >= 0.25 points to PDL work; C <= 0.10 points to per-kernel
  work.

**T5 bandwidth:**
- H5_CONFIRM: an lsk fed by a bulk-copy ring is the next bf16 item (no-compression ~1.45x is possible).
- H5_REFUTE: the leaders' 1.5x needs compression. Hand that to Yannic's decision (still PARKED; nothing is built).

**Port probe:**
- bs753 >= 1.20x over Marlin: port the MoE board kernels into prefill's 753 bucket. bs1506 >= 1.20x adds the
  nearby T=1506.
- bs3012 skewed >= 1.65x would also beat the 3012 hybrid (indicative only).
- bs753 < 1.10x: Marlin stays; `prefill.nx.lab.t753_tiles` decides the hybrid's small-M path.

**Tournaments** (round 5; incumbent = the board file):
- bf16 needs vs_incumbent and the paired duel both >= 1.003 with ci_raw_lo > 1.000 and tests passing.
- MoE needs >= 1.01, every shape's paired_ratio >= 0.98, and `fused path ok`.
- If either passes, the file's own okc check decides the submit (Yannic).

**r4a duel:** shape 0 or 1 paired_ratio >= 1.02 with ci_raw_lo > 1.000 means refreezing the board with the R4-2 SL kernel
for the d1 shapes (about +1.5% attention), then one okc check.

**Second tier:** the rules are in each entry's `decides` (`python3 h200/run_all.py --dry-run --plan-name next ...`
prints them) and in REPORT.md.

## Round 5 hookup (bf16 m>=128 / router, MoE bs16/32; running until ~19:30 UTC)

- **Drop zones:** `candidates/bf16_r5/round5/` (also read: `candidates/bf16_proj/round5/`) and
  `candidates/moe_w4a16/round5/`. Top-level `[1-9][0-9]_*.py` are tournament files: complete submission files with
  the `# okc:` first line. Optional `LEAD.txt` (a repo-relative path) names the lead for `*.nx.nearby.r5lead`;
  otherwise the lowest-numbered file is the lead. Notes go in `notes/bf16_r5_round5.md` / `notes/moe_w4a16_round5.md`.
- Nothing else is needed: the manifest globs at load time on the rental. Run `bash h200/preflight.sh` after dropping
  files (it compiles them and re-plans).
- A round-5 file that becomes the board (submitted and landed) goes into BOARD.json instead. Its nearby then runs in
  block 1.
- Add the round-5 check job ids to `NEXT_JOBS` in `prep_rental.sh` if their profiles should be fetched before the rsync.

## What changed in this refresh (h200/ only)

- New: `BOARD.json`; `experiments/next_session.py` (39 entries, plan `next`; the two `*.nx.nearby.r5lead` switch themselves on when a round-5 file exists); `order_next.txt`; this file.
  - `candidates/decode_layer/lab/chain_tax.py`: decode research T2, new. Locally (5070 Ti) every variant's outputs
    are bit-identical; racecheck / synccheck / memcheck 0; sm_90a SASS shows only weight LDGSTS before ACQBULK and
    the x loads (LDG.STRONG.GPU) after it. Locally it ran in 19 s, with numbers that only mean something on the H200.
  - Lab variants:
    - `attention_decode/round4/_r4d_wv_only_lab.py` (the nofence lab, SL tune / SL profile off).
    - `attention_decode/round4/_r4d_force_wv16_lab.py` (WV forced, ncu only).
    - `prefill_layer/round4/_lab_r4_t753_tiles.py` (L3 lab at T=753/1506 plus 7 small-M quack tile / threshold
      choices).
  - All three are `_`-prefixed (never tournament files, never submitted).
- `moe_w4a16/round4/15_r11_f3.py` re-pinned byte-identical to the board file (SOURCES.json updated).
- `go.sh` / `rental_start.sh` / `prep_rental.sh` default to `--day next` (`go.sh --day none` = the old 60/120 phase
  scheduler). `prep_rental.sh` fetches the 5 board runs and prints the BOARD pins + drop zones. `preflight.sh`
  dry-runs next at 46 and 106 min and checks the BOARD pins. `analyze.py`'s nearby table shows status, failed checks
  and anchor d%.
- `ncu_multi.py` (bf16 tool) was plumbing-tested locally in `--driver-only` mode for the moe / attention / decode /
  prefill board files. It is now the one-import ncu tool for every track.

## Obsolete (kept runnable only as `--day saturday` / `--day sunday`; their "60"/"120" tags were removed)

- Every `*.sat.*` / `*.sun.*` / `*sat_*` / `*sun_*` entry in `bf16_proj.py`, `attention_decode.py`, `moe_w4a16.py`,
  `decode_layer.py`, `prefill_layer.py` and `compress.py`. They time round-2/3 files: r2a/r3 attention, r8 MoE, f1b
  decode, F1 prefill, old submission.py calibrations, buggy K3-PDL hybrids, and the compression labs (PARKED).
- `lab.coldcompile.moe` / `lab.coldcompile.decode` (round-1 files): replaced by `*.nx.coldcompile.board`.
- `moe.lab.sat_imports` (P0 humming probe): answered by L1 (humming 0.1.12 is in the image but compiles through
  subprocesses, which is a rules question).
- `prefill.sat.quack_w4_probe`'s H1 question: answered by L1 (gemm_w4a16 is dense-only; M64 G1 = 0.89 TB/s). What is
  left is the T=753 hot-expert range, now `prefill.nx.quack_w4_t753`.
- `attention.sat_r3n6_vs_r3v2` (13_/14_): answered by R4-1 (n7 beat m3 and n6).
- The decode round-3 / round-4 duels: answered by the judge (41_ = 40_ device code, 1.632x scored).
- The MoE r8 / round-3 duels: superseded by r11.
- The prefill F1 gate / T-sweep: replaced by the f4 nearby.
- The decode round-3 nsys / ncu on f1b: replaced by the r4c ncu / nsys.
- Not planned because the judge already answered them: MoE 10_r11_f1 / 20_r11_f2 vs 15_ (1.672 / 1.660 vs 1.677,
  within noise); prefill 10_cand_r4_fhy (the hybrid at 753 lost in-layer, 0.988x); decode 30_ vs 40_/41_.

## Failures

Unchanged: `PLAN_SATURDAY.md` section 4 and `RUNBOOK.md` section 7 (pull slow / failed, ncu blocked → `--privileged`
is the default, crashes, hangs, SSH drops).

- A sticky CUDA error on an ad-hoc edge shape ends that nearby run before its nearby shapes. That error is the finding
  (tell Yannic). If time is left, re-run the nearby part by hand:
  `bash h200/gpu.sh sudo -n docker exec okc_h200_<stamp> python3 h200/judge_replica.py <board file> --problem <t>
  --nearby-only --no-tests --max-reps 20 --check all --out /tmp/nb`.
- `chain_tax` needs nvcc in the image (it is there); `check=FAIL` means its numbers are void.
