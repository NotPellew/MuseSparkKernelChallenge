# NEXT H200 session plan (60 or 120 minutes, Nebius, whenever Yannic has time)

**2026-10-26: round-10 leads are what this rental runs.** `LEADS.json` pins attention r10e `52_r10_frozen_e.py` 2.102x (5ac71a49), prefill r10f4 `10_cand_r10_f4.py` 1.484x (06a520c9), MoE r17fe `08_r17_fe.py` 1.796x (0c5cbce7), bf16 r10c `30_r10_c.py` 1.350x (1adda863), decode o9i `10_cand_o9i_frozen_CHECKED_1.715.py` 1.715x (0ce7724f; o10f still in progress). Labels that pointed at those files were renamed r9b -> r10e and r9f2 -> r10f4 (`nearby_r10e`, `wv9_wide_vs_r10e`, `nearby_r10f4`, ncu names `r10e_multi` / `r10f4_ck_fx`); o9i stays o9i. The 60-minute block was already full, so the new items are in the 120-minute tier: `moe.nx.r9.nearby.r17fe` (bs 384/512/700/1024/1100, every rep checked), `moe.nx.r9.san.r17fe` (racecheck + synccheck on the real sm_90a DFL / a4 K1 at bs 16, 128, 256), `prefill.nx.r9.san.r10f4` (racecheck + memcheck on ckw at T=753 and T=3012). Attention `nearby.r10e` and `san.wv9` target r10e and include the mixed-length band B16/B32 ctx 16.6K-26K. The tables below are the round-9 write-up; where they still say r9b / r9f2, read r10e / r10f4. Round-9 pins: `notes/LEADS_round9_2026-10-25.json`.

Refreshed 2026-10-25 ~04:00 UTC after round 9. Round-9 results and the submit questions are in
`dev/research/ROUND9_REPORT.md`. The round-4 version of this plan is kept in `notes/PLAN_NEXT_round4_2026-10-24.md`.
No `okc check` and no `okc submit` from the rental. Every "freeze / submit" outcome below is a proposal: Yannic
decides, and each one costs one okc check of the exact file.

## Start (one command, unchanged)

```bash
cd ~/Documents/Repos/MuseSparkKernelChallenge
bash h200/ssh_setup.sh                                   # once: key + public key for the Nebius form
bash h200/prep_rental.sh --minutes 60                    # okc status (read-only) of the board runs and the r9 lead
                                                         #   checks, BOARD + LEADS pins, preflight, plan (exit 1 = fix first)
# create the VM (PROVIDER_NOTES.md: gpu-h200-sxm, >= 250 GiB disk, user okc); once it is "Running":
bash h200/ssh_setup.sh --host <public-ip>
bash h200/rental_start.sh okc-h200 --minutes 60          # or --minutes 120 (--day next is the default)
```

`--minutes` is the time from now until you stop the VM. A 60-minute rental gives `run_all` about 46 minutes on a new VM
(image pull ~9 min) or 53 on a restarted one. A 120-minute rental gives it about 106. When `progress.log` says
`run_all finished`, or at the end, **stop the VM in the Nebius console**. Then run
`python3 h200/analyze.py h200/results/okc_h200_<stamp>.tar.gz`, which writes REPORT.md.

Checked on 2026-10-25 ~04:10 UTC (local, CPU only):
- `bash h200/preflight.sh` passes: 180 experiments, 0 errors, and the BOARD and LEADS pins are byte-identical.
- `rental_start.sh okc-h200 --minutes 60 --dry-run` and `go.sh 58 --reserve 3 --day next --dry-run` both print the
  plan below.

## What the rental is for now

The checks already answered most timing questions: each one runs an in-prepare paired A/B at about 1 slot per 12
minutes for the team. Bf16 and MoE still have most of today's quota. So the rental goes first to what no check can do:
1. **Counters.** ncu and nsys. Inside a check, the counters are blocked (RmProfilingAdminOnly=1).
2. **The sanitizer on the real sm_90a path.** Lesson 3 asks for it on every new kernel. So far only the local mma.sync
   emulation builds of the wgmma / TMA kernels have run under compute-sanitizer.
3. **Arbitrary shapes, every rep checked.** This covers the nearby and edge shapes of the round-9 submit candidates
   (the final review reruns nearby shapes) and forced routes off the scored shapes.

Labs that a check could also run (MoE DFz, prefill lab4, the bf16 lzx sweep) sit in the 120-minute tier. Each of them
saves one judge-queue slot.

## Open questions ranked by expected score impact

Impact = estimated geo change on that problem × the chance the answer leads to a change before Nov 4. Protect = the
gain at risk if the rental finds a bug before submit or final review.

| # | question (track) | expected impact | rental item(s) | est | decides |
|---|---|---|---|---|---|
| 1 | Is the WV9 kernel correct and fast off the 3 scored shapes, and on the real sm_90a path? (attention; decode o9i uses the same kernel) | **protect +7.2% attention** (r9b 1.985 vs 1.852) and +0.3-1.4% decode | `attention.nx.r9.nearby.r9b`, `attention.nx.r9.san.wv9` | 420 + 200 s | a failed check or a sanitizer error blocks both submits; a nearby shape < 0.97x goes back to the r8 route |
| 2 | Should WV9 take every full-verify shape (B2-64, other ctx / page / q_len)? (attention L3) | +0 scored, faster nearby shapes, upstream value; also checks WV9 correctness off-route | `attention.nx.r9.wide_vs_r9b` (forced-route lab vs r9b, paired) | 300 s | ratio >= 1.05 for a whole shape class: widen the route at the next freeze (one check) |
| 3 | Which verify engine for MoE bs128/256: RS-wgmma, the XP x path, or stop? (MoE LB) | +2.5% MoE if one is indicated (design central), p ~0.4 | `moe.nx.ncu.board_multi`, `moe.nx.r9.ncu_full_bs256` | 180 + 240 s | the DESIGN_r9 2.2 step-2 table (stall classes) |
| 4 | Is cuBLAS at m128/m256 at the roof? (bf16 verify loads at 0.98-1.10x; decode T128/T256 qkv/o 15.6 vs ~6 us) | bf16 +2-4%, decode +0.4-1% if there is headroom, p ~0.3 | `bf16.nx.r9.ncu_m128` (+ `decode.nx.r9.ncu_multi`) | 220 s | tensor < 60% and DRAM < 75%: build a swap-AB split-K wgmma GEMM |
| 5 | Why do the WV9 consumers run softmax at 1.5-1.7x the XU floor? FMASK, PP, PEXP, VTR and FUSE did not help (R9-3) | +1-3% attention, p ~0.4 | `attention.nx.r9.ncu_full_wv9_fB16`, `attention.nx.r9.ncu_multi_verify` | 200 + 220 s | XU-throttled: exp offload; shuffle / barrier: restructure the row reductions; loaders lg_throttle: a 3rd loader warp |
| 6 | o9i nearby (WV9 in the layer at the guard edges, mixed spread, 64 bucket, T160) and its near-cold prepare time | **protect +0.3-1.4% decode**, and the 300 s prepare risk in the final review reruns | `decode.nx.r9.nearby.o9i` | 500 s | failed check: no submit; prepare_s > 1.3x o8a's: warn before the o9i check |
| 7 | Can a lazy release (DFz) get the K1->K2 overlap (4-10 us) without the 3-7% per-task release cost? (MoE; also ~45-75% of every decode T >= 8 layer) | +1.5-3% MoE, +~1% decode, p ~0.4 | `moe.nx.r9.lab.r16c_dfz`, `moe.nx.r9.ncu_dfz_k1` | 260 + 260 s | DFz mode >= 1.5% (decode) / 3% (verify) mean and median: freeze + check |
| 8 | Why is the ck cold-expert kernel latency-bound (181 TF, 1.1 TB/s), and does KPS2 / NW4 / LSPLIT fix it, so that ck also wins at 753 (t1 = the weakest prefill loads)? | +1-3% prefill, p ~0.4 | `prefill.nx.r9.ncu_ck`, `prefill.nx.r9.lab4` | 300 + 360 s | the lab4 rule (>= 5% under F2 and in-layer 1x753 on 2 of 3 seeds) |
| 9 | Does lzx (x staged once per CTA in smem) beat lzk/lsk at m=32? (bf16 check 2, never launched) | +1-1.5% bf16, p ~0.5 | `bf16.nx.calib.board`, `bf16.nx.r9.sweep_s1` | 130 + 360 s | adopted entries at poo32 / unp32 / qkv32 / o32: freeze with qkv16 back on C138 |
| 10 | Is there a qkv_post -> wv9 launch gap (PDL wv9), and can the gate GEMM overlap wv9? (decode) | +0.25-0.5% decode | `decode.nx.r9.nsys_T128f`, `decode.nx.r9.nsys_T8f` | 150 + 150 s | gap > 3 us: PDL wv9; idle SMs during the gate: side-stream gate GEMM |
| 11 | r9f2 nearby (ck at 3012 / 16K, T 1536 / 7000 / 7168 edges) | protect +1.2% prefill | `prefill.nx.r9.nearby.r9f2` | 330 s | NEARBY rule |
| 12 | Robustness of the current board files that stay (MoE r15_f1 incl. the 512 bucket, bf16 cz7_f3) | protect the board | `moe.nx.nearby.board`, `moe.nx.stress.board_512`, `bf16.nx.nearby.board` | 280 + 120 + 200 s | NEARBY rule; 512 stress 0 bad |
| 13 | R4-2 vs R4-4 SL source at d1 / full d1 (open since round 4) | +1.5% attention if the old source wins | `attention.nx.duel_r4a_vs_board_d1` | 140 s | paired_ratio >= 1.02 with ci_raw_lo > 1 |
| 14 | One-node sliding verify, persistent decode layer, FA4-style exp offload in prefill FA3 (multi-day questions) | long term | `attention.nx.r9.nsys_sv1`, `decode.nx.lab.chain_tax`, `prefill.nx.ncu.board_fa3_s7` | 100 + 110 + 170 s | see each entry's `decides` |

Questions that need no rental:
- bf16 qkv16 regression. r9_a's lzk var19 S4 took 13.43 us against cz7's lskc C138 at 11.60 us. The fix is to revert
  that entry, which gives about 1.35x; it needs one check.
- MoE FA (k2k8 at bs1, -0.8 us). Ready; it needs one check.
- decode o9i exact-file check. Needed before any submit anyway, and it also measures prepare_s on a judge node.

## Run sequence (planner dry-run, 2026-10-25; minutes after `run_all` starts)

| r (min) | item | est | why |
|---|---|---|---|
| 0-1.7 | P0: stats self-test, GPU microbenchmarks vs the judge, Triton smoke | 1.7 m | box vs judge |
| 1.7 | `attention.nx.r9.nearby.r9b` | 420 s | #1. Also compiles r9b's 5 modules for every later attention item |
| 8.7 | `attention.nx.r9.san.wv9` | 200 s | #1. memcheck + synccheck at full v16 / v1, racecheck on small forced shapes |
| 12.0 | `attention.nx.r9.wide_vs_r9b` | 300 s | #2 |
| 17.0 | `env.ncu_smoke`, `moe.nx.ncu.board_multi`, `moe.nx.r9.ncu_full_bs256` | 1 + 3 + 4 m | #3 |
| 25.0 | `bf16.nx.r9.ncu_m128` | 220 s | #4 |
| 28.7 | `attention.nx.r9.ncu_full_wv9_fB16` | 200 s | #5 |
| 32.0 | `decode.nx.r9.nearby.o9i` | 500 s | #6. The first o9i run on the VM, so its prepare_s is close to a cold build |
| 40.3 | `attention.nx.r9.ncu_multi_verify` | 220 s | #5 |
| **44-46** | **cut: 60-minute rental on a new VM** (the planner fills the last 2 min with `attention.nx.r9.nsys_sv1`) | | |
| 44.0 | `prefill.nx.r9.ncu_ck` | 300 s | #8 |
| **49-53** | **cut: 60-minute rental on a restarted VM** (plus `decode.nx.r9.nsys_T128f` if it fits) | | |
| 49.0 | `prefill.nx.r9.lab4`, `moe.nx.r9.lab.r16c_dfz` | 360 + 260 s | #8, #7 |
| 59.3 | `decode.nx.r9.ncu_multi`, `env.nsys_smoke`, `decode.nx.r9.nsys_T128f` | 330 + 20 + 150 s | #4, #10 |
| 67.7 | `prefill.nx.r9.nearby.r9f2` | 330 s | #11 |
| 73.2 | `bf16.nx.calib.board`, `bf16.nx.r9.sweep_s1` | 130 + 360 s | #9 (the calibration also fills the SGLang cache the sweep reads) |
| 81.3 | `moe.nx.r9.ncu_dfz_k1`, `decode.nx.r9.nsys_T8f` | 260 + 150 s | #7, #10 |
| 88.2 | `attention.nx.duel_r4a_vs_board_d1` | 140 s | #13 |
| 90.5 | `moe.nx.nearby.board`, `moe.nx.stress.board_512`, `bf16.nx.nearby.board` | 280 + 120 + 200 s | #12 |
| 100.5 | `attention.nx.r9.nsys_sv1` | 100 s | #14 |
| **102-106** | **cut: 120-minute rental on a new VM** (then `decode.nx.lab.chain_tax`, `decode.nx.nsys.board_d1s` fill it) | | |
| after | `prefill.nx.ncu.board_fa3_s7`, the old board files' nearby runs (o8a, r8_f2, r4d: these matter only if the r9 leads are not submitted), `prefill.nx.ncu.board_multi`, `bf16.nx.nearby.board_edges`, the calibrations, `bf16.nx.ncu.sglang_poo256` | | only on resume or spare time |

The times are guesses: this is the first rental. The two compile-heavy items are the first r9b run (5 load_inline
builds, ~195 s on the judge) and the first o9i run (2 combined builds plus MoE / lsk / lt). The order puts the most
valuable items first, so a slow box cuts from the bottom.

## Board files and round-9 leads (both sha256-pinned; the manifests refuse to load on a mismatch)

`h200/BOARD.json` holds the board as of 2026-10-25 02:46 UTC; the round-4 version is in
`notes/BOARD_round4_2026-10-24.json`.

| track | board file | judge | run / check |
|---|---|---|---|
| bf16_proj | `candidates/bf16_cz7/10_cz7_f3_frozen.py` (= dev/cz7/cand_cz7_f3.py) | 1.342x | 9f74265e / 346fc3eb |
| attention_decode | `candidates/attention_decode/round4/24_r4_frozen_d.py` | 1.852x | b33a05d0 / 1c880d5c |
| moe_w4a16 | `candidates/moe_w4a16/round6/10_r15_f1.py` | 1.741x | 4faa57f1 / 6d87ac45 |
| decode_layer | `candidates/decode_layer/round8/10_cand_o8a_frozen.py` (submitted 10-24 21:51) | 1.686x | d31ad0dd / 84932a15 |
| prefill_layer | `candidates/prefill_layer/round8/02_cand_r8_f2.py` (submitted 10-24 21:53) | 1.393x | 25f81651 / 773bf78c |

`h200/LEADS.json` holds the round-9 submit candidates and the rental-only labs. Files with a `_` prefix are labs and
are never submitted.

| key | file | judge | note |
|---|---|---|---|
| attention | `candidates/attention_decode/round9/41_r9_frozen_b.py` | **1.985x** (c94d30f8) | WV9 on full v1 / v16 / v32; no pre-submit review yet |
| attention_lab_wide | `candidates/attention_decode/round9/_r9b_wv9_wide_lab.py` | - | 41_ + WV9 forced on every full-verify shape (`round9/mk_wide_lab.py`). Local smoke 3 shapes `--vs` 41_ all checks ok; sanitizer plumbing ok |
| decode | `candidates/decode_layer/round9/13_cand_o9i_frozen_wv9_prep_UNCHECKED.py` | unchecked | o9h's kernels / routes (714d4bec 1.684x, prepare 294 s) with prepare cut to ~180-200 s |
| moe_lab_dfz | `candidates/moe_w4a16/round9/_lab_r16c_dfz.py` | - | DFz lab; local gate (tunetest, 15-size judge-like replays, poison) ALL OK 02:13 UTC |
| prefill | `candidates/prefill_layer/round9/01_cand_r9_f2.py` | **1.410x** (921000ff) | ck at 3012 / 16K; no pre-submit review yet |
| prefill_lab4 | `candidates/prefill_layer/round9/_lab_r9_lab4.py` | - | R9-6 lab |
| bf16_sweep | `candidates/bf16_proj/round9/_sweep_r9_s1.py` | - | lzx sweep (bf16 check 2) |

If a lead lands on the board, move it to BOARD.json (pin, sha256, profile), drop it from LEADS.json, and run
`bash h200/preflight.sh`.

## Decision rules

The full rule of each item is in its `decides` text. It shows up in `run_all.py --dry-run` and in REPORT.md. The main
ones:

- **Nearby, every r9 lead.** Failures come first:
  - A failed check on any shape is a correctness bug off the scored shapes. Tell Yannic before that file is submitted.
    The track fixes the guard or route, then runs one local gate and one okc check.
  - A shape below 0.97x SGLang goes back to the board route at the next freeze.
  - All shapes at or above 1.00x means the file is submit-safe.
  - Anchors within |d| <= 3% of the judge mean the box's absolute numbers can be trusted.
- **Sanitizer (WV9).**
  - Any memcheck or synccheck error blocks the r9b and o9i submits; the attention track fixes it first.
  - Racecheck hazards of the "invalid memcpy_async synchronization" class are the known cp.async.mbarrier.arrive false
    positive. They are counted but not printed (4,480 of them locally on a B2 ctx-3000 shape, 0 of any other class).
  - `san_<call>_racecheck_other > 0` means read the log with the attention track.
- **Wide WV9.** Read the paired_ratio per shape: above 1 means WV9 is faster.
  - The control row should read about 1.00.
  - A shape class at >= 1.05 everywhere: widen the route (one check).
  - A check failure in the lab is a WV9 bug off-route. Tell both the attention and decode tracks.
- **MoE N1.**
  - HMMA / dequant-chain stalls with a busy tensor pipe: RS-wgmma.
  - Barrier, mio or LDS stalls, or x-ring long_scoreboard: the XP x path.
  - Neither: stop verify-engine work.
- **cuBLAS m128 / m256.**
  - Tensor < 60% and DRAM < 75%: build the swap-AB split-K wgmma GEMM (for bf16 and decode).
  - Both above 80%: stop.
- **o9i prepare.** If prepare_s exceeds 1.3x o8a's on this box (o8a: 162.5 s on the judge), warn Yannic before the o9i
  check, because o9i could still come close to the 300 s limit on a slow judge node.
- **DFz, lab4, sweep.** These are in-prepare paired A/B labs. The freeze thresholds are in their `decides` texts; each
  freeze costs one check.

## Exact commands

`h200/notes/r9_commands.txt` lists the exact command of every entry, in run order, generated from the manifests. Use it
for a manual re-run inside the container:

```bash
bash h200/gpu.sh sudo -n docker exec okc_h200_<stamp> <command>
bash h200/go.sh <minutes left> --resume --day next -- --only <name> [--retry-failed]
```

New tools:
- `h200/experiments/r9tools/sanitize_one.sh` wraps compute-sanitizer around `profile_one.py --mode eager` for one
  shape. It prints `METRIC san_*` lines and exits 3 if compute-sanitizer is missing.
- `h200/candidates/attention_decode/round9/mk_wide_lab.py` regenerates the forced-WV9 lab from 41_.

## What changed in this refresh (h200/ only; problem files untouched)

- **`BOARD.json`** now holds the 2026-10-25 board files: cz7_f3, r4d, r15_f1, o8a and r8_f2.
- **New `LEADS.json`** pins the round-9 leads and labs (byte-identical copies). preflight.sh checks both.
- **New `experiments/r9_session.py`** has 18 entries named `<track>.nx.r9.*`. The new helper is in
  `experiments/r9tools/`.
- **`experiments/next_session.py`** keeps all its entries and now follows the new BOARD.json. 20 entries were answered
  or superseded since round 4 and are switched off (`OBSOLETE_R9` at the end of the file):
  - the round-5 tournaments and the r5 lead nearby runs;
  - the compression-decision probes (t5_bw_ceiling, lsk_bytes);
  - port_probe_t753, bulkring and r13b;
  - the r4 WV fence lab and the forced-WV ncu;
  - the prefill t753 quack items;
  - the round-4 board ncu_multi runs, replaced by the r9 ones;
  - the coldcompile entries (prepare_s is now in every judge result JSON).
- **`order_next.txt`** is rewritten; the old one is in `notes/order_next_round4_2026-10-24.txt`.
- **`prep_rental.sh`** now fetches the 5 board runs and the 3 r9 lead checks, and prints the BOARD and LEADS pins.
- **New pins:**
  - `candidates/attention_decode/round9/_r9b_wv9_wide_lab.py` and `mk_wide_lab.py`;
  - `candidates/moe_w4a16/round9/_lab_r16c_dfz.py`;
  - `candidates/prefill_layer/round9/_lab_r9_lab4.py`;
  - `candidates/bf16_proj/round9/_sweep_r9_s1.py`.

## Failures

These are unchanged; see `RUNBOOK.md` section 7. Round-9 specifics:

- **compute-sanitizer missing in the image.** `attention.nx.r9.san.wv9` records "skipped" (exit 3).
- **A sticky CUDA error in a forced-WV9 shape.** This is a finding in itself: tell the attention and decode tracks. Then
  re-run the rest by hand from `notes/r9_commands.txt`.
- **A DFz deadlock** (K2 polls a counter that never arrives). The entry's timeout (900 s) kills it and the GPU health
  check decides whether the rest can run. The poison and slow-producer tests passed locally, so this is not expected.
