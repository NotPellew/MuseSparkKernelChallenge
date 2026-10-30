# FT-1 HANDOFF (T3 builder, 2026-10-30 ~22:20Z)

## State
- BUILT, not run on the box. 13 `#HOLD t3-ft1-*-b` lines at the end of `h200/next_window/queue.txt` (after the window-B lines of other lanes; none of those were touched). Release = remove the `#HOLD ` prefix, after KernelLab's review and Yannic's GO with the price (README box-minute table: ~48-62 min ESTIMATED).
- Pins: decode v2bw4 7e60888d (board) + stack10 1c7a451e; MoE c1b 832a2eae; attention hard3 8c222e43. `MD5SUMS` covers every file in this dir (ft1.sh refuses to run on a mismatch).
- New lab build: `cand_s10_stamp.py` (5a568b80; `make_s10_stamp.py` = stack10 + make_stamp.py's patches in their s9 form, all 14 asserted unique). Preflight vs stack10: WARN with the same 2 qkv occupancy flags as the reviewed s9 stamp copy (regs 71 -> 75, CTAs/SM 3 -> 2 at qkv T <= 8 / T16; qkv runs 96 CTAs, so 1 CTA/SM; stamp README). No spills. The 2 new MoE builds (TINY + debug and TINY2 sksm1 + debug: stack10 hashes names > 190 chars, so both are new names) were built locally in the judge image (`localwarm.sh`, LOCALWARM_NOPUSH) and staged in `ext_cache/`. `ft1.sh` installs them like `s10_jobs.sh` does.

## Tested on the PC (MEASURED)
- `test_ft1.py`: ALL OK, 32 checks. These cover:
  - floors: they reproduce `reference.speed_of_light_ns` exactly on a routing grid. GATE_FLOOR max deviation is 2.7e-14 % on all 30 board shapes, and the groups / unassigned terms sum to SOL.
  - attribution: rule A / B + gaps partition the span on 300 random replays, plus a planted overlap and gap.
  - plumbing: marker / flush segmenting, roles on the REAL stack8d T1 trace (C7), with rule A matching D0_table.md within 0.2 us.
  - score %/us: checked against the numeric geomean derivative.
  - parsers: ncu marker mapping, the real C7 / round-3 ncu pages, the real s9 stamps and the MoE STP JSONs (the chain telescopes to exit_max), and nvidia-smi (real C7 logs + a planted SW power cap).
  - end-to-end report on a synthetic tree: GATE_NSYS flags exactly the planted shape, "not measured" is never 0, and with P1 missing the score falls back to the judge medians.
- **Local GPU run** (5070 Ti, 2026-10-30 22:40Z, `/tmp/ft1_localtest.sh`, results `/tmp/ft1_local/`). The real `ft1.sh` groups ran with the plain-PyTorch `submission.py` swapped in via `FT1_SUBST` (the board files need sm_90a).
  - Groups run: p0, att-p1 / p2 / p3 (4 shapes), moe-p1 / p2 (2 shapes), report.
  - P1 (3 processes): graph capture, judge-like gate + read flush, rotating sides, reference check OK on every shape. A/A max 0.00 %, poller-off max 0.17 %.
  - P2: nsys whole-process trace + sqlite export; markers split every shape; 24 / 24 replays used, 0 dropped.
  - pick: built its regex from P2.
  - report: CSV + report.md on all three problems, GATE_FLOOR PASS. GATE_NSYS passes on the large shapes; the small local shapes miss it because the PC event clock is coarse (replay overhead read exactly 4096 ns), which is not meaningful.
  - ncu and gpu-metrics are blocked on this PC (ERR_NVGPUCTRPERM). The steps recorded the failure and the groups carried on, which is the intended fail-fast path.
  - Found and fixed: P0's ncu filter `moe_fused` matched no kernel of the substitute file, so it is now `regex:moe`.

## UNTESTED (box only)
- Every board / stack10 kernel, i.e. all of P1 / P2 / P3 on the real files; the SGLang baselines in a 3-side process (decode prepare time unknown).
- `ft1_gpumetrics.py` on a real gpu-metrics sqlite. Its schema is guessed from the nsys docs; P0 saves `p0/gm_probe.sqlite` so the parser can be fixed after the window. P2b only adds mechanism text, nothing else depends on it.
- ncu in graph mode with `--set full`, and the `--page source` export. P0 decides these; on failure the C7 metric list is used.
- `stamp_drv.py` on `cand_s10_stamp.py`. If it fails, `dec-p1s` falls back to the s9 stamp copy, labelled as a proxy.

## Reading after the window
1. Mirror `h200/results/ft1/`, then run `python3 h200/spec/ft1/ft1_report.py decode|moe|attn`.
2. Read report.md: the gates first, then the clocks, then "Biggest losses".
3. Apply README's pre-registered rules 1-9 before any claim. A why line stays a hypothesis until its falsifier arm runs.
4. If `ft1_gpumetrics` or a role mapping is wrong on real data, fix the CPU code and re-run the report. The box data does not change.
