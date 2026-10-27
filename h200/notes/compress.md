# compress track on the H200 rental (measurement only; adoption is Yannic's call)

Manifest `h200/experiments/compress.py`; pinned inputs `h200/candidates/compress/pinned/` (pins.json = source + sha256);
drivers `h200/candidates/compress/tools/`. Day selection: `OKC_DAY=saturday|sunday|all` (unset = saturday) or
`--only 'compress.sat.*'`. Tags: `_day`, `_rule`, `_needs_code` (underscore keys pass `run_all --validate`).

## Already answered by the judge (not re-bought)
- 592f4a00: Triton decode-in-kernel loses everywhere.
- 18233e6c (czk modes 0-4): H200 bit-exact; decode ~free (decode-only stream 3.88 vs 4.01 TB/s raw; +0.1-0.4 us
  in-GEMM; patch +0.1-0.5 us); czk loses 0.4-8.8 us to the round-1 Triton incumbent because of its structure.
- Still queued at 23:50 UTC: cz_check3 17e88335 (cp.async ring, modes 5/6), cz_check4 64125780 (2 row tiles/warp,
  modes 7/8). `sat.cz2_lab` runs them on the rental anyway (it is cheap and doubles as a lab calibration point).
- New context: the bf16 best is now lsk (b157635c 1.279x; frozen cand_r2g = check 90e57196, queued), a register-direct
  fragment kernel from the same family as czk. Prior from cand_r2c's judge times: if lsk's time scales with bytes
  above a 2.5-3.5 us fixed part, a compressed lsk ("lsk-cz") would take bf16_proj from 1.279 to about 1.36-1.37x
  (+6-7 %; ceiling +10.7 % with no fixed part). That is the decision Saturday has to settle.

## Saturday (5.6 min estimated incl. builds; order = value)
| entry | est | decides | rule |
|---|---|---|---|
| sat.lsk_bytes (P2/44) | 75 s | how much of lsk's time scales with weight bytes (100/75/50 % of the bytes, same config, 13 lsk shapes) = lsk-cz upper bound, projected onto cand_r2c | proj_gain >= 3 % -> build lsk-cz tonight; 1.5-3 % -> only shapes with saving25 - 0.5 >= 1 us; < 1.5 % -> park compression for bf16_proj |
| sat.cz2_lab (P2/45) | 110 s | czk vs Triton inc at m 1/8/16/32 x 4 layers incl. modes 5-8 (the queued checks), plain control, H200 bit-exact, decode throughput, rental/judge ratio vs 18233e6c | exact_all False -> stop; margin_vs_best >= 0.3 us anywhere -> fold that mode (Sunday); else czk dead; calib outside [0.97, 1.03] -> deltas only |
| sat.ncu_czk (P3/45, ncu) | 150 s | czk compressed / plain / cp.async ring vs Triton inc vs lsk at pooler m1 + m32: DRAM-, issue/ALU- or latency-bound; bytes vs ideal | DRAM-bound + issue < 50 % -> lsk-cz keeps czk's decode; issue-bound -> cheaper decode; czk latency-bound while lsk DRAM-bound -> no more czk-structure work; read_vs_ideal > 1.05 -> fix the plane layout first |

## Sunday (priority order; needs_code entries switch on by themselves once their file exists)
1. sun.lskcz_lab: needs_code `tools/lskcz_lab.py` (lsk streaming czk planes in lsk fragment order, exact decode,
   CSR patch after the reduce; vs lsk on the 13 shapes + nearby m; bit-exact). Adopt shapes >= 0.3 us faster.
2. sun.lskcz_tests / sun.lskcz_replica: needs_code `candidates/compress/sunday/10_lskcz.py` (cand_r2g + lsk-cz
   dispatch + prepare-time guard: non-finite or > 1e-3 exceptions -> plain lsk). Paired duel vs cand_r2g >= +1 %
   with tests passing -> propose an okc check to Yannic.
3. sun.ncu_lskcz (P3): lsk-cz DRAM % vs lsk (driver gains an 'lskcz' kernel with item 1).
4. sun.czk_ctap_lab: needs_code `pinned/lab_cz2_ctap.py` (wire modes 9/10 of `pinned/czk_wip_modes9_10.cu`; it
   compiles for sm_90 via NVRTC, 0 spills). Only if Saturday says czk is latency-bound and lsk-cz is not built.
5. sun.lsk_bytes_nearby (P4): runnable; only if Saturday's projection >= +1.5 %.
6. sun.lskcz_nearby: needs_code (as 2); nearby robustness for the final review.
7. sun.cz2_lab_rep (P4): runnable; only if Saturday's best margin was within +-0.3 us.
8. sun.router_hilo_lab (P4): needs_code `tools/router_hilo_lab.py` (24-bit hi + relative-lo router); ~0.5 us/shape.

## Pins (copied 2026-10-23 23:44 UTC; originals untouched)
| pinned file | source | sha256 |
|---|---|---|
| lab_cz2.py | dev/compress/lab_cz2.py | 0bf17ea6925dede5... (CUDA = cz_check4's) |
| labutil.py / lab.py | dev/h200_lab/ | fc711fa78c17cece... / 4c52bbffe05e296a... |
| cand_r2g.py | dev/r2/cand_r2g.py (== cand_best.py) | a2964ed22c92fb20... (lsk source = judge-built r2c's) |
| lab_cz2_tmpl.py | dev/compress/lab_cz2_tmpl.py | b035621de6328cf5... |
| czk_wip_modes9_10.cu | dev/compress/czk.cu (21:39 UTC, modes 9/10 unwired) | 01784a56bfe9a832... |

## Local verification (5070 Ti, 2026-10-23 ~23:50 UTC)
- `run_all --validate`: no compress errors; `--dry-run --track compress`: Saturday 5.6 min, Sunday entries hidden
  unless OKC_DAY=sunday, needs_code entries disabled until built.
- Real run through run_all (stamp local_compress_sat_check, CZ_SHAPES=pooler:1, deleted afterwards): sat.cz2_lab ok
  (exact_all True, metrics parsed), sat.lsk_bytes ok (lsk built for sm_120a, projection recomputes cand_r2c's
  1.2791x), sat.ncu_czk -> skipped (rc 3, counters blocked locally: the intended path). Summarizer tested on a
  synthetic ncu CSV. NVRTC compile for sm_90: pinned lab (modes 0-8) and the WIP modes 9/10 file both compile, 0 spills.
  Local timings are meaningless (5070 Ti ~0.8 TB/s).

## Toolkit observations (for the Integrate / Fix stages)
- preflight fails right now on `h200/candidates/decode_layer/_make_variants.py` (no `# okc: problem=` line; the
  check ignores the `_` prefix that tournaments honour). Helper files must live in subdirectories (as here).
- `run_all --validate` checks every `.py` argument even of disabled entries, so needs_code entries need a launcher
  (`tools/run_if_built.py NAME`, exit 3 until built).
- No day field in KNOWN_KEYS; tracks now use `sat.`/`sun.` name prefixes. One shared `OKC_DAY`-style switch would
  keep a Saturday run from picking up Sunday items.

## Integrate stage, 2026-10-24 00:30 UTC
- Day selection standardised: every compress entry now carries plans=("saturday"|"sunday", "60", "120") like the
  other tracks (go.sh --day D). OKC_DAY still narrows further and go.sh now passes it into the container; unset =
  both days enabled, the plan tag decides.
- Saturday order: sat.lsk_bytes at test position 7 (inside the 30-min cut); sat.cz2_lab and sat.ncu_czk after the
  40-min cut (skip cz2_lab when 17e88335 / 64125780 have returned).

## Plan refresh, 2026-10-24 ~05:00 UTC
cz_check3 17e88335 and cz_check4 64125780 returned: `compress.sat.cz2_lab` is switched off by the manifest while both
profiles are in the repo; `sat.lsk_bytes` stays in front of the 30-minute cut, `sat.ncu_czk` is a fast-pull extra.
