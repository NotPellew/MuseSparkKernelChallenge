# attention_decode lab r7 — WGMMA full-verify (WV) fence variants vs the board route, on the judge (2026-10-24)

Check file: `problems/attention_decode/r7lab/cand_r7_wvlab.py` (md5 5f449628; generator `dev/r7c/mk_attn_lab.py`) =
board file `problems/attention_decode/cand_r4_frozen_d.py` (md5 3383937c, board 1.852x) byte-identical + an appended,
import-time, sm_90-only lab. The lab builds the H200-lab `wv.cu` of `h200/candidates/attention_decode/round4/
_r4d_wv_only_lab.py` as a SEPARATE extension (`ad_wvl_*`; the board's own WV build and every board route untouched) and
times, on synthetic full-verify inputs (`_synth`: ctx 80000, agentic +-7.5% for B>1, page 1, q_len 8), cold L2 (512 MB
read before every replay), CUDA-graph replay, median of 15 (screen) and median of 3 x 25 alternating (finalists):
- the board route itself (`kernel_fn`: FA3 h128 at full B16/B32, WV s132/d at full B1), self-checked;
- WV variants (lab build): /d (DEFER), /d/f (+FUSE), /d/b and /d/f/b (BATCH: STAGES tiles, one cp.async wait + one
  proxy fence, correct by construction), /d/t (K/V rows by per-row TMA, no cp.async fence), /d/nf (both per-tile proxy
  fences skipped: DIAGNOSTIC, may be incorrect -> excluded from finalists, read its err); splits B16 16/33, B32 8/16,
  B1 132. Every config self-checked (FP32 torch attention with the same E4M3 queries; err = output rel L2).
Decision rule (h200/notes/attention_decode_round4.md, PLAN_NEXT item 7): /nf ~3x faster than /d at fB16/fB32 -> the
per-tile fence serializes the ring and /b (or /t) is the fix; /b beats the board's h128 at full v16/v32 -> freeze WV
there (+4-8% attention geo) and check that file; /b not faster than /d -> the fence hypothesis is wrong (ncu next).

Local (5070 Ti, lab inert at import): harness_ad --set all --graph ALL OK; explicit `_lab_r7()` dry run in emulation
(WV_EMU): all 29 configs run, every err 0.0017 (incl. /nf, /t, /b), finalists printed (emulation timings meaningless;
note the lab build's s132/d is slower than the board build's s132/d in emulation: 61.4 vs 53.3).

## Check
- **4bb66d03a9734cba** launched 18:17 UTC, done 18:25 UTC: **passed 16/16, 1.856x [1.829, 1.884]** (board scored run
  b33a05d0: 1.852x; every scored shape within +-0.5 us of it -> the board re-measures). Builds: c1 44.8 s, sl 38.5 s,
  board wv 37.0 s, lab wvl 38.4 s; lab 41.8 s. Empty graph 4.70 us (included in every number below).

## Result (us, cold-L2 graph replay incl. ~4.7 us graph overhead; err = output rel L2 vs FP32 torch, same E4M3 q)
| shape | board route | /d | /d/f | /d/b | /d/f/b | /d/t | /d/nf (diag) | finalists (3 x 25 reps, alternating) |
|---|---|---|---|---|---|---|---|---|
| full B16 L8 s16 | h128 156.48 (err 0.0053) | 204.54 | 203.36 | 198.66 | 198.50 | 427.07 | 198.59 | |
| full B16 L8 s33 | | 197.54 | 198.21 | 192.19 | 194.18 | 412.64 | 192.16 | board 157.63, s33/d/b 192.26, s33/d/f/b 194.08, s33/d 197.41 |
| full B32 L8 s8 | h128 298.85 (err 0.0072) | 394.05 | 393.06 | 388.86 | 389.66 | 834.02 | 382.56 | |
| full B32 L8 s16 | | 389.44 | 387.46 | 379.78 | 382.66 | 822.24 | 378.24 | board 299.39, s16/d/b 379.07, s16/d/f/b 382.37, s16/d/f 387.87 |
| full B1 L8 s132 | board WV s132/d 25.79 | 28.51 | - | 29.44 | 29.15 | 55.10 | 27.58 | board 25.54, lab s132/d 28.00, s132/d/f/b 29.12, s132/d/b 29.44 |
Every WV config err 0.00191 / kerr 0 (incl. /nf and /t).

## Reading and decision
- **Fence hypothesis refuted.** Skipping both per-tile proxy fences (/nf) gains only 2.7-2.9% at fB16/fB32 (s33 197.5 ->
  192.2, s16 389.4 -> 378.2), not ~3x; BATCH (/b, correct by construction) recovers the same ~3% (192.2 / 379.8). The
  per-tile cp.async wait + fence is NOT what makes WV slow. Per-row TMA (/t) is 2.1x slower (one 128-B box per row:
  TMA-issue-bound, as the local emulation predicted).
- **WV stays far behind FA3 h128 at full v16/v32:** best correct WV 192.3 vs 157.6 (+22%) at B16, 379.1 vs 299.4 (+27%)
  at B32. Pre-registered rule (PLAN_NEXT item 7): "/b not faster than /d -> hypothesis wrong; ncu shows the real stall"
  -> **no WV freeze for full v16/v32; the board keeps h128 there; no attention check/submit follows from this lab.**
- Lab build vs board build at full B1: the same s132/d variant is 28.0 (lab wv.cu: __grid_constant__ Params with two
  CUtensorMaps + nrows/batch/nofence fields, templated wv_go) vs 25.5 (board build): ~2.5 us (+10%) from the bigger
  kernel parameter block / code, so the lab file's WV numbers are a few % pessimistic vs a board-style build; this
  does not close a 22-27% gap.
- Next (only with an H200 rental, 120-min block): `attention.nx.ncu.wv_force_v16` (stall mix of the WV kernel at fB16:
  long_scoreboard vs barrier vs gmma waits). Candidate directions from round 4 notes, in order: per-warpgroup
  pipelines (named barriers instead of the CTA-wide __syncthreads per tile), a producer warp with mbarrier stages
  (FA3 style), QK of tile k+1 before softmax k. Until then WV at full verify B>1 is parked.
