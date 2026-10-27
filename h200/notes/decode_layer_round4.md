# decode_layer round 4 (decode_layer agent, 2026-10-24 from 08:20 UTC)

Folder: `h200/candidates/decode_layer/round4/` (pinned copies; sources and tools in `problems/decode_layer/` and
`problems/decode_layer/r4/`). Board file before this round: cand_f1b_bf16nw.py 1.508x (scored run c1efc65a6ada4892).

## `10_cand_r3b_frozen.py` (= problems/decode_layer/cand_r3b_frozen.py) — judge check 5577091743c44664: **1.531x [1.508, 1.554]**
R3-2's file (lsk projections frozen from R3-1) + the cluster boundaries R3-2's lab adopted: attention boundary and FFN
boundary as 8-CTA cluster kernels (DSMEM row sums, PDL; Triton row_norm kept), plan cbnd (1, 0, 1, 1) at T<=32.
Per shape vs R3-2 (judge us): d1 s/f 99.3/108.0 -> 92.7/103.2, v1 s/f 151.5/164.5 -> 142.3/153.5, d32 s 215.9 -> 210.5;
d16/v16/v32 within the per-run routing noise. sm_90a SASS: only weight loads precede ACQBULK in the boundary kernels.
Next submit candidate if: nothing better passes today (it beats the board 1.508x by +1.5%).

## `_tune4_cand_r4_tune.py` (= problems/decode_layer/cand_r4_tune.py) — judge check 7c5a10739db4411d (sweep): **1.626x [1.602, 1.651]**
10_ plus:
- MoE: the MoE track's round-8 kernels (cand_r8_f1cpa.py, board 1.636x; pinned r4/ms_snapshot_r8.py): lean build,
  BF16 post-expert-norm weight, K3 y loads after griddepcontrol.wait, cp.async weight ring at T128/256 (r4/make_r8.py).
  K1 stays PDL-launched after the pre-expert RMSNorm (k1pdl): sm_90a SASS shows only ids + weight loads (incl. LDGSTS
  for the ring) before ACQBULK in every K1/K2 variant, x/inter/y loads after it.
- Attention: the attention track's SL kernel (cand_r3_frozen_sync.py, WITH the __syncthreads after
  cp.async.wait_group) as a layer attention route for sliding layers (plan key sl; table = attention's frozen r3 table,
  span-guarded; heuristic + batch caps elsewhere). SL is launched without PDL. r4/patch_r4.py.
- In-prepare A/B (adopting, margin 0.3%): TUNE3C (lsk PDL modes 2/3 at T<=32; cuBLAS on transposed pooler/unpooler
  copies at T128/256), TUNE4 (SL on/off + cluster-config alternatives per sliding bucket); LAB only: MoE r8 ring vs the
  r2-era variants at T128/256; STG rows (stage attribution).
Local: tests/scored/nearby ALL OK with SL forced (graph replay); 12 sliding shapes x 100 judge-like replays (graph
captured once, fresh inputs, L2 flush, reference check every replay) 0 bad; compute-sanitizer racecheck 0 hazards on
sl_kernel / moe_gemm (incl. the cp.async ring at T128) / moe_combine / attn_bnd / ffn_bnd.

## `20_cand_r4_guess.py` (UNMEASURED guess; = problems/decode_layer/r4/cand_r4_guess.py)
_tune4 file with no sweeps: MoE r8 + SL on buckets 1/8/16/32/128 (attention track's table; T256 keeps FA3 hyb).
Use it on the H200 only until the frozen file from 7c5a1073's [plans_r4] exists (r4/freeze_r4.py).

## `30_cand_r4_frozen.py` (= problems/decode_layer/cand_r4_frozen.py) — judge check 222aae4a2cec4a42: **1.622x [1.598, 1.647]** (content_hash MATCH) — SUBMIT CANDIDATE
The exact frozen file of 7c5a1073's adopted plans (r4/freeze_r4.py): SL on T1 (n16), T8 (n16, 16 warps), T16 (n8),
T32 (n8), T128 (n4, 16 warps); T256 keeps FA3; unpooler lsk PDL mode 2 at T1/T8; cuBLAS on transposed pooler/unpooler
copies at T128; MoE r8 table. Per shape in the sweep run (judge us): d1 88.6/99.5, d16 160.3/247.7, d32 205.9/373.5,
v1 139.1/153.5, v16 357.7/488.8, v32 499.1/758.4 (sliding/full).
Next submit candidate if: 222aae4a passes at >= ~1.60x (expected ~1.62x). H200 duel: 30_ vs 10_ on the 12 scored shapes.

## `_tune5_cand_r4b_tune.py` (= problems/decode_layer/cand_r4b_tune.py) — judge check 74bc283e541c4ad3: **1.623x [1.599, 1.648]**
30_ + SL with PDL (r4/patch_slpdl.py): the KV-cache tiles (inputs only) are issued before griddepcontrol.wait, all qkv
reads after it (cp.async / asm volatile ld.global.cg; sm_90a SASS checked). TUNE5 A/B per SL bucket: base / sl_pdl /
sl_pdl + qkv lsk PDL mode 2 (qkv triggers its dependents at once so SL's CTAs stream the KV cache during the qkv GEMM)
/ qkv mode 2; T1: lsk o; T256: PDL on vs off, + SL n8 with PDL. Local: tests/scored/nearby ALL OK (sl_pdl forced), 100-replay stress with the early
trigger 0 bad, racecheck 0 hazards; 5070 Ti in-sweep T1s -2 us for sl_pdl + qkv mode 2.
Freeze with `python problems/decode_layer/r4/freeze_r5.py cand_r4b_tune.py <log> <out> <job>`.
In-sweep (H200) adoptions: SL+PDL with qkv PDL mode 2 at T1 (sliding 65.7->63.6 us), T8 (136.6->134.7), T16 (188.6->186.8);
SL+PDL at T32 (199.0->196.1); T128 unchanged; T256 PDL on (510.8->503.8). Lost: lsk o at T1, SL n8 at T256.

## `40_cand_r4b_frozen.py` (= problems/decode_layer/cand_r4b_frozen.py) — judge check e284fd065f2d4f09: **1.626x [1.602, 1.651]** (content_hash MATCH) — PROPOSED SUBMIT CANDIDATE
The exact frozen file of 74bc283e's adoptions (r4/freeze_r5.py). Expected +0.5-0.8% over 30_ (in-sweep), i.e. within
the judge's per-run routing noise (+-1.5%).
Next submit candidate if: e284fd06 >= R4-3's 1.622x, or a same-session H200 duel 40_ vs 30_ on the 6 sliding shapes
shows 40_ faster (expect -2 us at d1s/v1s/d16s, -3 us at d32s) with the full shapes within noise. Otherwise 30_ stays.
Judge us (s/f): d1 86.2/100.5, d16 174.6/261.1, d32 203.0/375.4, v1 134.0/151.2, v16 341.1/486.8, v32 490.7/763.5.
vs 30_ (222aae4a): d1s 88.6 -> 86.2, v1s 137.8 -> 134.0 (the SL-PDL buckets), d16 s/f +12/+21 us on an unchanged d16f
plan (per-run router weights). On the H200: duel 40_ vs 30_ (6 sliding shapes, 60 reps) to confirm the -2..-3 us.

## `41_cand_r4c_frozen.py` (= problems/decode_layer/cand_r4c_frozen.py) — judge check c853a7a6f2624424: **1.618x [1.594, 1.643]** (13/13, content_hash MATCH) — SUBMIT CANDIDATE
40_ with the pre-submit review's m1 cleaned up (r4/patch_r4c.py): the unused mega/SSQ post-norm-weight path that the
MoE r8 snapshot brought back as FP32 (`const float* nw`, `__ldg(a.nw + row)`, host `nw.data_ptr<float>()`) is ported to
BF16 again, exactly as in the board file cand_f1b_bf16nw.py. No FP32 post-norm-weight code is left. The sm_90a SASS of
the MoE module (10 moe_gemm variants + 2 combine) is IDENTICAL to 40_, so timing and numerics are 40_'s; local
tests/scored/nearby give bit-identical errors, 26 shapes x 100 judge-like replays 0 bad.
Next submit candidate if: c853a7a6 passes 13/13 at ~1.62x (same kernels as 40_) -> prefer 41_ over 40_ (cleaner file).
On the H200: no separate measurement needed (device code identical to 40_).

## H200 plan refresh (2026-10-24 ~14:20 UTC, plan `next`, h200/PLAN_NEXT.md)
Board file = `41_cand_r4c_frozen.py` (h200/BOARD.json, scored ebcf905a 1.632x). Next-session items:
`decode.nx.nearby.board` (anchors d1s / d32s + 6 nearby + T33 / T64 (64 bucket: cuBLAS, no SL, never scored) / T160 full
verify / T1 ctx 150K), `decode.nx.lab.chain_tax` (NEW, research T2), `decode.nx.ncu.board_multi` (0,4,8,11),
`decode.nx.nsys.board_d1s`, `decode.nx.calib.board`, `decode.nx.coldcompile.board`.
Note from the board profile: the layer still runs the MoE **r8** kernels (moe_gemm K1/K2 150-224 us at v16/v32), while the
MoE board moved to r11 (x staged in a smem ring, 1.677x vs r8's 1.636x): porting the r11 snapshot into the layer is a
code item for the decode track (the rental's two ncu multis compare r8 in-layer with r11 standalone).
New microbenchmark (lab only):
```
438b979bb82ef2a59715fec40fbe3b1c1f833a29a387dd04af731d264d7c630d  ../lab/chain_tax.py  (d1s weight chain, 7 dependent GEMV stages / 187 MB: plain, PDL, PDL + 32/64 KB pre-stage
    before griddepcontrol.wait, persistent megakernel with grid barriers; iso per stage; METRIC h3 / h7 verdicts.
    Local 5070 Ti: outputs bit-identical across variants, racecheck / synccheck / memcheck 0, sm_90a SASS: only weight
    LDGSTS before ACQBULK, x loads LDG.STRONG.GPU after it; 19 s per run)
```
