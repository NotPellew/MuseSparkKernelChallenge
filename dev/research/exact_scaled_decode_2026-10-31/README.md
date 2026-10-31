# Exact scaled FP4 -> BF16 decode (astra.md:232-238 "change the arithmetic basis"): CPU milestone 1

Owner: Sonnet 5.5 implementation sub-agent, 2026-10-31 (started 11:22 UTC; written by 11:45 UTC).
Scope: CPU only. No H200/SSH/queue/okc/git/install/download/message, no GPU job, no candidate import or generation, no ALLOWED_BASES entry, no KPERM3 / base / board / shared-KB / mailbox / ledger edit.
Owned: this directory and `dev/kb/exact_scaled_decode_2026-10-31.md`. Reproduce everything: `./run_all.sh` (CPU; one global nvcc slot for the compile).

## Verdict (read this first)
1. **Current arithmetic is proved bit-exact on the accepted domain** (scale bytes 0x08..0x7E, all 16 FP4 codes, base per-step loop AND KPERM3 scale-sharing loop, through the candidate's own packer): every A-fragment half equals the independent oracle `bf16(e2m1 * e4m3 * 2^-62)`, signed zeros included; no non-finite value; 17 + 2 mutation/layout controls all rejected.
2. **An exact two-base direct sequence exists (Sequence B, `seq_b.py`)**: bit-identical A-fragments to the current path for all 16 codes x all 256 scale bytes through the same packer path (+12 mutation controls rejected). It uses bases `s` and `1.5 s`, exponent adds for the powers of two, a per-scale PRMT register table, and OR for sign.
3. **It is NOT competitive.** MEASURED (static SASS, judge nvcc 13.0, sm_90a, compile only): decode ops per 256-K stage per thread **391 (B) vs 223 (current KPERM3) vs 247 (current base)**; ALU-class ops 308 vs 116; IMAD 70 vs 42; HMUL2 4 vs 64. B removes 60 HMUL2 and adds 168+60 = ~228 integer ops (net +168). Tables need ~8 live registers per k16 step (32 for the four steps KPERM3 shares across load groups) in a kernel with a 96-register budget (C7512 serialization risk). B cannot beat the current loop under any pipe-rate assumption that gives an ALU op a cost >= 1/4.8 of an HMUL2 (derivation below). Gather, wgmma count and K order are untouched (B re-encodes the nibbles inside each word only).
4. **Single-base arithmetic variant A (bases s and 1.5 s by integer add/IMAD, zero by mask): not built.** Derived >= 8 integer ops per output register (about 4x the current 2.25 dq + 1 HMUL2) because the zero code and the 0.5 subnormal irregularity need a mask/select that `HMUL2` gets free from IEEE semantics. DERIVED, not measured.
5. **No GPU fixture and no H200 spec was written**, because the proof does not support a hardware A/B (B is exact but larger in every integer pipe). This is not "the direction is impossible": see "What would change this".

## Source pins (full hashes)
| tag | path | md5 | sha256 |
|---|---|---|---|
| BASE (known NEEDS_FIX full candidate; arithmetic extract only) | problems/decode_layer/stack/stack10r/cand_stack10rnx2w.py | ae0e81fbe59dafdd818c769df12174a2 | efb2d91fc4e5d1068fc95b2adee710208597cb3ae0a759d12d43f94cb0ece331 |
| KP3 (KPERM3 fixture, reference only) | problems/decode_layer/kperm3_portable/fixtures/FIXTURE_cand_stack10rnx2w_kperm3.py | 55bf2f5e558b5e23ad86f328352cba82 | 735c6b385a4b2e7b2b9105b17c9922deddc58489aa442e2443ef65de339cffb7 |
| SERV (serving body) | problems/moe_w4a16/unitready/cand_push_c1b.py | 832a2eaefea0f102a92c17009a3010a7 | 4b63ce1528a88e722805d1ee8feac448f78c3d2720c0b9710558035d4f563c88 |
| idea | dev/research/ideas_visuals_2026-10-31/astra.md | 2572d63d0fb06fab229bcb094fefaccd | 2a6e21af06e04a07063165b59274723566be93f91fd4571dccb425ab5fba661c |
| review (defects kept out of claims) | dev/research/stack10rnx2_review_kimi_2026-10-31.md | - | 710ba439cd69b904f3301b25723a7809362fa1a45f7ef66709ae778e35e0acbb |
Our files: `SHA256SUMS` / `MD5SUMS` in this directory (README excluded from its own sums).

Kimi review F1-F6 are layout / fallback / J3-J1b gate / gluev2-switch defects. They do not touch dq4, bmul2, SCDK / sgp or the TWO62 epilogue, and no claim here depends on them. The proof covers only the PRMT-accepted domain (the WGS-only layout requires `_ma_scales_prmt_exact`); what a rejected-PRMT layer does is the (defective) fallback path and is NOT claimed.

## 1) Extracted arithmetic (receipts/extract_receipt.json; anchors unique)
Executed branch: `DQ7 = True` (py L9358) -> `_ma_ext` appends `-DOKC_DQ7=1` and `_moe_build` calls `_ma_ext` -> the `#if OKC_DQ7` body of `dq4` runs, the default `OKC_DQ7 0` and the lines before the branch are dead:
```
r0 = q & M;  r1 = (q*16u) & M;  r2 = __funnelshift_l(q,q,10) & M;                      M = 0x81C081C0u
r3 = ((q*64u) & 0x80C080C0u) | (__funnelshift_l(q,q,14) & 0x01000100u)                 -> e2m1 * 2^-126 (bf16 bits; |v|=0.5 is the subnormal 0x0040)
sw = js<2 ? scg.x : scg.y ; sb = (js&1)*2 ; k16c = 16u + p.zero (=16)
sgp = __byte_perm(sw, 0u, 0x4040u | sb | ((sb+1u)<<8)) * k16c + 0x5C005C00u              -> lo = e4m3(row g)*2^64, hi = e4m3(row g+8)*2^64 (bf16x2)
af0 = bmul2l(r0,sgp)  af1 = bmul2h(r1,sgp)  af2 = bmul2l(r2,sgp)  af3 = bmul2h(r3,sgp)  -> bf16(e2m1*e4m3) * 2^-62
epilogue: gsc = gs * TWO62 (constexpr float 2^62)  -> net exponent -126+64+62 = 0
```
BASE and SERV have byte-identical `bmul2`, `bmul2l`, `bmul2h`, `dq4` (sha256 in receipt). Base scale load: `scn = pc + 8192 + ((lg*4+wp)*8 + g)*8` per load group; KPERM3: `scs = pc + 8192 + (wp*32 + lane)*8` once per stage (the same sgp expression, ptxas CSEs the 4 pairs). Accepted-domain gate: `_ma_scales_prmt_exact` rejects any scale byte < 0x08 or > 0x7E in w13_sf / w2_sf (py L9231).

## 2) Exactness proof (receipts/prove_current.json, prove_current.log)
Independent oracle (`lib_exact.py`): nibble `s e1 e0 m` -> Fraction magnitude (e=0: m/2; else 2^(e-1)(1+m/2)); E4M3FN byte -> Fraction (bias 7, subnormal, NaN only at S.1111.111); value*2^-62 encoded to bf16 by a from-scratch exact encoder (raises if not representable); cross-checked against the repo `_NP_E2M1` table. It never calls the emulated ops. It builds all 254 non-NaN E4M3 bytes x 16 codes = 4064 exactly representable products (its encoder raises otherwise), i.e. it independently reproduces Astra's partial 4064-pair real-product check, as input evidence only. Emulation: u32 wrap IMAD/LOP/PRMT(`__byte_perm`, incl. replicate mode)/funnel-shift; bf16 multiply = float64-exact product + own RNE with gradual underflow, verified against torch-CPU bf16 multiply on 4,001,904 operand pairs (random + every decode operand x every accepted scale): 0 mismatches.
- **P2 per-register exhaustive:** 4 registers x 2 lanes x 16 codes x 4 k16 steps x 256 scale bytes through q-word -> dq4 -> sgp -> bmul2l/h with the candidate's own `_POS` bit map: 60,928 accepted-domain tests, 0 bad. Out-of-domain bytes classified: 70,144 tests, 68,608 wrong, 512 exact only by luck (code 0 / 8 x any scale = +-0).
- **P3 actual packed stream:** `_stored_pos`, `_pack_codes_nat`, `_wgs_copy` (and `_kperm_*`) are cut from the candidates by AST and exec'd alone (no candidate import). 256 rows (random row permutation) x 4096 K -> 16 stages x 4 warpgroups x 9216 B pieces; the stage loop is simulated with the exact CUDA offsets for the base per-step loop and the KPERM3 loop; every one of 2 x 1,048,576 A-fragment halves per tensor set is compared with the oracle of the LOGICAL (row, column, scale block k//16 or KPERM3-permuted column) it stands for. Coverage tensor `grid`: every (scale byte, code, position) combination; role coverage 32,768/32,768 (scale, code, register, lane) combos in both loops. Modes: grid, 4x random accepted, extremes (0x08/0x7E/...), zeros+signs. Result: **0 mismatches on 487,424 grid + 4,194,304 random + extremes + zeros_signs accepted elements per loop, 0 non-finite**; the out-of-domain part of `grid` mismatches (548,864 of 561,152) as expected, which is why the gate is load-bearing.
- **Finite/exceptional policy:** accepted domain only. Scale 0x00 (zero scale), 0x01..0x07 (E4M3 subnormal), 0x7F/0xFF (NaN), 0x80..0xFE (negative) all produce wrong values in the PRMT build (0 of 137 scale-inflation constants equal the oracle). E2M1 has no Inf/NaN; in the accepted domain every product is finite and exactly representable (<= 5 significant bits, exponent far from the ends), so rounding mode and NaN semantics never act. Signed zero: code 8 (-0) -> 0x8000, code 0 -> 0x0000, matches the oracle bitwise.
- **P4 mutation controls (all REJECTED in both loops, mismatch counts in receipt):** sign mask dropped / wrong sign bit; mantissa bit lost (breaks 1.5/3/6 and the 0.5 subnormal); `q*16 -> q*32`; r3 e1 source rotl 14->15; r2 rotation 10->11; scale constant 0x5C00 -> 0x5800 / 0x6000; multiplier 16 -> 32; lane swap on r0; row select bmul2l<->bmul2h; scale byte index sb+1 -> sb+2; js^1 for the scale index; scale word half ignored; packer: swap bits 6/7, swap sign bits 15/31, swap h0/h1 scale bytes; layout controls: KPERM3 loop on base pack and base loop on KPERM3 pack (902,351 / 902,686 mismatches).
- **P5:** TWO62 float32 literal == 2^62 exactly; bf16 0x0040 == 2^-127; net exponent 0.

NOT proved here (labels): CLAIMED hardware facts: HMUL2.BF16 consumes bf16 subnormal operands unflushed and `-0 * s = -0` on sm_90a. Evidence for them: SASS lowers the multiply to `HMUL2.BF16_V2` / `HFMA2.MMA.BF16_V2 ... -RZ` (cuda/ledger_kernels.sass); KPERM3's sm_120 device fixture reports base-vs-KPERM3 bitwise equality and reference_ok (`problems/decode_layer/kperm3_portable/receipts/fx_decode_rnx2w.json`, not re-run by me); the board candidates pass the judge with this decode. Nothing here proves barriers, wgmma, races, the epilogue accumulation range or any timing.

## 3) Proposed sequences and the stage ledger
Stage = 256 K, per thread: 4 uint4 code loads (16 words) + 1 uint2 scale load (KPERM3), 16 k16 steps = 16 words -> 64 A-fragment registers, 16 wgmma per warpgroup per stage (unchanged by every variant).

**Sequence B (exact; `seq_b.py`, CUDA in `cuda/ledger_kernels.cu::stage_B`)**
- once per k16 step j (shared by the 4 load groups): `sgq = PRMT(...)*16 + 0x1D001D00` (e4m3*2^-62 as bf16x2; the 0x3F00 exponent adjust is folded into the existing constant), `s15 = HMUL2(sgq, bf16x2(1.5))` (exact), 5 integer adds give `e1,e4,e5,e6,e7` (exponent +-0x80/+0x100, entries e0 = 0, e2 = sgq, e3 = s15), 8 PRMT (byte-lane gather) + 8 PRMT build the 8-byte LO and HI tables for row g and row g+8 (8 table registers).
- per code word (re-encoded at prepare: nibble bits[2:0] = magnitude index u (0,.5,1,1.5,2,3,4,6), bit 3 = a sign slot; same 32 bits per 8 codes): `t = w & 0x77777777`, `selh = t>>16`, 4 PRMT table lookups (LO/HI x row), 4 PRMT byte merges, 3 shifts + 4 LOP3 for the signs -> 4 af registers.
| per stage per thread (MEASURED static SASS, sm_90a, -O3, judge nvcc 13.0.88) | current base (per-step scale) | **current KPERM3 (the reference)** | Sequence B |
|---|---|---|---|
| decode ops (excl. LDG/STG/NOP/branch) | 247 | **223** | 391 (+168, +75 %) |
| HMUL2/HFMA2 bf16x2 | 64 | 64 | 4 |
| ALU-class (LOP3, SHF, PRMT, VIADD) | 128 | 116 | 308 |
| IMAD (incl. IMAD.SHL) | 54 | 42 | 70 |
| PRMT | 16 | 4 | 196 |
| registers / spills in the isolated micro-kernel | 40 / 0 | 32 / 0 | 40 / 0 |
| loads / HGMMA / K order / gather | same | same | same (no change to the KPERM3 coupled mapping) |
Compile: `cuda/ledger_kernels.ptxas.log`; SASS `cuda/ledger_kernels.sass`; histogram `receipts/ledger_sass.json`. The micro-kernel schedules js-outer with all 16 code words live, so its 40 registers do NOT transfer to the real stage loop (real loop keeps one load group of codes in flight to fit 96 registers at 544 threads).
Live-register ledger (DERIVED, real WGS loop): KPERM3 keeps cwg+cwn (8), scs (2), 4 sgp pairs (4), af double-buffer 2 x GS(2) x 4 (16), dq temporaries (~4) = ~34 of 96 for the decode, the rest is the wgmma accumulators and addressing. B must hold 8 table regs x 4 steps = 32 instead of 4 sgp -> ~62 for the decode (+28), or rebuild the tables every load group (x4 table cost = +288 ops/stage). Either way the 96-register / no-wgmma-serialization budget is the first thing to break. Not measured in the real kernel.
Pipe sensitivity (UNMEASURED rates; the SASS pipe classes are a CLAIMED mapping): with independent pipes the stage takes max(ALU * rA, IMAD * rF, HMUL2 * rH). B < current needs `308 rA < 64 rH`, i.e. an HMUL2.BF16 warp-instruction costing > 4.8x an ALU warp-instruction; with a single issue slot (1 instr/clk/SMSP) B is 391/223 = 1.75x slower. The in-source comments ("the ALU pipe the FP4 decode saturates", DQIMAD moved shifts to IMAD) say ALU is the scarce pipe, which is the pipe B loads most.

**Sequence A (single-base arithmetic, bases s and 1.5 s, not built):** out = sign | (Bq - 128 + 64 u'' + f' (D[m] - 64)) with zero masked; D[m] = bits(1.5 s) - bits(s) in {64,72,80,84,80,76,72,68} depends on the scale mantissa only. Needs per output register: 2 field extractions, 2 IMAD, a zero mask (>= 3 ops: lane-wise compare + spread) and the sign merge, so >= 8 integer ops per register (~32+ per word) against 2.25 dq + 1 HMUL2 = 3.25 now. DERIVED. The structural reason: HMUL2 gives, in one FMA-pipe op, the 1.5 factor, the exponent shift, the denormal-encoded 0.5 and exact +-0 zero; an integer rebuild has to pay for each separately.

M-DQ9 / closed items: B is NOT the CLOSED scale LUT (that is a 256-entry smem table indexed by the scale byte; B is a per-scale register table of 8 magnitudes built from bit arithmetic) and NOT a fragment repack (the KPERM3 layout is untouched), but it lands in the same cost class as the scale-LUT microkernel (61.0 vs 18.1 instr/word, moe_w4a16.md M-MATH-2026-10-30). Nothing here retries a CLOSED item as a candidate.

## What would change this (REVISIT)
1. A measured finding that the WGS stage is bound by HMUL2.BF16 throughput rather than ALU/issue (nsys/ncu pipe-utilisation on the real stage loop, not a duration). The in-repo evidence (M-FEED-PROBE: exposed math 7.5-10.5 us at bs>=32) says math is partly exposed, not which pipe; B only helps if the HMUL2 pipe is the limiter and the ALU pipe is idle by > 2.6x.
2. A cheaper table: e.g. tables for TWO adjacent k16 steps built from one s15, or a layout whose lookup needs no sign merge (sign slot fused into the PRMT replicate mode). The gather network (16 PRMT per step) is the largest single block (96 ops/stage); halving it still leaves B > current.
3. Anything that makes the zero/0.5 handling free (a B-side equivalent of the denormal trick) -- would also be the way to make A competitive.
None of these is a recommendation; they are the only places the arithmetic leaves room.

## If the root wants a hardware check anyway (not recommended; spec sketch only, nothing hash-pinned, nothing written as a fixture)
Stage-loop micro-kernel, not the MoE: `cuda/ledger_kernels.cu` k_cur_kp3 vs k_seq_b as A/B plus A/A, clean graph replays, supported-step P4 clock log, separate per-kernel nsys pass on BOTH arms, fresh results dir, fail-stop per-side path gate, closure pins (md5 of prereg + scorer + both cubins), per `h200/spec/RUN_TEMPLATE.md`, fresh Yannic GO, warm-up after restart. Question answered: pipe-utilisation per arm, not a speedup. Expect B slower; a null/negative result closes item 1 above with a measurement.
