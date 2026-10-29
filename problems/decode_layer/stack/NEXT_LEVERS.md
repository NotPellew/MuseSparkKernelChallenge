# Next decode levers on stack8b (f26366b8) — desk ranking, 2026-10-29 (Opus decode lane, CPU only, no builds)

Why: stack8b's okc check 84a55bace56e4e2c gave 2.1168x [2.0851, 2.1486], below the board row 2.1229 although the box A/B
says +1.16 % (paired CI low 1.08 %). v2bw4's own two judge draws differ by 1.3 %, so a promotable stack needs roughly
**+2.5 % vs v2bw4**, i.e. about +1.3 % MORE on top of stack8b. Every number below is ESTIMATED unless marked MEASURED.

## Score conversion (MEASURED spans of stack8b, job 0610; score = weighted geomean, weights 46 sliding / 16 full, sum 372)

% of score per us saved on one shape = 100 x w / 372 / span:

| shape | T | span us | %/us |   | shape | T | span us | %/us |
|---|---|---|---|---|---|---|---|---|
| d1 sliding | 1 | 75.2 | **0.164** | | d16 full | 16 | 229.3 | 0.019 |
| d1 full | 1 | 80.8 | 0.053 | | d32 sliding | 32 | 176.1 | 0.070 |
| v1 sliding | 8 | 101.0 | **0.122** | | d32 full | 32 | 321.2 | 0.013 |
| v1 full | 8 | 101.6 | 0.042 | | v16 sliding | 128 | 247.5 | 0.050 |
| d16 sliding | 16 | 138.8 | 0.089 | | v16 full | 128 | 335.2 | 0.013 |
| | | | | | v32 s / f | 256 | 318.0 / 481.6 | 0.039 / 0.009 |

Rule of thumb: **1 us on all four T <= 8 shapes = 0.38 %**; on the d16 pair 0.11 %; d32 pair 0.08 %; v16 pair 0.06 %;
v32 pair 0.05 %. +1.3 % therefore needs ~3.4 us on every T <= 8 shape, or the equivalent mix.

## stack8b per-kernel increments (MEASURED 0610, us; "o+pr" = o projection + fused pooler/router at T <= 8)

| shape | qkv | attn | o | b1 | pr | route | MoE | un | b2 |
|---|---|---|---|---|---|---|---|---|---|
| d1 s | 9.9 | 5.4 | 5.2 | – | 17.1 | – | 28.9 | 3.8 | 4.9 |
| v1 s | 9.9 | 8.3 | 5.2 | – | 19.0 | – | 49.8 | 3.9 | 4.9 |
| d16 s | 10.1 | 7.9 | 4.2 | 4.6 | 19.9 | – | 73.4 | 13.6 | 5.0 |
| d32 s | 11.5 | 10.0 | 4.8 | 4.7 | 14.5 + 5.0 | 4.0 | 103.3 | 13.8 | 4.5 |
| v16 s | 13.9 | 12.1 | 7.7 | 5.9 | 25.5 | 5.4 | 148.9 | 22.0 | 6.1 |
| v32 s | 18.1 | 15.3 | 9.4 | 10.2 | 31.7 | 6.6 | 192.2 | 25.8 | 8.7 |

(Full-layer shapes: same kernels, attention 11-188 us. Floors from kernel_map §2: pr 12.2 us, o ~3, unpooler16 ~10.5,
qkv ~5.9 / 7.5 at the single-kernel DRAM curve.)

## Ranked levers (central estimate first)

| # | lever | mechanism | shapes / us saved (ESTIMATED) | score % | risk | build cost |
|---|---|---|---|---|---|---|
| 1 | **_boundary2 fold at T <= 8** (O3 variant, sliced unpooler) | at T <= 8 f is non-zero only on 1024 columns: the fused kernel's routing warps already write s1 and can also write s2 = a2 s1 for columns >= 1024 and their sum of squares; the unpooler (128 CTAs, 8 columns each) writes per-(token, CTA) sum f^2; what is left is two per-token reductions and the hidden write. Needs one cross-CTA step: last-CTA-done (one CTA writes T x 8192 hidden: ~0.3 us at T1, ~2-3 us at T8) or a polled flag (b1px: 5.8 us at T1) | d1 -2.0..-3.0, v1 -0..-1.5 | **+0.4..+0.8** | HIGH (b1px lesson; the T8 tail may eat it; output norm needs a grid-wide sum by construction) | large (unpooler epilogue + glue + check) |
| 2 | **MoE WGS fast paths ported to decode T >= 32** (EG weight producer + Opus #1's final fast path / FINSS0) | standalone MoE: EG ESTIMATED -1 / -1.5 / -2.5 us at bs32 / 128 / 256; WGS final pass today 3.0 / 3.0 / 5.5 us (MEASURED 0547 / finx), fast path ~-1..-2 us | d32 -2..-3, v16 -2.5..-3.5, v32 -3.5..-4.5 | **+0.4..+0.6** | MEDIUM (gated by the MoE lane's own A/B; decode reuses the same build) | small for decode (port the MoE defines / source once the standalone A/B wins) |
| 3 | **L1: MoE combine folded into the unpooler at T <= 8** (kernel_map O7, KB moe LEAD L1, Opus #1's desk count) | unpooler CTAs read whole ŷ rows anyway: form m = sum (w / rho) ŷ in the unpooler prologue, the kernel boundary replaces the MoE's grid barrier + final pass | T <= 8: -0.8..-1.5 (no stage split of the 8.6 us MoE ramp exists; KB ceiling <= +0.7 %) | **+0.3..+0.6** | MEDIUM-HIGH (touches MoE + unpooler + numerics of the post-expert norm; L1b's concentration failure does not apply at T <= 8, but it is unmeasured) | large |
| 4 | **T = 32: fused pooler + router + consumer-side routing** (d32 has the two-launch pr 14.5 + 5.0, _route_split 4.0, _boundary1 4.7) | one fused launch at T = 32 (the MT = 2 instance exists, no routing warps: their registers are full) + top-8 in the MoE prologue (O2 consumer side: every MoE CTA reads 32 x 256 logits, CTA 0 writes ids) -> router launch ~-3 and _route_split ~-3.5 | d32 -5..-6.5 | **+0.4..+0.5** | MEDIUM (np2rr v1 showed producer-side routing on the tail loses; consumer side is new for decode) | large |
| 5 | **d16-specific routing spread** (the T 9-16 tail: pr 19.9 at d16 vs 17.1 at d1) | instead of one top CTA routing 16 tokens (4 per routing warp), CTAs c < 16 each route one token: their routing warps poll the second-level router counter with an epoch from a per-launch arrival counter (no consumer waits; the 128 fused CTAs are co-resident, the MoE cannot launch before all trigger) | d16 -1.5..-2.5 | +0.15..+0.27 | MEDIUM (a polling loop, but only in idle routing warps) | medium |
| 6 | o-projection O1 epilogue: stream-only parts before the wait | us rows, sum (a1 s)^2 and the zero rows depend only on the stream / weights: compute them in the o kernel's prologue (pre-wait), the epilogue keeps a-dependent parts. o incr is 5.2 vs v2bw4 3.9 us at T <= 8 | T <= 8 -0.3..-0.6 | +0.1..+0.2 | LOW | small (make_o1 variant) |
| 7 | T <= 4: packed 8-row fused instance (rows us0..us(T-1), ua0..ua(T-1); combine via shfl lane + 4T) | today T <= 8 uses the 16-row instance (o1b: fused +1.2 us at d1 vs v2bw4's 8-row) | d1 -0.5..-1.0 | +0.1..+0.2 | MEDIUM (new combine path, two instances) | medium |
| 8 | d16 _boundary1 via O1 at T 9..16 | needs the 32-row instance: no routing warps there -> _route_split returns (+4 us) and the 32-row pooler costs ~+2 us (enum m16 -> m32) | d16 net -1..+2 | ~0 / negative | HIGH | large — **not recommended** |

Sum of the central estimates of 1-7: ~+2.0..+3.0 % on top of stack8b, IF every lever lands; realistically half of them
do, so **no single lever closes the ~+1.3 % gap**, and a two-lever stack (e.g. 1 + 2, or 2 + 3) is the minimum.

## Closed / do not retry (KB)
- qkv fixed cost (~2.5-3.9 us over the curve on every T <= 32 shape): D-RF-QKSW (more warps / CTAs per SM lose),
  D-RF-QKSK (132 CTAs no gain), D-RF-RSWG (register-sourced WGMMA, desk +0.15-0.4 %, not built).
- PDL window / L2 self-prefetch of the sk2 kernels (D-RF-PF2: -0.8..-4.8 %); G-4 writer hints.
- Attention (single-phase lane closed, KB A-SP-*; REVISIT #7 only for a single-tile chain well under 0.5 us). Its share
  is large only on full-layer shapes, whose weight per us is 0.01-0.02 %.
- Pooler fold into the router, (1+w) into weights, L1b last-arriver MoE combine (concentration failure, M-FC-L1B).
- rw at T 9..16 (0587: REAL LOSS at d16, +2.5 us of pr).

## Suggested order (for Yannic's go)
1. Ask the MoE lane for the EG / final-fast-path A/B (lever 2); port to decode only after it wins (cheap).
2. Desk-model lever 1 with real numbers: stamp the unpooler + _boundary2 at T 1 / 8 (one lab job) to size the last-CTA
   tail before any build; the go/no-go is "T8 tail < 1.5 us".
3. Levers 6 + 7 are cheap stack-ons for the same build round (+0.2..0.4 % together).
4. Lever 3 / 4 only if 1 + 2 land short.

## 2026-10-29 ~11:05 UTC — lever 1 probe (MEASURED, job 0615): NO-GO
Last-CTA-done tail (one CTA: slot sums, s2 on 1024 columns, hidden for 8192 x T), median over 200 graph replays:
| T | threads | L2 hot | L2 cold |
|---|---|---|---|
| 1 | 512 / 1024 | 3.78 / 3.68 us | 5.31 / 4.42 us |
| 8 | 512 / 1024 | 14.46 / 8.93 us | 24.74 / 13.47 us |
Go criterion was a T8 tail < 1.5 us; today's _boundary2 incr is 4.7-4.9 us. Even T1's tail (3.7 us) eats the whole saving:
one CTA cannot move T x 8192 outputs fast enough, and a polled grid wait is ruled out (b1px). Lever 1 CLOSED.

## 2026-10-29 18:20 UTC: lever 5 (d16 routing spread) desk estimate: SKIP (below the +0.2 % bar)
- MEASURED (KB D-RF-NP2RR2B): v2bw4's pr at T16 is 19.5 us vs 16.3 us without routing work, so +3.2 us.
- MEASURED (same row, v2b8 at d16 with RR off): the router-first stage order alone costs ~+1.8 us of pr.
  - Spreading the routing over more CTAs does not touch that part.
  - The share a spread can address is therefore ~1.4 us (DERIVED). That is the tail of the top CTA's routing warps, 4 tokens each.
- Score per us (table above): d16 sliding 0.089 % + d16 full 0.019 % = 0.108 %/us.
  - Ceiling, if the whole 1.4 us goes away: +0.15 %.
  - Central ESTIMATE: ~1.0 us recovered (the polling of the second-level router counter and the per-launch epoch cost ~0.2-0.4 us), so ~+0.11 %.
  - Range +0.05..+0.15 %.
- Build: a cross-CTA epoch poll in the routing warps plus gates in both states (T 9..16 and the O1 states). The ESTIMATE is > 2 h.
- Both criteria fail (central < +0.2 %, build > 2 h): lever 5 is not built. REVISIT only if the router-first cost is removed first, which would move the bar.

## 2026-10-29 19:21 UTC: lever 5 REVISED by the ncu / nsys data (ncu_proj/ANALYSIS.md)
- MEASURED (0646 / 0647): pr's mean-SM cycles and DRAM bytes are flat over T. The busy-SM tail grows 1.97 -> 4.00 / 3.73 us (T1 -> T8 / T16).
- nsys exposed: +2.03 (T8) / +1.71 (T16) us vs T1. So the tail grows at T8 too, and T8 carries 0.164 %/us.
- Revised: spread the routing over CTAs at T 2..16. ESTIMATE realistic +0.28 %, best +0.52 % (was d16-only +0.11 %: SKIP).
- First step: per-CTA pr end stamps (SK2_DIAG=1, dg & 32 hook + a routing-CTA flag) at T 1 / 8 / 16.
  - GO if the last CTA at T8 / T16 is the routing / finalizer CTA and ends >= 1.5 us after the median CTA.
