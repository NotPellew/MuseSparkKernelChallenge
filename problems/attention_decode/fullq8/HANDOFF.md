# fullq8 lane — full-layer q_len 8 attention (`attn_kernel<8, true, 0>`, the flat kernel) — HANDOFF

Owner: Opus implementation sub-agent (started 2026-10-28 09:43 UTC). Yannic approved hard-kernel work.
Scope: only the flat q_len 8 kernel (full layer, batch > 1: verify 16 / verify 32 full). Sliding shapes = Kimi's lane
(`../sliding/`); nothing here touches the per-request or sliding kernels. Git read-only. Never submit or withdraw.
Attention okc checks used by this lane: **0 / 2**.

## STATUS (2026-10-28 10:51 UTC): round closed, NO candidate qualifies — nothing frozen, no check, no submit

Phase 0 shows the flat q_len 8 kernel is producer/memory-bound (load-only path = 93–96 % of hard3's time). All
three Phase 1 changes were measured and none passes the A/B: PV defer REJECTED (screen +1.6 %), producer
page-index prefetch pf2 NOISE + per-shape loss / pf3 REAL LOSS, upstream W0 uneven split REAL LOSS (1135 / 1170)
/ NOISE + per-shape loss (1100). hard3 stays as is. KB rows A-FQ8-* in dev/kb/attention_decode.md.

Where the remaining time is (MEASURED, b32 full q8, 181 µs): the load path itself (173 µs = 3.87 TB/s on the dev
box vs ~4.45 TB/s bulk copies). What could still move it is on the load side, not the softmax/MMA overlap: e.g.
more bytes in flight per SM (a 5th stage needs ~16 KB of shared memory reclaimed: 4 stages already use ~108 KB per
CTA × 2 CTAs), or a different gather (TMA row gather lost upstream, A-28). Both are larger redesigns (UNTESTED).

Base: `../rebase/cand_vj_hard3.py` md5 `8c222e4322b21dd8276caeada0aea432` (vjeux Apache-2.0 + K2), judge 2.5948×.

## Files

- `make_lab.py` → `lab_fq8.py`: hard3 + off-by-default lab hooks (FQ_NOLOAD / FQ_NOCOMP / FQ_NOEXP / FQ_STAMP /
  FQ_PVDEFER), own load_inline name. MEASURED (local nvcc 13.4, sm_90a, cuobjdump): the no-flag build is
  SASS-identical to hard3 for `attn_kernel<8, true, 0>` (12,851 lines, 0 diff).
- `devcompile.py`: local device-only compile of the flat q8 kernel (registers / spills / ptxas C751x).
- `phase0.py` (+ `job_build.sh` CPU lane, `job_phase0.sh` exclusive): ablation timing, clock stamps, ncu full set.

## What the source says (MEASURED by reading hard3; line numbers are hard3's)

- Flat q8 = 2 CTAs/SM × (2 consumer warpgroups, one per KV head, + 1 producer warpgroup) = 384 threads, setmaxnreg
  consumers 104 / producers 32 regs, 4 stages × 16 KB (K+V), cp.async row gather by producers, `W0_L8=1135` uneven
  key split between the two CTAs of an SM (the lower blockIdx wins the warp schedulers).
- Per tile per consumer warpgroup (PK2 / LSYNC / PVSPLIT=1 path, lines ~3100-3660): full-wait → QK^T wgmma (SS, 2×
  m64n64k32 e4m3) → V transpose (2 ldmatrix.trans + 8 PRMT + 8 STS per thread) → wait<0> → empty arrive → 32 FFMA +
  32 MUFU.EX2 + e4m3 packs → fence.proxy.async + warpgroup bar → PV wgmma (RS, 2× m64n72k32) → **wait<0> at the tile
  end** (`OKC_PVSPLIT 1`: "no wgmma in flight across the loop edge", to avoid ptxas wgmma serialization).
  So inside one warpgroup QK latency, softmax and PV latency are strictly serial; overlap only comes from the 4
  consumer warpgroups co-resident on the SM.
- Already tried upstream (vjeux comments): `OKC_TURN` (the heads' warpgroups alternate the exponential phase = the
  ping-pong idea) **+1.3% slower**; `OKC_F2` (1 CTA/SM, two streams per head) slower; `OKC_PTR` (producers build V^T)
  much slower; `OKC_EXPPOLY` (exps on the FMA pipe) slower, "issue-bound"; `OKC_STSM` +0..1.5% slower;
  `OKC_TMAPG8` ~+0.7% slower. KB A-29: FA3 ping-pong on WV9 REJECTED. → explicit WG ping-pong is not re-tried here.
- FA3-style "issue QK(i+1) before softmax(i)" needs a second 32-register S accumulator: 104-register consumers are
  already at ~96-104 live (s 32 + o 32 + lacc 4 + P 8 + addresses) → not feasible without a different register split.
- CLAIMED (my arithmetic, unmeasured): MUFU alone is ~43 % of b32 full q8 kernel time (2.6 M keys × 2 heads × 64 rows
  = 327 M ex2 at 16/clk/SM × 132 SMs × 1.98 GHz = 78 µs of 181 µs). Phase 0 measures this.

## Phase 0 — MEASURED, H200 job 0341 (10:14-10:15 UTC, rc 0, 1980 MHz locked; results/phase0.json, results/ncu_*)

Single process, 30 interleaved cold-L2 graph replays per variant, medians (µs). A/A (base2) 1.003. Ablations give
wrong results by design (timing only).

| variant | b16 full q8 | ratio | b32 full q8 | ratio | what it removes |
|---|---:|---:|---:|---:|---|
| base (= hard3) | 99.46 | 1 | 181.30 | 1 | — |
| base2 (A/A) | 99.57 | 1.003 | 181.65 | 1.003 | — |
| nocomp (load only) | 92.37 | 0.930 | 173.44 | 0.957 | every consumer op except stage wait/release |
| noload (consumers only) | 75.74 | 0.762 | 135.42 | 0.747 | the K/V copies |
| noload2 | 75.10 | 0.756 | 135.09 | 0.747 | + page-index loads |
| noexp | 94.94 | 0.955 | 176.22 | 0.973 | the 32 MUFU.EX2 per thread per tile |
| notr | 97.20 | 0.978 | 178.53 | 0.984 | the V transpose |
| noexp+notr | 94.38 | 0.950 | 175.44 | 0.967 | both |
| pvd2 (candidate) | 101.04 | **1.017** | 184.02 | **1.016** | — (PV wait deferred) |
| stamp (probe) | 102.70 | 1.035 | 187.02 | 1.032 | — (instrumentation cost) |

Consumer phase stamps (cycles per tile per consumer warp, b32; b16 within 2 %):
wait_full 275 (15 %) · QK^T issue + V transpose + QK wait + release 303 (17 %) · exponentials + pack + offset test
831 (46 %) · V^T fence + warpgroup barrier 228 (13 %) · PV issue + wait + tail 172 (10 %); sum 1809. The
higher-blockIdx CTA of each SM spends +150 cycles/tile in the exponentials and waits 75 fewer for data (it loses the
schedulers, as vjeux's W0 note says).

ncu full set, b32 (results/ncu_base_s1.*): DRAM 74.7 % of peak (3.59 TB/s under ncu), issue slots 53 %, XU pipe
53 %, tensor 27 %, LSU 21 %, shared-store bank conflicts 736 k (18 % of store wavefronts). Warp-stall samples
19,324: long_scoreboard 4,887 — of which **2,353 on one producer instruction** (`MOV R23, R16`, the first use of
the page index loaded one tile earlier: the producer waits for its page-index LDG) — wait 3,491, barrier 3,197
(1,129 on the end-of-segment barrier; 1,100 on the warpgroup barrier before the PV wgmma), producer empty-barrier
spin 1,279, consumer full-barrier spin ~780, MUFU mio_throttle ~250.

**Reading (MEASURED numbers, my interpretation):**
- The kernel is producer/memory-bound: the load-only path alone takes 95.7 % (b32) / 92.9 % (b16) of the base
  time. All consumer work (softmax + MMA + transpose) costs only 7.9 / 7.1 µs on top, and the consumers alone run
  in 75 % of the time. **Overlapping softmax with MMA can recover at most those 4–7 %, and the CLAIMED +4–6 % from
  ping-pong is therefore its ceiling, not an expectation.** The exponentials account for ~2.7–4.5 % and the
  transpose ~1.6–2.2 %.
- The producer's loss is visible in ncu: it stalls on its own page-index load (prefetched only one tile ahead) as
  often as it waits for a free stage. The load-only ceiling (173 µs = 3.87 TB/s at b32) is below the 4.45 TB/s
  measured elsewhere.

## Phase 1 verdicts

- **pvd2 (PV wait deferred across the tile edge): REJECTED (screen).** +1.6 / +1.7 % slower on both shapes vs A/A
  0.3 % (0341, one process, 30 reps; the 5-block A/B 0346 was stopped after Phase 0, per the plan). Mechanism: wgmma
  groups retire in order, so the post-transpose wait for QK(i) also waits for PV(i-1); the stage-empty arrive (after
  that wait) is delayed, and the producer is the bottleneck. Not retrying without a way to release the K/V stage
  before PV(i-1) retires.
- Explicit warpgroup ping-pong: not built (vjeux OKC_TURN +1.3 %, KB A-29, and the 4–7 % ceiling above).
- **pf2 / pf3 (producer page indices 2 / 3 tiles ahead, registers): pf2 NOISE with a per-shape REAL LOSS,
  pf3 REAL LOSS — both NOT ADOPTED.** H200 job 0365 (`multiarm.py`, 5 independent blocks × 20 interleaved reps,
  8 full q_len 8 shapes, A/A base vs base2 ±0.45 %, results/ma_pf/): pf2 geomean 1.0033 [1.0014, 1.0053] NOISE,
  batch 2 ctx 100k REAL LOSS 1.0131; pf3 1.0114 [1.0067, 1.0161] REAL LOSS (b16 1.0095, b2 1.0304, b24 1.0101,
  b64 1.0078, b8 1.0167). Load-only arms: nocomp 0.9193 vs nocomp_pf3 0.9244 — the deeper prefetch makes even the
  pure load path slower, so the producer's page-index stall in ncu is a symptom of a bandwidth-bound producer
  (it waits either for the index or for a free stage), not its limit. Earlier lab notes on the same files: Lab FQ_PFD; clean
  `cand_fq8_pf2.py` md5 `3b9377d74a985045a049eb9a55adad64`, `cand_fq8_pf3.py` md5 `61952e60f8a56578c2acbb6b03f3b4ae`
  (each SASS-identical to its lab build; 19/20 instantiations SASS-identical to hard3, only attn_kernel<8,true,0>
  differs; 0 spills; SETMAXREG kept; pf1 lab == hard3 SASS).

## Phase 1 candidate notes (PV defer, rejected)

- `FQ_PVDEFER=2`: drop the tile-end PV wait; the existing post-transpose wait<0> retires PV(i-1) together with
  QK(i) (settling o / lacc there). PV latency then overlaps the loop tail, the next stage wait, the QK issue and the V
  transpose. V^T is already double-buffered; P / o / lacc are not touched before that wait. MEASURED (local 13.4):
  0 spills, no C7514/C7515. (`FQ_PVDEFER=1` = keep the wait<1> before the transpose: ptxas **C7514 serialization** →
  dropped.)

- `make_cand.py` → `cand_fq8_pvd.py` (md5 `8aad3bc1644db99f1bda626af24cb092`): hard3 + `OKC_PVDEFER 1` only (constexpr
  `DEFER`, three sites), load_inline name `okc_attn_fq8pvd`, Apache header kept, every fence kept.
  MEASURED (local nvcc 13.4, cuobjdump, all 20 instantiations): 19/20 `attn_kernel` instances SASS-identical to
  hard3; only `attn_kernel<8, true, 0>` differs, and it is SASS-identical to the lab pvd2 build. Per tile the
  hard3 `DEPBAR.LE gsb0 0x1` (before the transpose) and the tile-end `DEPBAR.LE gsb0 0x0` are gone; the single
  post-transpose `DEPBAR 0x0` retires PV(i-1) + QK(i). 0 spills.
- Harnesses: `ab_fq8.py` (block A/B + A/A, abstat; sets full8 / full8s / scored), `gate_fq8.py` (reference /
  >= 2000 changing-input soak vs hard3 / sanitizer shapes with several tiles per CTA), `job_*.sh` wrappers.

## Box jobs (okc-h200p)

- 0340 build: failed rc 127 (queued before the sync landed). 0342 rebuild: BUILD_OK all 10 variants (judge image,
  CUDA 13.0), 09:54-09:56 UTC.
- 0341 phase0 (exclusive): ablation times + stamps + ncu full (base, pvd2; b32, b16).
- 0344 build cand + hard3 + A/A copy (CPU). 0345 cancelled (queued before a fixed sync). 0346 A/B pvd: stopped
  (--force) at 10:16 after Phase 0. 0347 gate pvd: stopped. 0348 sanitizers: ran, but INVALID (filter syntax
  `regex:` instead of `regex=`; job_san.sh fixed).
- 0357 failed in 9 s (my bug: reference check on the wrong-by-design nocomp arm); 0365 = the rerun (10:43-10:46 UTC).
- 0368 build w0 / pf3w0 (CPU). 0370 multi-arm screen (10:47-10:50 UTC, results/ma_w0/): upstream `OKC_W0ENABLE=1` (uneven key shares of the two CTAs
  per SM; vjeux left it off) at W0_L8 1100 / 1135 / 1170.
- 0356 build pf variants (CPU). 0357/0365 multi-arm block screen (`multiarm.py`, 5 blocks × arms base, base2, pf2, pf3,
  nocomp, nocomp_pf3; full8 shapes; abstat per arm vs the base/base2 A/A).
