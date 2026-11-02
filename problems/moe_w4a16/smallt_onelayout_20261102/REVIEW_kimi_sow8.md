# Kimi quick pre-check review (G3) — SOW8

Reviewed 2026-11-02 12:30:39 UTC.

## Verdict: CLEAN (OK to check)

Target: `problems/moe_w4a16/smallt_onelayout_20261102/cand_sow8_v1.py`

MD5 verified before review and again before writing: `02e52881bb595e0d2dee904410b5e930`.
Base MD5 verified: `4e48974e59cfeb27bda5ba43813d6986`.

## Blockers

None found.

## Checks performed

- **Unsound-diff / dispatch:** the base-to-target diff is additions-only (683 additions, zero deletions). The live timed function selects SOW solely on `M <= SOW_MAX_M`, with `SOW_MAX_M = 8` (`cand_sow8_v1.py:6597-6599`, `6779`). M >= 9 reaches the unchanged base extension and chunk loop (`cand_sow8_v1.py:6600-6604`). The final context-binding wrapper still forwards to that function (`cand_sow8_v1.py:7498-7503`). The candidate AST parses without executing device code.
- **One layout:** prepare retains the base's two physical WGS banks, with the existing aliases and no additional code/scale allocation (`cand_sow8_v1.py:6441-6455`). SOW builds tensor-map views directly over `w[12]` and `w[13]` (`cand_sow8_v1.py:7393-7394`); the only new persistent allocations are counters and activation scratch (`cand_sow8_v1.py:7440-7446`). The bank-size checks bind each compiled scale regime to the actual bank (`cand_sow8_v1.py:7385-7386`).
- **Numerics:** SOW uses the base DQ7 bit decode and FP32 BF16-MMA accumulation (`cand_sow8_v1.py:6918-6930`, `7230-7249`). SC6, plain-PRMT, and exact generic-LUT scale decoding match the base WGS formulas (`cand_sow8_v1.py:7197-7220`). Gate and up are separately BF16-rounded before SiLU, and the SiLU product is stored as BF16 (`cand_sow8_v1.py:7072-7081`). GEMM2 is BF16-rounded before multiplication by the BF16-rounded `1 + post_norm_w`; weighted y and its square partials remain FP32 (`cand_sow8_v1.py:7084-7108`). The final pass uses fixed-order square reductions and FP32 route accumulation before one BF16 output store, with no floating-point atomics (`cand_sow8_v1.py:7260-7297`).
- **Async protocol:** mbarriers are initialized before the all-thread join, with the mbarrier-init and initial async-proxy fences present (`cand_sow8_v1.py:6965-6974`, `7022-7025`). Each weight slot is consumed into registers, followed by a shared async-proxy fence, warp join, and only then the slot-free arrival (`cand_sow8_v1.py:7222-7225`). The partial ring has symmetric ready/free barriers, and the helper consumes partials into registers before releasing a buffer (`cand_sow8_v1.py:7058-7067`, `7252-7255`). The sm_90a preflight reports zero LDS-after-arrive and zero in-flight arrivals for all three SOW builds.
- **Cross-CTA readiness / replay:** every CTA participates in launch-parity selection before any work-dependent return (`cand_sow8_v1.py:6980-6984`). Block 0 clears only the opposite parity's counters (`cand_sow8_v1.py:7037-7040`). Per-job credits cover exactly the CTA's assigned unit interval and are release-published after the warp's stores (`cand_sow8_v1.py:7111-7127`); phase-B and final consumers use acquire waits (`cand_sow8_v1.py:7167-7169`, `7263-7266`). Ordinary graph replays are stream-ordered, and this candidate has PDL disabled (`cand_sow8_v1.py:237-241`). Per-layer state owns its counter/scratch set; no first-layer-keyed weight metadata is cached.
- **Empty work / residency:** zero local routes produce zero units, yet every CTA still initializes parity/routing state and the compute warps write exact-zero outputs. Empty per-CTA ranges skip both unit loops without participating in a grid barrier, so they cannot strand a barrier peer. Work and final items are partitioned by `gridDim.x`, including grids smaller than the SM count. Cross-CTA spins are protected by checked occupancy and a checked cooperative launch (`cand_sow8_v1.py:7407-7434`). Source arithmetic gives 128,032 bytes (SC6) or 131,104 bytes (plain) of dynamic shared memory at NS=3, within H200's per-block limit.
- **Rules / receipts:** no new host synchronization, input-value branch, output cache, second weight layout, or prepare-time input-derived cache was found. Tensor descriptors are built from persistent weights and current-call metadata; fresh x/routing/weight inputs are read on every launch. The embedded SOW payload matches `sow_src.py` except for that source file's one leading newline. `compile_sow_v1.preflight.{log,json}` passes the exact candidate payload for SC6, PRMT, and LUT on sm_90a (149/156/155 registers, no spills); `cand_sow8_v1.preflight.{log,json}` confirms identical WGS device code to the base. Local receipts report 192/192 cases passing across the three regimes, 1,152 queued graph replays with zero mismatches, and 216 PDL replays with zero mismatches. The separate quick soak reports 200/200 queued replays passing at each of bs1 and bs8.

## Residual risks

- The exact target has not executed on H200. The production NS=3, 132-CTA configuration, actual cooperative occupancy, TMA behaviour, latency, and judge wall time remain unverified; local execution used sm_120 with NS=2 and 70 CTAs.
- Static review and the local smoke tests do not prove race freedom. The required H200 2,000-queued-replay-versus-synced soak per scored shape remains necessary before any submit; the reported 200-replay bs1/bs8 quick soak is not a substitute.
- Local numerical results are supportive rather than judge evidence: worst reported relative L2 was 4.6913e-3 against the 1.5e-2 bound, across the tested distributions and special routes.
- Individual compilation is measured, but whole prepare plus all judge compilation was not timed end to end. The added SOW build is about 7-8 seconds per scale regime in the compile receipt, so no prepare-timeout concern is evident from the source.
- Decode/serving PDL integration and any cross-layer scratch-sharing scheme still need their own H200 validation; this standalone candidate runs with PDL off.
