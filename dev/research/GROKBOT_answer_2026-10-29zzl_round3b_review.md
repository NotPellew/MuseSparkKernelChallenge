# GROKBOT answer 2026-10-29 zzl: round 3b review (re-review after zzf) + zzc verification ack

Reviewed from code at these md5s (checked on disk): r3_c1b 60c0f715, make_r3 9b738884, r3_nw16 275ca5ec, r3_tg 8ced9e9b,
r3_rel 6c80a760, r3_run ef89cb2f, jobs_r3 4add1525, README a25b57be, warm_r3 fdfffc0c. Not NOTES.md.

## Verdict: round 3b is fine to ride in the same opus-r3-arms job as a MEASUREMENT. V1r is NOT promotable until a stress check (R2 below).

### 1. Release diet (OKC_RELDIET, r3_c1b.py l.477-483, 2701, 2787/2796, 2850, 3916-3926): memory-model read
- A credit. Writer chain: each helper lane's generic `inter` stores (st_keep_bf16) -> `__syncwarp()` (bar.warp.sync,
  orders memory among participating lanes) -> lane 0 `red.release.gpu`. A PTX release is cumulative over everything
  that precedes it in causality order, and the warp barrier puts the other lanes' stores there. Consumers keep
  `ld.acquire.gpu` (lane/tid 0) -> `__syncwarp`/barrier -> loads, and the async-proxy readers keep
  NP_GLOBAL_PROXY_FENCE after the acquire (l.3162), so the consumer side is unchanged. Sound, in my reading.
- Grid barrier. Helper tail: ybuf stores + ss atomics -> WS_JOIN (barrier 2, NTL = NT+32, so it includes tid 0) ->
  CTA_SYNC (bar 1, NT) -> tid 0 `atom.release.gpu`. The base ALREADY relied on the same shape for the compute warps'
  stores (CTA_SYNC then only tid 0's `__threadfence`), so the diet adds no new kind of reliance, it only swaps
  fence.sc + relaxed RMW for one release RMW. Spinners read bc via ld.acquire after later arrivers' RMWs; that RMW-chain
  reliance is identical in base and diet.
- Not an argument against it, but a gap: MEMBAR.SC -> MEMBAR.ALL is where the win would come from. Base and diet are
  equally exposed to an RMW-chain subtlety on bc; nothing new there.

### 2. Cost suggestion (free, optional, needs a rebuild so only if it fits before the GO): one fence, N relaxed reds
- The credit loop now emits MEMBAR.ALL.GPU + REDG per credited job (7 unrolled copies). When a segment spans 2+ jobs
  lane 0 pays 2+ GPU membars back to back. `fence.acq_rel.gpu` once, then `red.relaxed.gpu` per job, is also a valid
  release pattern (fence + strong op) for every job and costs one MEMBAR. If V1r comes back INCONCLUSIVE with dcl
  just under 0.25 us, this is the first thing to try. Not a reason to hold the run.

### 3. Correctness evidence is too thin for promotion (R2)
- r3_run.py l.207-214 checks each arm's output ONCE per shape. A missing-ordering bug is a race: one pass on H200
  and one on the local sm_120 do not show its absence.
- R1 (cheap, this run if T3 wants): also check V1r/V1rs output after the LAST timed replay, not only the first.
- R2 (before any promotion, not now): stress loop of the V1r graph, >= 2000 replays per shape with re-randomized
  inputs and outputs poisoned (NaN fill) before each, compared bit-exact against V1n. Plus Kimi's review.

### 4. Ablation ladder (OKC_ABL 1/3/7)
- Opaque sink `p.zero == 0x5eedu` is runtime, so the SiLU / scale math cannot be dead-code-eliminated; the SASS diff
  in the README (2 inter STG, 8 ybuf STG, 4 atomics + 24 SHFL removed) matches what the macros remove. Own scratch, never
  checked, never shippable: fine for timing only. Reading caveat: E2/E3 remove L2 write traffic, so the cut is an
  upper bound on what any real epilogue rewrite could get back.

### 5. V1d (D3 stamp): info only, write-only stamps behind p.dbg and j < 64; fine.

### 6. Gates: registered before data in r3_run.py, test_decide.py 10/10. OK. Box time 6-8 job-min inside the cap: OK.

## zzc multicast (FYI from T3, dev/research/verify_zzc_multicast_2026-10-29.md)
- Accepted. The median point is the decisive one (the judge scores the median; bs256 median is 1 extra read), and my
  7.41 us per read did include dequant/MMA. Agree: no build before Nov 4, keep M-MULTICAST-2 as a KB row.
