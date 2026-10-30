# Independent pre-submission review: stack9 + stack10 vs stack8d

Reviewer: DeepSeek V4.1 Flash (independent review agent), 2026-10-30.
Artifacts: `stack/cand_stack8d.py` md5 `1c738817…` → `stack/stack9/cand_stack9.py` md5 `79af7d41…` →
`stack/stack10/cand_stack10.py` md5 `1c7a451e…`.
Method: read-only review of both generators, both READMEs and the full delta, static analysis of the generated CUDA and
host glue, plus the checked-in preflight JSONs and the warm `ext_cache/` names on this machine. **No box, no `okc`, no
GPU run.** Line numbers are `cand_stack10.py` unless noted.

## Verdict

**CLEAN.** No BLOCKER, MAJOR or MINOR finding with a concrete failure mode. stack10's device code is byte-identical to
stack9 (`cand_stack10.preflight.json`: `verdict: PASS`, `flags: []`, `identical_device_code: true`), the generators
reproduce both artifacts byte-for-byte, and the only remaining risk is the not-yet-run bit-identity gate on the judge
GPU (R1).

## Findings

None. One bar was applied to every candidate: cite file:line **and** a concrete failure (shape/timing → wrong output,
hang, crash, race, OOB, UB). The four candidates that reached that bar were all refuted and are listed below as checked
clean: (a) A2 deadlock when the fused grid exceeds resident capacity; (b) a V3 fast-path 1-ulp divergence on sm_90;
(c) V1z reading past the shortened dynamic smem; (d) a 190-char module-hash collision / stale build reuse.

## Checked and found clean

### 1. Generators and reproducibility

- `make_stack9.py` and `make_stack10.py` assert the base md5 and apply md5-pinned edit lists; replaying both in
  memory reproduces the checked-in bytes exactly (`stack9 reproducible: True`, `stack10 reproducible: True`).
- stack10's patch touches only the host function `okc_smem_bytes()` (9053-9067), three Python define tuples and the
  module-name construction (9262-9272). The MoE device source is unchanged; preflight's
  `identical_device_code: true` over the 6 MoE builds matches my source diff.
- V3 (stack9) is confined to `np_rr_route_warp` (10585-10657); the vtable-path copy `np_rr_topk` keeps the original
  `1.f / (1.f + __expf(...))` (10546-10583, see 10554).

### 2. A2 cross-CTA routing (stack9)

**Epoch and counter lockstep.**

- The fused launch is always 128 CTAs: `lc.gridDim = dim3(N / R * CL)` (11634), the only `'pooler'` entry has R=32 and
  CL=1 (12686), and the fused dispatch emits only that entry for tokr 8/16/32 (12780-12788). N=4096 → 128 CTAs.
- `rt = cta >> 2`, `rq = cta & 3` (10700). The quarter counter gets exactly +1 per CTA (10979-10982, 11170-11174) and
  the all-tiles counter exactly +1 per tile finalizer (10990-10997, 11187-11194) in **both** the MT==1 and MT==2
  epilogues, unconditional with respect to `rr_ids` (the stack9 change). 32 tiles → +32 per launch, 4 quarters per
  tile → +4, so `qold / 4` is the launch index and `((qold / 4) + 1) * 32` is exactly the value the all-tiles counter
  reaches after this launch's last tile (10672-10686).
- MT==2 (tokr=32) advances the same counters (11187-11194) but can never have a waiter: routing is gated on
  `rr_ids != nullptr` (11202-11203), np2rr requires `T <= 16` (15326-15327, 15331) and the o1 fused call forces
  tokr=16 (15436-15437). No 32-token instance spins.
- Token coverage is a partition: the top CTA routes token 0 with warp 0 and its own index with warp 1 when
  1 ≤ cta < M; every other CTA 1..M-1 routes exactly its own token; M=1 or not armed is stack8d's 4-warp split
  (10663-10670, 10681-10688). No token is routed twice and none is left out.
- `np_qold`/`np_rtop` are written before `bar.sync 3` (10979-10985, 11002-11004) or before `bar.arrive 2` →
  `bar.sync 2` (11176, 11199-11206), and read only after those barriers (11005/11008).

**Memory ordering.**

- Writer: `bar.sync 3` after all partial stores, then `atom.add.release.gpu` on `rcnt+32` (10978-10981, 10990-10996).
  Reader: `ld.acquire.gpu.global.s32` on the same word (10677-10679), then logits/partials via `__ldcg`
  (10597, 10603, 10993, 11189), which bypasses L1 — no stale `.nc` read. The acquire RMW chain synchronizes with all
  32 releases, so every tile's stores happen-before any waiter's route.
- The top CTA's verdict comes from the acq_rel RMW observing `old & 31 == 31`; the extra `fence.acq_rel.gpu` on
  `np_rlast` (10990) keeps its partial reads after the acquire.

**Deadlock / co-residency.**

- At most 15 CTAs spin (`mine = 1 <= cta < M`, M ≤ 16), and each has already executed its own quarter arrival before
  polling (10681-10686). Every other CTA neither waits on another tile nor reads another CTA's partials, so each
  finishes and exits; a free slot is therefore always available for the remaining tile finalizers, so the target is
  always reached. The README's "no co-residency needed" claim (stack9/README.md:7-11) is sound, and on the scored H200
  it is trivially true: 128 CTAs at 1 CTA/SM (fused pooler builds report `ctas_per_sm = 1` in the preflight), 132 SMs.
- The MoE cannot steal SMs from the fused grid: it is launched with `cudaLaunchAttributeCooperative` (9142-9161;
  `g_okc_coop = 1` by default at 9076), and PDL releases a dependent only after every CTA of the primary has executed
  `griddepcontrol.launch_dependents` (11304) or exited.
- A broken epoch fails loudly: the poll count traps at 2^24 (10682), ~0.3 s at `__nanosleep(20)`, instead of hanging.

**PDL ordering.**

- The fused kernel issues only weight copies before `griddepcontrol.wait` (10812-10821); the x TMA loads follow
  (10822-10824), and every thread waits again at 10849 before reading x or outputs. The routing warps read
  `o1s/o1a/o1g1/o1sl` only after that all-thread wait (10849-10870). The MoE waits at 8596 before reading
  `topk_ids`/`x`.
- The release at 11304 comes after the router stages (consumers' `bar.arrive 5` at 11160 / `bar.arrive 2` at 11201)
  and after the pooler main loop (11213), while the routing stores (11005/11208) begin when the last tile finalizes.
  See R2 for the timing argument.

### 3. V3 exact selection (stack9)

- The tree max keeps the old tie-break exactly: lower `j` wins ties inside a lane (`r = kb > ka`, 10628-10633), then
  `__reduce_min_sync` on `jb * 32 + lane` picks the lowest lane (10634-10637). Zeroing `k[jb]` under `win`
  (10639-10640) is the same element as the old `(j * 32 + lane) == e` (10574-10575). Round count (8), the shuffle of
  the winner's score, and the `myw / (ws + 1e-15f)` normalization are unchanged.
- Fast reciprocal: `np_rcp_fast_ok(y)` accepts exactly exponent 1..252 (10534-10536), i.e. excludes ±0, denormals,
  inf and NaN; the sequence is `rcp.approx.ftz.f32` + 2 FFMA + `neg.ftz.f32` (10537-10544), the compiler's own
  division fast path. The branch is warp-uniform (`__all_sync`, 10614) and the fallback is the literal
  `1.f / sc[j]` (10616), i.e. the pre-V3 expression, so any rejected element takes the original code path.
- Ties / equal scores / NaN / inf: keys are monotone bit patterns (10527-10532), so selection is total and
  deterministic. The 8 candidates are always present (256 experts), and the T>32/MT==2 path (`np_rr_topk`) is
  untouched.
- Local evidence is in stack9/README.md:18-28: exhaustive reciprocal comparison on sm_120 over the accepted inputs,
  0 mismatches over 524,288 routed experts including exact ties, and an sm_90a SASS sequence match against stack8d's
  fast path. The unrun box gate is R1.

### 4. V1z dynamic smem (stack10)

- Request and pointer agree: `okc_smem_bytes()` returns `base + OKC_NS * UNIT_BYTES` for
  `OKC_SKSM && OKC_TINY && OKC_WS` (9062-9066), with `base = round128(sizeof(Smem))` (9054); the device computes
  `xbuf = smem_raw + round128(sizeof(Smem))` (8591). That `sm` feeds `cudaFuncSetAttribute(MaxDynamicSharedMemorySize)`
  (9126-9131) and every launch config for these builds (9142-9185).
- The x1 term is compile-time zero: `xa` adds it only when `OKC_SKT > 8` (9059) and
  `static_assert(!OKC_WS || OKC_SKT == 8)` (5685). The non-WS `skinny_ring` that receives the x1 pointer
  (8562-8568) is in the `#else` of `#if OKC_WS` (8549-8570) and is not instantiated in these builds.
- The fat region is unreachable before any access: `OKC_SPLIT` sets `nfj = 0` (5946-5948, with
  `static_assert(OKC_TINY)`), TINY2's M ≤ 8 bounds every expert count by 8, and `run_phase` traps on `nF > 0` before
  the fat call (8526-8533).
- Every WS dynamic access is `ring + (q % OKC_NS) * UNIT_BYTES` (7518-7523, 7675-7682, 7704-7706), with the scale
  reads inside `UNIT_BYTES`; the FAST1 pre-issue (≤ 2 slots) stays below `OKC_NS`. So `base + NS * UNIT_BYTES` is the
  exact high-water mark.
- TINY (T ≤ 4) does not define `OKC_SKSM` (its tuple keeps `OKC_UR=1` and omits it), so its request and cached build
  are unchanged; the main build (T > 16) is excluded by `OKC_TINY=0`, and the WGS builds return before the new branch
  (9055-9057).
- Occupancy/grid: the fused pooler builds stay at 1 CTA/SM (`ctas_per_sm = 1`), so the cooperative MoE grid
  (`st["nsm"]`) and A2's residency argument are unchanged. The 147,328 B request (stack10/README.md:4-6) is well under
  the 227 KB limit.

### 5. Module-name length (stack10)

- `_nm` is built at 9264; `if len(_nm) > 190` truncates to 170 chars + `_` + 12 hex of SHA-256 (9266-9267). 183
  characters leaves 17 under CPython's 200-char `PyInit_` cut (stack10/README.md:14-18).
- The computed names match the warm judge-image builds exactly: tiny2 191 → 183
  (`…_okc_sksm1_okc_p_bd4cc2ec7c80`) and mid 202 → 183 (`…_okc_finpf1_okc__42d5cc5610be`), both present in
  `ext_cache/`. TINY (189), main and the attention/bfp modules keep their names.
- `hashlib` is imported at module level (15564); all MoE builds happen from `kernel_fn`/`prepare` after import, so the
  name construction cannot run before the import (no `NameError` at import time).

### 6. Rules

- No state required across calls: the only new persistent device state is the 33-int epoch counter (12931-12932),
  monotone and used only to order this grid; the kernel re-reads all inputs and recomputes ids/weights every launch.
  No output caching or replay.
- No lower precision: V3 is IEEE-exact where it takes the fast path and otherwise calls the original division; V1z
  changes only the amount of shared memory requested. The build has no `-use_fast_math` (flags at 9268-9272); the only
  `__expf` / `rcp.approx` are the pre-existing ones.
- No work moved outside the timed call: the generators only patch source text; the name hash and the smem arithmetic
  run at build/launch setup, not in the measured kernel; nothing is fitted to the benchmark (the 190-char threshold
  and the smem formula are static constants).

## Residual risks (not findings)

- **R1 — the box bit-identity gates have not run.** `stack9/bitid.py` and `stack10/bitid10.py` exist but are queued
  (stack9/README.md:26-28, stack10/README.md:24-29). The V3 argument is static (sm_120 exhaustive + sm_90a SASS
  sequence); if sm_90's MUFU.RCP differed from sm_120's for an accepted input, ids could differ by 1 ulp, and the check
  would surface it as T≤8 (fused warp path) vs T=9..16 id differences. Run both before spending a run.
- **R2 — PDL release precedes the routing stores (pre-existing, unchanged by stack9/10).**
  `griddepcontrol.launch_dependents` executes at 11304, before the routing warps' stores (11005/11208), so the MoE's
  wait at 8596 is not ordered against them. The margin is the pooler main loop: the last tile finalizer reaches 11304
  only after its own pooler stages, and routing starts when that finalizer's counter increment lands, so the ids land
  ~100 µs before the MoE can start while routing takes a few µs. Do not shorten the pooler stages or move the release
  earlier without an explicit ids-ready signal.
- **R3 — the epoch guard is a trap.** If a future change launches the fused kernel with a different grid or token
  mapping while np2rr is armed, waiters hit `__trap()` at 10682 (loud failure, not a hang). Keep the
  "grid = 128, 4 quarters per tile, 32 tiles" invariant if this code is refactored.

## Bottom line

Ship-ready from a code-review standpoint; the only outstanding evidence is the two box bit-identity gates. No code
change is required by this review.
