# hard3_pf3: fixes for Sol's pf2 review (REVIEW2_sol_pf2.md B1, B2)

Written 2026-11-02 14:38 UTC (`date -u`). Builder: Opus 5.5. No okc, git, box or child agents were used. Local
compiles ran one at a time (MAX_JOBS=1, MemAvailable >= 19 GiB). Labels: MEASURED / CLAIMED / MODELED. Kimi's pf2
review had not arrived when this was written.

| file | md5 | sha256 |
|---|---|---|
| **`cand_hard3_pf3.py`** | **`69bc91ed5172cf83d85e0d78cb9bcdca`** | `21d056982b7e352857ced61e179312fd69b8a900418810198d94856d22f45433` |
| base `cand_hard3_pf2.py` (not overwritten) | `10435b1cf10c0b528166645dfe8b664e` | `7b9f07fa…5fc29` |
| generator `make_hard3_pf3.py` | `d39b9aed155aa11c0abde5ec337086b3` | asserts the pf2 md5, 7 exact-once edits, refuses to overwrite |

## B1: role-split CTA barrier -> non-aligned `barrier.sync 0`

**Changed sites (`cand_hard3_pf3.py`):**

| line | site | was | now |
|---|---|---|---|
| `:928` | new helper `cta_sync_nonaligned()` | - | `asm volatile("barrier.sync 0;\n" ::: "memory")` |
| `:2010` | WS `segment()` start. Inside `if constexpr (WS)`, so compiled into both role copies | `__syncthreads()` | `cta_sync_nonaligned()` |
| `:2209` | producer (ROLE 1) segment end, after `cp_wait<0>()` | `__syncthreads()` | `cta_sync_nonaligned()` |
| `:4234` | consumer segment end (`!CONT`). This code is shared with the per-request kernels, so only `WS` changes | `else __syncthreads()` | `else if constexpr (WS) cta_sync_nonaligned(); else __syncthreads();` |

- **Kernels that change:** only the two warp-specialized flat kernels.
  - `attn_kernel<8,true,0>`: full layer q_len 8, batch 2..64 (scored v16f, v32f).
  - `attn_kernel<1,true,0>`: full layer q_len 1, batch 2..64 (scored d16f, d32f).
  - MEASURED, preflight pf3 vs pf2 (`receipts/preflight_hard3_pf3_vs_pf2.txt`): "18 kernels identical to base". That
    covers every per-request kernel, which runs all scored sliding shapes and d1f / v1f.
- **Semantics kept:**
  - Barrier ID 0, all-threads count (no operand b), the same arrival sequence per segment on both roles.
  - The same memory ordering: PTX gives `barrier.sync`, aligned or not, membar.cta-like ordering among participants.
  - Stage drain is unchanged: the producer still does `cp_wait<0>()` before its end barrier.
  - mbarrier init still happens before the start barrier (consumer tid 0).
  - Non-aligned only drops the "one common instruction across the CTA" requirement.

**Barrier audit: all kernels, q_len 1 and 8 (source + SASS, `sass/pf2_vs_pf`, `sass/pf3_vs_pf2`).**
- **CTA-wide `bar.sync 0` reached by both roles from different code copies:** exactly these three sites. The WS
  kernels are `Cfg::WS = FLAT && OKC_SM90 && OKC_WS && (L == 1 || OKC_WS8)`; the role split is at `:4912`.
- **Pre-split CTA barriers:** one call site for every thread, so they keep `__syncthreads`. They are the prefix-sum
  and segment-list barriers, e.g. `<8,1,0>` +0x0fc0 and +0x42d0.
- **Named barrier 1 (`csync`, NT consumers):** the consumer copy only, and every consumer warp runs the same copy.
  - The conditions on it are CTA-uniform: `ws_acquire`, `patched || i == 0`, `ph == 1`. No warp- or head-dependent
    `csync` exists.
- **Named barrier 2 (NP producers):** the producer copy only (`:2040`, `:2106`, `:2194`). The `:4867`/`:4886` uses
  are `OKC_DYN`, compiled out.
- **Named barriers 3+wg (`wgsync`, 128 threads):** one warpgroup, whose four warps run the same instruction.
- **Named barriers 5/6 (TURN arrive/sync between the head warpgroups):** `OKC_TURN = 0`, compiled out.
- **Per-request kernels (all scored sliding shapes, d1f, v1f):** no producer warps. Every `__syncthreads` is one call
  site under CTA-uniform conditions (SPEC miss, tile loop). `OKC_S2 = 0`, so the two-stream barriers are out.
- **Cluster kernels (`attn_kernel<L,false,2>`):** no plan launches them on sm_90 (`OKC_PLAIN8 = 1`; L = 1 sliding is
  plain). Their `barrier.cluster.*.aligned` and `__syncthreads` run CTA-uniformly anyway.

**Reproducer (MEASURED, sm_120, compute-sanitizer 2026.3.0).**
- `synccheck/role_barrier_repro_v2.cu` mirrors pf3's protocol:
  - inlined role copies of a segment;
  - per-role named barriers 1 / 2;
  - a warp-shuffle broadcast after the barrier.
- The CTA barrier helper is cut verbatim out of `cand_hard3_pf3.py` (`make_role_barrier_repro_v2.py`).
- Output: `synccheck/role_barrier_repro_v2_synccheck.out`.

  | variant | data | synccheck |
  |---|---|---|
  | v0: `__syncthreads` (hard3 / pf / pf2 pattern) | correct | **1,472 errors** "Divergent thread(s) in block", then the launch aborts |
  | v1: pf3's `cta_sync_nonaligned` | correct | **0 errors** |

**SASS deltas, pf2 -> pf3 (MEASURED, judge nvcc 13.0.88 sm_90a; `pf3/sass_delta.txt`; dumps `sass/pf3_vs_pf2/`).**

| kernel | instructions | main path | out-of-line tail | spill STL / LDL | BAR.SYNC 0x0 | fallback `BAR.SYNC Rx, Rx` | WARPSYNC.COLLECTIVE (tail) | regs |
|---|---|---|---|---|---|---|---|---|
| `<8,true,0>` | 6651 -> 6756 (+105) | 6083 -> 6094 (**+11**) | 560 -> 649 (+89) | 0/0 -> main 1/1, tail 1/0 (preflight: stores 0 -> 8 B, loads 0 -> 4 B) | 6 -> 6 | 0 -> 2 | 33 -> 45 | 80 -> 80 |
| `<1,true,0>` | 3528 -> 3528 (0) | 3039 -> 3039 (0) | 480 -> 480 (0) | 0 -> 0 | 5 -> 5 | 0 -> 0 | 39 -> 39 | 128 -> 128 |
| the other 18 kernels | byte-identical | | | | | | | |

- `barrier.sync 0` still lowers to the same `BAR.SYNC.DEFER_BLOCKING 0x0` on the main path.
- Without `.aligned`, ptxas no longer assumes the warp is converged after it. It therefore adds non-converged
  fallbacks: a `WARPSYNC.COLLECTIVE` re-execution of the barrier and of later `shfl.sync`. Those fallbacks are
  out-of-line blocks taken only by a diverged warp. The role branch `threadIdx.x >= NT` (NT a multiple of 32) never
  diverges a warp.
- **Where the cost lands in `<8,true,0>`:**
  - One value is spilled around the consumer's per-segment warp-index broadcast. That is 1 `STL` (+0x4760, segment
    prologue) and 1 `LDL` (+0xfab0, segment-end merge), once per segment per consumer thread.
  - The instruction schedule is reordered: opcode-sequence similarity 0.67 vs pf2.
  - `<1,true,0>` is the same up to order (similarity 0.997).
- Preflight verdict **WARN** (new-spill) for `<8,true,0>`. This is the measured, located spill above, not a
  regression elsewhere.
- Re-asserting convergence with `bar.warp.sync -1` after the barrier changed nothing (`pf3/variants/`, same 8/4 B spill).

**CLAIMED speed cost.**
- **Direct cost:** about 11 issue slots plus one L1-resident STL/LDL pair per segment per consumer warp. That is under
  about 0.1 µs per CTA at 1-2 segments per CTA on B16/B32 (MODELED), so under 0.1 % of v16f (100 µs) / v32f (183 µs).
  In score terms: under 0.01 % attention.
- **Schedule reorder:** the larger unknown. The KB's codegen-sensitivity precedent is about 0.8 % on a MoE kernel
  (`dev/kb/infra.md:276`). Applied to v16f/v32f only (0.125 / 0.074 %/µs) that bounds it at roughly ±0.2 % attention.
- **d16f / d32f:** about 0.
- **Overall:** CLAIMED 0 ± 0.2 % attention vs pf2. The judge's 2 % band cannot resolve this. The pf2/pf judge draw
  (2.5749) is the reference; the next pf3 judge check gives the per-shape rows to compare.

## B2: int32 key-space guard rebuilt from the kernels' index expressions

`_fits` (`:5490-5507`) admits a shape only if both of the following hold. Here K = `max_pages * page_size` (every
request's seq + L <= K) and N = `max(2 * SMs, 1024)`, which is at least every plan's n_splits (`_plan` <= 2 x SMs;
`_TUNED` 252).
- **per request:** `2*K + 128*N + 4096 < 2^31`. This covers:
  - `n_keys + n_splits - 1` (`:4399`) and `(chunk + 15)`;
  - `n_keys + 63` and `ntl << 6` (`:4406-4408`);
  - `split * chunk`, `lo + split * chunk` and the padded endpoint `start + chunk` before its `min` clamp (`:4413-4414`).
    With chunk <= (K + 63) / n + 128, the endpoint is <= K + 63 + 128 * n;
  - tile positions `start + y * 64 + prow` past the last tile (`:2347` / `:2353`, issue_idx; ws_patch; segment), at
    most K + 64 * (2 * STAGES + 2) <= K + 1152 (STAGES <= 8). The loads themselves are guarded by `pos < end && pos < seq`;
  - the cooperative numerator `n_keys + chunk - 1` (`:4053`), <= 2*K + 191.
- **flat (full layer, 1 < B <= 64):** `B*K + (B-1)*600 + 4096 < 2^31`. This covers:
  - the prefix sums `run + incl` (`:4524`);
  - `T` and its int narrowing in `c * T / G` (`:4613`, `:4627`; fpart's copy at `:4534-4543`);
  - the virtual map `cum[mid] + mid * SEGK` and `v - lo_b * SEGK` (`:4725-4727`); SEGK <= 600.
- **MEASURED, CPU (`pf3/g2_check.py`), with exact Python models of those expressions:**
  - Sol's witnesses: B1 q1 and q8 at page 64 / capacity 2^31-64, and B1 q1 at page 1 / capacity 2^31-2. pf2 admits
    all three; its plan (252 splits, coop) forms 2,156,005,375 / 2,156,005,437 > INT_MAX, which matches Sol's numbers.
    **pf3 admits none.**
  - Admission boundary over 40 configs (B 1/2/16/32/64 x q 1/8 x page 1/64 x sliding/full): the largest
    intermediate is at most 2,147,479,528 < 2,147,483,647, so **0 overflow cases**. One more page is always rejected.
    The largest admitted per-request capacity is K = 1,073,674,239 keys.
- **Routes (MEASURED, `pf3/route_check_pf3.py`):** pf2 and pf3 route identically on **2,279 / 2,279** shapes. These are
  the 16 judge tests, the 12 scored shapes (28/28), the nearby list, batch 1..512, and contexts 1..4,194,304.

## Local tests (RTX 5070 Ti; `pf3/local_pf3.py`, `pf3/local_pf3_result.txt`)

- The local copies (`OKC_SM90=0`, compute_89 -> sm_120) contain no warp-specialized kernels. So the barrier edit is
  not in the local binaries. MEASURED: the local pf2 and pf3 SASS is identical (141,961 lines).
- **Part 1:** the 14 q_len-1 judge tests and scored shapes, pf2 / pf2 again / pf3. All pass, and the new-cache bytes
  are equal on 14/14. Output bits differ pf2 vs pf3 on 2 shapes; with identical binaries that is the known
  atomic-order nondeterminism (pf2/repeat_check: pf alone gives 2-4 distinct outputs in 8 runs).
- **Part 2, Kimi's witnesses on pf3 (fallback):**
  - W1 B128/q1: PASS, rel L2 7.1e-3, 0 unwritten new-cache rows, 0 requests above 10 %.
  - W2 B256/q8: PASS, rel L2 7.1e-3, 0 unwritten new-cache rows, 0 requests above 10 %.
  - pf's native W1 failure (request 127 lost) is in `pf2/local_pf2_result.txt`.

## Box gate (next H200 session)

```
bash problems/attention_decode/finalpush_20261102/synccheck/run_synccheck_pf3.sh
```

- Fail-closed, per Sol's should-fix 1. It requires all of:
  - the pf3 md5;
  - a clean unsanitized warm run;
  - for each of the 7 shapes, a sanitizer exit code 0, `SYNC_DONE i ok=True` and `ERROR SUMMARY: 0 errors`.
  - The shapes are flat q8 B16 / B32, flat q1 B16 (first time covered), and 4 per-request controls.
- Otherwise it prints `SYNC_GATE FAIL`, exits 1, and runs `classify_synccheck.py` as triage only.
- Gate logic tested with mock sanitizers: clean -> PASS 0; one report -> FAIL 1; wrong md5 -> FAIL 1.
- Expected: PASS (0 errors).
- `run_synccheck_pf2.sh` is marked superseded.

## Still required before any submit of pf3

- Fresh reviews of `69bc91ed`.
- A judge check: CLAIMED 2.5749 ± noise, the pf2/pf rows within about 0.2 %.
- The H200 synccheck gate above.
- The 2,000-replay queued-vs-synced soak of this exact md5. This one is now required: the change touches a barrier in
  the async producer/consumer protocol.
- The md5 re-asserted.
