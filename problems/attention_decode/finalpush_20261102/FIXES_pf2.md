# hard3_pf2: fix for Kimi B1 (inherited flat MAXSEG truncation)

Written 2026-11-02 14:10 UTC (`date -u`). Builder: Opus 5.5. Review: `REVIEW2_kimi.md`. No okc, git, box or child agents
were used. Local compiles ran one at a time (MAX_JOBS=1, MemAvailable >= 19 GiB). Labels: MEASURED / CLAIMED / MODELED.

| file | md5 | sha256 |
|---|---|---|
| **`cand_hard3_pf2.py`** | **`10435b1cf10c0b528166645dfe8b664e`** | `7b9f07fa947e0d0c90970777b52b922e99827407c889dba7a87d08db55e7fc29` |
| base `cand_hard3_pf.py` (not overwritten) | `65c461b3e9946a845ab79a3afce69fc8` | `8e25bdecbed75f6a6752…` |
| generator `make_hard3_pf2.py` | `537c4318db8473e04dd6263b87e8e6cc` | asserts the pf md5, 5 exact-once edits, refuses to overwrite |

## The fix (routing only; the CUDA source is unchanged)

- **B1.** `_flat_complete(cfg)` (`cand_hard3_pf2.py:5254-5256`) is false for full layers with batch > `_MAXSEG` (64).
  - `kernel_fn` (`:5488`) then takes the existing PyTorch `_fallback`. That path carries the SGLang BF16 boundaries
    (F7; its BF16 attention tensor gives O's boundary), and it writes the new K/V cache before attending.
  - `_MAXSEG` (`:5250`) is asserted equal to the CUDA `constexpr int MAXSEG = 64;` (`:781`) at import (`:5251`).
  - Routing is by shape and config only: no input-value branch and no host sync.
- **G2 (from the cap audit, (A) below).** `_fits` (`:5480-5484`) also requires
  `B * (max_pages * P + L) + (B - 1) * 600 < 2^31`, the int32 key space the kernels index. Shape-only; no scored,
  test or realistic shape comes near it.
- `make_hard3_pf2.py` changes nothing else apart from the header and the load_inline name `okc_attn_v298h3pf2`.

### Why 64 is the exact bound (MODELED, `pf2/flat_partition_model.py`, an exact port of the kernel's partition)

- A CTA's segment list holds at most one entry per request: it walks `b` upward once (`:4759`, `:4536`, and the ballot
  path `:4573`, which has the same set). So `nseg <= B`, and `B <= MAXSEG` makes every list complete for every input.
- B = 65 can truncate: one 8,000,000-key request followed by 64 zero-length ones gives 65 segments in one CTA and 1
  lost key (q_len 1, G = 264).
- The model reproduces Kimi's numbers exactly at the H200 grid (G = 264):
  - B128/q1 (64 x 131072 then 64 x 16): 17 keys lost, request 127.
  - B256/q8 (128 x 131072 then 128 x 16): 936 keys lost, requests 217-255.
  - B32 controls: 0.

### What does not change (MEASURED)

- **Device code.** Preflight `cand_hard3_pf2.py --base cand_hard3_pf.py`: PASS, "1 unique device TU". The pf2 and pf
  CUDA TUs hash identically (SASS file `ea3acfc7…`, the same as pf's 11:49 dump), 20 kernels
  (`receipts/preflight_hard3_pf2_vs_pf.txt`). `CUDA_SRC` and `CPP_SRC` are byte-identical (AST check).
- **Routing.** `pf2/route_check.py`, CPU-only, H200 modeled as 132 SMs and cc 9.0, 2,167 shapes:
  - shapes: the 16 judge tests, the 12 scored, harness_ad's nearby, and batch 1..128 plus 192/256/384/511/512, each
    x q_len {1, 8} x {sliding, full} x heads {tp8, dp} x page {1, 64};
  - the 28 judge-test and scored shapes take the identical route and plan (28/28);
  - every batch <= 64 shape is unchanged (1,615 same route);
  - exactly the 552 full-layer shapes with batch > 64 move to the fallback;
  - G2 moves none; 0 problems.

## Local tests (RTX 5070 Ti sm_120; `pf2/local_pf2.py`, results in `pf2/local_pf2_result.txt`)

The test copies are `local_exact/local_e2e.py`'s `local_copy`: guard dropped, compute_89 PTX assembled to sm_120 SASS,
`OKC_SM90=0`, so the sm_80 code paths run. The local grid is 2 x 70 SMs = 140 CTAs.

| witness | pf | pf2 |
|---|---|---|
| W1: B128 q_len 1 full, 64 x 131072 then 64 x 16, page 64 | native flat kernel. **FAIL**: "new key cache entries 1.262e-01 > 0.08". Request 127's new K/V rows were never written (still the pool's old bytes). Request 127's output rel L2 is 1.0. Exactly the model's local prediction (17 keys, request 127) | fallback. **PASS**, rel L2 7.1e-3 (worst row 1.06e-2). 0 unwritten rows, 0 requests above 10 % |
| W2: B256 q_len 8 full, 128 x 131072 then 128 x 16 | not runnable locally: the flat q_len-8 kernel needs more than the 99 KB shared memory per block | fallback. **PASS**, rel L2 7.1e-3. 0 unwritten rows, 0 requests above 10 % |

- **Part 1: the 14 q_len-1 judge tests and scored shapes, pf vs pf again vs pf2.**
  - All pass `check_implementation`, and the new-cache bytes are equal on all 14.
  - Two shapes had pf2 output bits different from pf while one pf A/A pair matched: b4 full 80k mixed, and b16
    sliding 80k.
  - `pf2/repeat_check.py`, 8 interleaved runs per side, shows that is atomic-order nondeterminism of identical
    binaries:
    - pf alone gives 2/8 and 4/8 distinct outputs; pf2 gives the same hashes (2 and 3 shared);
    - the max spread is identical: 4.8e-7 and 6.1e-5.
  - The local pf and pf2 extension SASS is identical (cuobjdump, 141,914 lines, after normalizing the
    anonymous-namespace hash), and their generated `cuda.cu` is identical.

## (A) Silent caps in the file vs what `_supported` / `_fits` admit

| cap | where | bound needed | admitted before | status in pf2 |
|---|---|---|---|---|
| `MAXSEG = 64` segments per flat CTA | `:781`; lists `:4536`, `:4573`, `:4759`; DYN `:4829` (OKC_DYN off) | flat batch <= 64 | full layers, batch 2..512 | **fixed (B1)**: flat only for batch <= 64 |
| `MAXB = 512` (`S.cum[MAXB+1]`) | `:780` | batch <= 512 | `_supported` batch <= 512 | consistent |
| int32 key space: flat `S.cum`, `cs`/`ce` (`T` is int64, but the shares are int); per-request `seq + L`, `split * chunk` | flat partition, per-request split `:4385-4395` | sum of keys + (B-1) x 600 < 2^31 | `_fits` bounds `page_table.numel() < 2^31` only: for P = 1 an edge window of <= (B-1) x 600 keys; for P > 1 up to numel x P keys | **closed (G2)**; theoretical (it needs about 2^31 / B tokens per request) |
| per-(request, pair) counters `ws_cnt[bp]`, `+8192`, `+12288`, `+16384`, `+24576` | merges / coop barriers | `B * pairs <= 4096` | `_supported` `batch * (hkv/2) <= 4096` | consistent; the fixed flat counters at 30000-30030 and 31000+i (i < G/2 <= 132) sit above 28671; `ws_cnt` has at least 32768 entries |
| `OKC_MAGICDIV` chunk `umulhi(ntl, ceil(2^32/n))` | `:4395` | exact for ntl < 2^20 (comment) | any context | not a loss: the magic is a ceiling, so the quotient can only be too large (bigger chunks, trailing splits empty); coverage stays complete. Host sets 0 (exact shift) for n_splits 1 or > 1024 |
| `fdiv_i` (float reciprocal + one correction) | `:1224` | quotient < about 2^21 | all call sites: quotients <= max(n_splits, L*16, rows, pairs) | consistent (`:4385`'s large-n `chunk` is cluster/sliding only, n_keys <= 2055) |
| Smem arrays sized by L / head layout (`cloc[L]`, `kvst[L*4*64]`, `cs/sn[L*32]`, `ifreq[32]`, `kn/vn[L*ROWB]`) | Smem | q_len in {1, 8}, head_dim 64, 2 KV heads per pair | `_supported` | consistent |
| cluster size `CSMAX = 16`, `pidx[4][80]`, DYN queue `dq[16]` | cluster / producer / DYN | plan-chosen, not inputs (cs <= 16); 64-key tiles; DYN compiled off | n/a | consistent |
| cooperative residency | coop finalize | whole grid resident | host `COOPGUARD` downgrades to plain | consistent (a fallback, not silent) |

## (B) Evidence notes (Kimi and Sol)

- NOTES.md now says compute_89 (`-gencode=arch=compute_89,code=sm_120`) for the local end-to-end, with a dated
  correction.
- The `sass/` dumps are regenerated and kept (`sass/README.md`, sha256s). They reproduce the 11:49 file hashes and
  `receipts/sass_opcounts.txt` line for line. 43 MB of raw text: keep out of git or commit xz.

## (C) Inherited synccheck report on the flat q_len-8 barrier

**What the reported instruction is (MEASURED).**
- hard3's local preflight SASS (same nvcc 13.0.88, same TU) has, at `attn_kernel<8,true,0>+0x153a0`, exactly
  `BAR.SYNC.DEFER_BLOCKING 0x0`: a CTA-wide `bar.sync 0` (`__syncthreads`).
- It sits in the producer warps' code. It comes after the role split's `USETMAXREG.DEALLOC` (+0x15040) and
  `@!P0 EXIT` (no segments, +0x15070).
- It is the segment-start barrier of the warp-specialized `segment()` (`cand_vj_hard3.py:1958`; pf2 `:1997`).

**The pattern.**
- Producer warps (tid >= NT) and consumer warps each run their own inlined `segment<.., ROLE>` copy.
- Each role executes two `bar.sync 0` per segment, at role-specific PCs:
  - start: producer +0x153a0, consumer +0x4800;
  - end: producer +0x16d00 (`:2157`, "matches the consumers' end-of-segment barrier"), consumer +0x12710 (`:4165`).
- Both roles walk the same shared-memory segment list with the same `s0 < s1` test. So the arrival counts match
  one-for-one, and the hardware barrier (a per-ID arrival counter) completes with all 384 threads.

**Classification.**
- The report is synccheck's "Barrier error detected. Divergent thread(s) in block": not all threads of the CTA
  execute the same barrier instruction.
- **This is not a data race or a lost synchronization.** It is a violation of the PTX `.aligned` contract.
  `bar.sync` is `barrier.sync.aligned`, which requires every thread of the CTA to execute the same barrier
  instruction. Strictly, that is undefined behaviour that today's hardware and compiler execute as intended.
- MEASURED, local reproducer `synccheck/role_barrier_repro.cu` (sm_120, compute-sanitizer 2026.3.0; output
  `synccheck/role_barrier_repro_synccheck.out`):

  | variant | data | synccheck |
  |---|---|---|
  | v0: role-split `__syncthreads` at different PCs, matching counts (hard3's pattern) | correct | 608 "Divergent thread(s) in block" at the producer copy, then the sanitizer aborts the launch ("unspecified launch failure") |
  | v1: one shared call site | correct | 0 errors |
  | v2: role-split non-aligned `barrier.sync 0` | correct | 0 errors |

  - v0 matches hard3's records: jobs 0063 / 0186 / 0205 show `SYNC_RC:1`, then `cudaErrorLaunchFailure` after the
    first flat shapes.
- **Spec-clean follow-up (NOT in pf2; needs its own review, judge check and soak).** In the WS flat kernels
  (`FLAT && Cfg::WS`), replace the three role-split `__syncthreads()` with `asm volatile("barrier.sync 0;" ::: "memory")`:
  - segment start `:1997`;
  - producer end `:2196`;
  - consumer end `:4221`.
  - SASS cost unmeasured: the non-aligned form lowers to `BAR.SYNC.DEFER_BLOCKING Rx, Rx` in the repro.

**Ready-to-run command for the next H200 session** (from the repo root):

```
bash problems/attention_decode/finalpush_20261102/synccheck/run_synccheck_pf2.sh \
     problems/attention_decode/finalpush_20261102/cand_hard3_pf2.py
```

- It runs `compute-sanitizer --tool synccheck --kernel-name regex=attn_kernel --print-limit 200`, one shape per
  process (`synccheck/pf2_sync.py` 0..6), after one unsanitized warm build.
- Shapes:
  - 0, 1: flat q_len 8, B16 / B32 ctx 128 (job 0186's kernel);
  - 2: flat q_len 1, B16 (never synccheck'd; same pattern);
  - 3-6: per-request controls.
- Then `synccheck/classify_synccheck.py` maps every reported PC to the built extension's SASS. Each site is labelled
  ROLE-SPLIT-CTA-BARRIER (a `BAR.SYNC 0x0` in a flat kernel's producer or consumer region) or OTHER (exit 1:
  investigate).
- Tested on synthetic reports against the local dumps. hard3's recorded `+0x153a0` classifies as
  ROLE-SPLIT-CTA-BARRIER [producer].
- Expected for pf2 (CLAIMED: the local build reproduced hard3's +0x153a0 exactly):
  - `attn_kernel<8,true,0>` at +0x162c0 (producer start), possibly +0x17c20 / +0x4920 / +0x13510;
  - `attn_kernel<1,true,0>` producer +0x9c90 / +0xbde0, consumer +0x2b60 / +0x9860;
  - 0 errors on the controls.

## Still required before any submit of pf2

- Fresh reviews of this md5. The diff to review is `make_hard3_pf2.py`'s 5 edits.
- A judge check of `10435b1c`: CLAIMED to equal pf's (4d5c4196, 2.5749), since every scored shape runs identical kernels.
- The 2,000-replay soak of this exact md5.
- The synccheck run above.
- The md5 re-asserted.

Known cost: full layers with batch > 64 now run the PyTorch fallback (correct, but slow). That matters only off the
board (serving buckets above 64 on full layers). A complete flat scheduler (a bounded loop over list refills) would be
the performance fix if serving needs it.
