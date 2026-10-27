# REVIEW_EARLY: pre-submit review of cand_c1_frozen.py (= submission.py)

Reviewer: early-review agent (restart after the 18:43 UTC OOM; the previous agent left no file).
File under review: cand_c1_frozen.py, sha256 a1cffca0472d3b1bf8cc3212949b87c5709a6437c127f4670e673d60afcdf604 (submission.py identical).
Status: DONE 19:20 UTC. Check 9b50b8b9e0a14aef was still QUEUED at 19:19 UTC (42 min in queue); log its result in NOTES.md when it returns.

## Findings

### Confirmed so far (18:58 UTC)
- [OK, verified] Identity: cand_c1_frozen.py == submission.py (same sha256). The C1 CUDA source, the Triton kernels and the
  runners are byte-identical to the checked cand_c1.py (diff: only TUNE/sweep removed, _TABLE filled, new
  _table_choice / _heuristic_c1 / verify->FA3 routing). _TABLE equals the [table] line of
  profiles/cand_c1.ae957740b3a744d3.log entry for entry (all 10 K1 fields, 3 C1 fields and 2 hyb fields).
- [OK, verified] No tuning code runs: there is no TUNE, _tune, _synth, _sgl_replica or timing loop. At import it only builds C1
  (load_inline), allocates the zeroed counter buffer and the theta=5e5 inv_freq table, and prints [table].
  `time` is used only for the build-time print.
- [OK, verified] Integrity scan: no reference import and no subprocess/os/sys/inspect/frame access in the file
  (load_inline's nvcc is the allowed route). No .item()/.cpu()/synchronize in kernel_fn paths, and routing uses only
  config + page_table.shape. Nothing derived from data is cached: _STATE holds only self-resetting counters, the
  theta-keyed inv_freq and the device's smem optin. KV stays FP8, q is E4M3 of the normalized q (as FA3/reference
  do), P is f16 (finer than FA3's e4m3 P), and accumulation, norm and gate run in fp32 with bf16 out. Every key in the
  window/context is attended: the C1 per-warp sub-ranges cover each chunk (NW*sub >= chunk), and in-kernel
  nsp <= grid0 holds because seq + L <= page-table capacity.
- [OK, verified] The hybrid FA3 call is argument-for-argument the baseline's FA3 call: same normalized FP8 q, same descale
  expand(batch, hkv), same window, scale and causal. It adds num_splits (0 = FA3 default) and pack_gqa=None (the default).
- [OK, verified, local 5070 Ti] harness_ad --graph: 16 tests, 12 scored and 11 nearby shapes pass eager and on 2 fresh-input
  graph replays each. test_frozen --mock-fa3: the routing check holds (12/12 scored shapes resolve to _TABLE) and
  all 39 pass through the H200 route with the FA3 mock.
- [OK, verified] New review tests (scripts in /tmp/ad_review/):
  - interleave.py: 7 graphs on different paths (K1 sliding/full table, C1 2-level merge, C1 sliding, K1 dp, C1 verify,
    C1 page 64) are captured and then replayed in shuffled order on fresh inputs, 21 replays. All pass, so no counter
    or workspace leaks across graphs.
  - edges.py: 24 edge shapes pass eager, under graph replay, and (for verify) under mock FA3. They cover sliding
    ctx 1/2046/2047/2048/2049 with edges, verify at 2048/2049 with edges, kv_scale 1/64 on all 4 table kernels (K1
    sliding, K1 full, C1 sliding, C1 full), span ratio 0.82 and 1.25+ (B16 66K/100K, B32 95K, B1 64K/100K/300K), B64
    full, B128 sliding, dp sliding decode and verify, q_len 2 and 3, and page 16.
- [OK, verified] compute-sanitizer memcheck, racecheck and synccheck: 0 errors and 0 hazards (/tmp/ad_review/san.py).
  It forces small shapes through every kernel config the judge runs: the K1 fB1L1/sB1L1/sB16L1 table configs, K1
  with gs=2 (2-level tree), the C1 c5120/g8 and c512/g16 table configs, C1 with c128/g2 (2-level tree), C1 at page 64,
  and the hybrid pre/post kernels for tp8 and dp. Each config is called twice, so the counters must have reset.
- [OK, verified] FA3 precision on the newly routed verify tests (fa3emu.py): the FA3 mock was swapped for an
  FA3-FP8 numerics emulation (P = e4m3(2^(s-max+8)) for PV, fp32 row sum, bf16 out). All 7 verify tests, 6 scored
  verify shapes and 7 nearby verify shapes, x 2 seeds, pass with error about 1.0x the reference's own E4M3 error
  (bound 2.5x + 0.015). The tightest is 0.109 vs 0.150 at ctx 1M. So moving the tests' verify cases from C1/K1 to
  FA3 carries little precision risk.
- [OK, verified] No undefined names after dropping `import math` (AST scan); hashlib is imported locally.

## Issues (none blocking)
1. minor, verified. cand_c1_frozen.py:1423-1443 `_attn_torch` has a host sync and a value-dependent loop
   (`int(data["cache_seqlens"][b])`, line 1432). It can be reached from kernel_fn only through _run_hybrid without FA3,
   and _choice (line 1565) never routes to hyb without FA3 unless FORCE is set, so it is dead on the judge. A human
   reviewer reading line by line may still flag it. Fix (only if re-freezing anyway; not worth a check on its own):
   make the no-FA3 branch of _run_hybrid raise, or delete _attn_torch and the local FORCE hook.
2. minor, verified. The check's content_hash cannot be matched to sha256. okc's content_hash differs from the raw sha256
   on all three attention checks, including check 1 (cbdc008d) and check 2 (ae957740), whose files have not been
   modified since launch, so the server hashes something else. Identity evidence instead: cand_c1_frozen.py mtime is
   18:36:12 UTC, the check was created at 18:37:27 UTC, the file has not been modified since, and submission.py is
   byte-identical (sha256 a1cffca0...). Re-run `sha256sum submission.py` just before submitting and compare it with
   the value above.
3. minor, unverified (settled by 9b50b8b9). The first Triton compile now happens on the first call: K1 table configs,
   _pre/_post specializations. This is safe if the judge runs kernel_fn eagerly per shape before capture. The
   baseline itself requires that (SGLang's FusedQKNorm Triton and JIT CUDA kernels compile lazily), so the risk is low.
   If the check fails with a capture error, warm each _TABLE K1 config and _pre/_post at import on tiny synthetic
   inputs. That is compile-only.
4. minor, observation. On the local GPU C1 decode is clamped to st=2 (99 KB smem optin < 108,560 B), so dec_kernel<4,3>,
   the config the H200 runs for B16/B32 full and B32 sliding, is never executed locally. It ran correctly on the
   H200 in check 2 with identical source, and 9b50b8b9 runs it again.
5. info. The new heuristic paths' H200 speed on nearby shapes is reasoned, not measured. Untuned verify runs FA3 plus
   2 fused launches (fewer launches than SGLang). Untuned tp8 decode runs C1, which is memory-bound at about 2x FA3.
   dp decode runs K1. None looks drastically slower than SGLang. A later lab check could time B8/B24/B48 at ctx
   40K/60K/100K against the baseline to document it.
6. nit. Line 1328: `setdefault("optin", torch.cuda.get_device_properties(...))` evaluates the property query on every
   C1 call. It is host-only, not a sync, and captured once, so no action. The module docstring (lines 2-12) still
   describes "one Triton kernel per call"; cosmetic.

## Verdict
CLEAN, conditional on check 9b50b8b9e0a14aef passing 16/16 at about 1.47x. No blocker or major found under either
lens. Items 1 and 6 are optional cleanups for any future re-freeze. They do not justify a new check on their own.
