# Review: cand_r19_fc.py (mkw hybrid)

Verdict: **CLEAN**

File: `problems/moe_w4a16/cand_r19_fc.py` (and the byte-identical copy `problems/moe_w4a16/r19/cand_r19_fc.py`). md5 `7e0bf974e0e6c79fbde194302c82d191`, 3693 lines, 171748 bytes. Board file `cand_r18_fc.py` md5 `0bd5ee96e1fb4e2fd9c1cc164d123329`, 2687 lines. No repo file was modified except this review. Scripts and logs: `/tmp/grok_rev_moe_r19/`. The judge number in the handoff (exact file `5b993804feaf4d88`, 1.928x, 5/5, prepare 105.2 s) was not re-run; the okc CLI was not used.

## 1. Diff against r18_fc

One hunk: a pure append. The first 2687 lines (`splitlines(keepends=True)`) are equal. There are no differing lines in the shared prefix. The prefix is `r18` without a stripped trailing newline (r18 already ends in `\n`), md5 equal to the r18 file, length 127091. The bytes after that are exactly `r19/mkw_post.py` + `\n` + `r19/table_fc_post.py` + the freeze tail

```python
MKW_VARIANTS = sorted({sp[1][:4] + (int(g), sp[1][4]) for e in KW_TABLE.values() for sp, g in _kw_specs(e) if sp[0] == "w"})
```

`cand_r19_fc.py` line = `mkw_post.py` line + 2687.

Board `CUDA_SRC` (from `CUDA_SRC = r"""` through the matching closer, taken from the identical prefix) is byte-identical. sha1 `4306510aff1d98d3a921f2d9e402762aac17594d`. The board kernels are that string. Confirmed by `/tmp/grok_rev_moe_r19/static_check.py`.

Semantic regions inside the append:

| Lines | What |
| --- | --- |
| 2689–2700 | Banner comment |
| 2701–3289 | `_MKW_CUDA`: mkw device code, `mkw_gemm` / `mkw_split` host launchers |
| 3290–3298 | `_MKW_PYBIND` |
| 3301–3631 | Repack, variant table, `_kw_fused`, `_mkw_prepare` |
| 3633–3678 | `prepare` and `kernel_fn` overrides (`_prepare_r18` keeps the r18 prepare) |
| 3680–3693 | `_hd32`, `KW_TABLE`, `MKW_VARIANTS` rebind |

Names overridden: `prepare` (3636) and `kernel_fn` (3654). The r18 definitions at 2473 and 2658 remain in the file and are not the ones `kernel_fn` calls. The placeholder `MKW_VARIANTS` at 3318 (NT64) is replaced at 3693, so the module builds only W128 gated and ungated `(2, 1, 128, 8, {1,0}, 1)`.

`KW_TABLE` (3690–3692): bucket 256 is `_hd32(256, cold=128)`, so the cold pair and the pdl field come from `DEFAULTS[128]` (a2 DFL3, cps 2, pdl 227). Buckets 512 and 1024 use their own `DEFAULTS` entries (a4 K1, cps 1, pdl 227). `KW_BIG` (2048) is all-mkw W128, one pass for `bs > 1024`. Buckets 1–128 are not in the table.

## 2. mkw and the hybrid split

### Lossless second copy

`_mkw_repack_one` (3382–3409) permutes the given NVFP4 bytes. Codes are int32 `[nrb, 64, 32, 4]`, same byte count as the packed uint8 weights (`nrb * 64 * 32 * 4 * 4 == R * (K/2)`). Scales are uint8 `[nrb, 64, 64]`, same byte count as the e4m3 scale tensor. The int64 `word` is narrowed to int32 before it is returned. Per-expert `*_gs` is the board's existing fp32 tensor, not a new wider copy. Only local experts 0..31 are stored (`_mkw_repack`).

Rows follow `_row_order` (gated: blocks of 8 gate + 8 up). The 8 nibbles of each int32 are placed with the board `POS` table and read back by `dequant13` (2745–2750: `(q<<2)&M`, `(q<<6)&M`, `rotl 12`, and the `a3` mix). Groups whose scale byte is 0 are stored as code 0. That matches the board repack: a zero scale means value 0. Nonzero-scale groups are an exact nibble permutation.

CPU inversion (`/tmp/grok_rev_moe_r19/lossless.py`, no prepare, no GPU): random weights seed 5252, the same with every 7th scale byte cleared, and an all-byte sweep with every 11th scale byte cleared, gated 8192 rows and ungated 4096 rows. All six cases: byte counts equal, nonzero nibbles match, zero-scale groups are 0, scales match, 64-word `dequant13` matches E2M1, and `nvfp4.dequantize` of the recovered bytes matches the reordered original on finite entries (NaN masks match). Per expert the copy is 16 MiB + 2 MiB (w13) and 8 MiB + 1 MiB (w2). Thirty-two local experts are 864 MiB.

### Async copy and wgmma

`mkw_pass` (2948). `P = S - 2`. Non-wfirst prologue commits P groups of x and w together. wfirst (K2, `a.pdl != 0`) commits P weight-only groups, then `griddepcontrol.wait`, then P x-only groups (3001–3012). Each step (3021–3029) is `cp.async.wait_group <P-1>`, `fence.proxy.async.shared::cta`, `__syncthreads`, issue stage `k+P` when `k+P < 64`, and `cp.async.commit_group` even when the issue is empty. Then lds, `dequant13`, and either wgmma or `mma.sync`.

Hopper (`MKW_HOPPER`, 2709–2713, on when `__CUDA_ARCH_FEAT_SM90_ALL` is set): `wgmma.fence` before the mma, `wgmma.commit_group`, `wgmma.wait_group 1` with an A0/A1 swap, `fence_a` on the previous A, then `wgmma.wait_group 0` before the epilogue (3047–3086). The local build is `MKW_HOPPER=0` (`sm_120`), so the same smem tile is consumed with `mma.sync.aligned.m16n8k16`. A scripted model of the commit groups for S in {4, 6, 8, 12}, wfirst and not, found no step where stage k's x or w was still incomplete at the wait. The ring itself is what the emulation runs; wgmma SASS was not executed on this GPU.

### PDL K1 to K2

Host encoding (3244–3278): `a.pdl = 1` only for pdl 1; `a.pdlx = 1` for pdl 1 and 3; pdl 2 sets neither wait. `cudaLaunchAttributeProgrammaticStreamSerialization` is set whenever pdl != 0. `kernel_fn` uses 3 then 1 (3497–3498). pdl 2 is only the negative control.

K1 (pdl 3) reads the user hidden states, not the cold K2 output, and writes hot `inter` rows. It does not wait before those reads. Every CTA calls `griddep_launch` on entry (3120) and `griddepcontrol.wait` on exit when `a.pdlx` (3155–3157), including a CTA with no tasks.

K2 (pdl 1) is wfirst on its first task. Weight `cp.async` runs before `griddep_wait`. The inter `cp.async` runs after it (3007–3011). Both are `asm volatile` with a memory clobber, and the wait is too, so those loads are not hoistable above the wait. Forming `xsrc` before the wait is pointer arithmetic on `s_tok` and `a.x`; it does not load the predecessor buffer. Later tasks of the same CTA do not wait again. The exit wait runs as well. Graph replay and the poison runs below completed, so the second wait returns on this GPU.

Cold K2 is the predecessor of hot K1. Hot K1 does not read cold K2's `y`. Hot K2 waits for hot K1, and hot K1 does not exit until it has waited for cold K2, so hot K2's wait implies the cold grid has finished.

### DFL counters

`_hd32` stores `c[4]` from the cold bucket. For 128/512/1024 that is 227, so `_dfl = 17` and `_dff = 3` (2291–2298). `_kw_fused` (3484–3502) launches cold K1 with `dflow`/`dfl`, cold K2 with `dflow` and `v1`, then combine with `nrdy = 32` when df else 0. `combine` (1896–1904) passes a null counter pointer when `nrdy` is 0. When the pointer is set, token 0 threads 0..31 store `rdy[tid] = 0` after `griddep_wait` and before the `y` loads (1606–1607). The all-mkw one-pass entry is not kind `"H"`, does not release, and passes `nrdy` 0.

Continuing exception paths zero the buffer:

- Per-bucket self-test failure (3618–3620): `synchronize`, then `state["rdy"].zero_()`, and that bucket stays on the board path.
- Outer failure (3623–3629): `kw` cleared, `rdy.zero_()` even if `synchronize` throws.
- The r18 hole in `_validate_table` (2642–2646) is in the identical prefix and still zeros `rdy` before a DF retry.

Confirmed on the NOPOLL build (below): every DF self-test failed with rel err nan, bucket 256's hybrid self-test failed the same way, and `rdy` was 0 afterwards with `kw` empty. A K1-only launch on the installed hybrid left `rdy` abs-sum 256; `zero_` cleared it; the next full `kernel_fn` matched the reference and left `rdy` at 0 (`df=17`, `fl=3`). Every judge-like replay and every poison trial that finished also left `rdy` at 0.

`kernel_fn` (3654–3678) still has no `try` around the chain. A Python exception after cold K1 and before combine would leave `rdy` nonzero for a caller that catches and calls again. That is the same shape as board `_fused`. The r18_fc fix, and the hybrid copy of it, cover the prepare paths that continue.

### Hot/cold split and the combine

`mkw_split` (3162–3186) is one CTA, 1024 threads. It counts distinct local tokens with the same first-slot rule as `build_routing` (a later slot of the same expert does not count) and writes `-1` iff `cnt[e] > thr`. `build_routing` (2824–2898; the hybrid zero is 2850–2853) sets that expert's count to 0 iff `hthr > 0` and `c <= hthr`, after the counts are stored and before the token list, with `__syncthreads` on both sides. `c == thr` stays cold. `c == thr + 1` is hot. Both sides use the distinct-token count, not the pair count.

The host does not read the ids back. `_kw_fused` branches only on the prepared entry. `kernel_fn` branches on `bs` and on `KW_MINBS` / `kw_mx`. Grids are `_num_sms() * occupancy` (cached in prepare) for mkw and `_grid(vi, bs, cps)` for the board. Split is `<<<1, 1024>>>`. Device check: 0 mismatches at (256, normal, thr 32), (256, dup, 32), (220, normal, thr 0) and (220, normal, thr 100000). Two calls of `_mkw_grid(..., 256)` both returned 70.

Both GEMMs write the board's pair-indexed `inter` `[bs*8, HD]` bf16 and `y` fp32. Combine reads the original ids, accumulates duplicate-expert gate weights onto the first slot, and skips non-local slots (`ld_dep_f4` after the wait). Crafted bs 220 on the installed hybrid matched the reference: 40 tokens on expert 0 (hot, plus a duplicate slot), 32 on expert 1 (exactly cold), 10 on expert 2 (cold), 68 on expert 3 (hot), the rest non-local. All-cold (`t % 32`) and all-hot also matched, `rdy` 0.

## 3. Prepare budget and SGLang

`prepare` (3636–3640) calls the r18 prepare, then `_mkw_prepare` only when `mode == "fused"`. SGLang imports live only in `_sgl_prepare` / `_sgl_kernel` (2386–2415), called from the board `except` (2607–2610) and from `kernel_fn` when `mode == "sgl"` (3662). Nothing in the mkw build, repack, or self-test imports them.

Local twin prepare (`MKW_LOCAL_S=4`): 56.0 s, mode fused, `kw=[256]`, `kw_mx[256]=484`, `rdy=0`, `sglang` not imported. Board fused self-test 32.1 s inside that. mkw build 22.8 s, repack 23.3 s, mkw prepare total 23.8 s.

On the exact file, with `MKW_LOCAL_S` set after import:

| Injected failure | prepare | mode | kw | rdy | sglang imported | reference bs 1, 33, 257, 1100 |
| --- | --- | --- | --- | --- | --- | --- |
| `_mkw_build` raises | 31.6 s | fused | {} | 0 | no | pass, rdy 0 |
| `_mkw_repack` raises | 25.4 s | fused | {} | 0 | no | pass, rdy 0 |
| `_kw_fused` raises during the self-test | 3.1 s (cubin cached) | fused | {} | 0 | no | pass, rdy 0 |

A board-prepare failure is still the r18 `except`, which can call `_sgl_prepare`. That call site is in the identical prefix. mkw is not compiled on that path, because `_mkw_prepare` runs only after a fused return. This review did not re-time a cold Marlin JIT. The new code does not add a path to it.

## 4. Local gate (RTX 5070 Ti, sm_120, MKW_HOPPER=0)

GPU jobs went through `dev/gpurun`. Python was `.venv-judge/bin/python`. `CUDA_HOME=/usr/local/cuda-13.4`. The emulation twin is `make_hooked.py` then `hook_mkw.py` on `cand_r19_fc.py`: inert `MOE_REV*` / `MKW_REV*` ifdefs plus `MKW_LOCAL_S = 4`. Correctness was run with those env vars unset (`FEATURES` had no `REV*` key). `TMPDIR=/tmp/grok_rev_moe_r19/buildtmp`.

Installed locally: bucket 256 hybrid only, max bs 484. Bucket 512 and 1024 kept the board path (`not runnable above bs 34`, the a4 cold K1). `KW_BIG` kept the board path (`max 484`, not runnable above 1024). W128 at S=4 is 92 KB dynamic at bs 256, occupancy 1, 204 registers. Opt-in limit 101376 bytes.

Judge-like replays: capture `kernel_fn`, fresh inputs every replay, 256 MB cold-L2 read, `reference.check_implementation` every replay, 4 reps, `rdy` abs-sum 0. All passed.

| bs | path |
| --- | --- |
| 1 | board bucket 1 |
| 8 | board bucket 8 |
| 128, and 129 | board bucket 128 |
| 256, 257 | hybrid 256 (`kw256:H`), also skewed, dup, all8, hot1; 257 nolocal was all zeros |
| 384 | board bucket 512 (log-nearer to 512 than to 256) |
| 512 | board bucket 512 |
| 1024 | board bucket 1024 |
| 1100 | chunked board (no one-pass entry) |

Also passed: bs 8 all8, 33 dup, 128 hot1, 128 skewed, 1024 skewed, 1100 dup, 384 hot1.

Slow producer (`MOE_REVSLOW=1`, `MKW_REVSLOW=1`, real waits), NaN-filled `inter` and `y`, FC cold spec from `state["kw"][256]` when the entry is hybrid: 0/21 poisoned, `rdy` 0. Shapes: board 33 and 128, hybrid 200, 256 normal, 256 dup, 256 all8, 300.

mkw pdl-2 control in that same process (no waits): 256 normal 3/3 poisoned, 200 normal 1/3, 256 dup 0/3 (no hot expert; split max count 26), 256 all8 0/3. `rdy` 0 on all 12. The mixed-shape hits show the K2 wait is load-bearing. all8 is a full grid on every SM, so the overlap window did not show up in 3 trials.

NOPOLL (`MOE_REVNOPOLL=1` as well) makes `wait_ready` return immediately. Prepare then rejects every DF bucket (rel err nan at bs 5, 8, 16, 40, 128) and rejects the hybrid self-test (`bs=181`, rel err nan). `rdy` is 0 and `kw` is empty, which is the fallback working. Launching the FC chain anyway, cold pair = `KW_TABLE[256]` = `DEFAULTS[128]` a2 (smem 58304 at bs 256, under 101376): 3/3 poisoned at 200, 256 normal, 256 dup, and 300; 0/3 at 256 all8 (no cold work; mkw still waits). Direct `DEFAULTS[128]` DFL at bs 33 and 128: 6/6 poisoned. `rdy` 0 after every trial, including the failed self-test. The first NOPOLL harness exited 1 for a different reason: after prepare dropped the hybrid it launched the bucket-256 board entry, and that a4 kernel asked for 105984 bytes. That is a harness miss, not a kernel failure. The forced a2 rerun is the control.

## Issues

No functional defect.

Informational:

1. **Comment, low.** `cand_r19_fc.py:3470-3471`. The `_kw_fused` docstring says this path does not touch DF counters and that combine runs with `nrdy` 0. The `"H"` path uses the cold pdl field and passes `nrdy` 32 (3502). Confirmed by reading, and by the K1-only launch leaving `rdy` sum 256 until combine or `zero_`.
2. **Dead assignment, low.** `cand_r19_fc.py:3685`. `_hd32` sets `t = DEFAULTS[b]` and never reads it. The cold entry is `c = DEFAULTS[cold or b]`.
3. **Inherited, low.** `kernel_fn` (3654) does not catch an exception between cold K1 and combine. Prepare does (3618–3629 and the r18 block at 2642–2646). Confirmed by the NOPOLL self-test failure leaving `rdy` 0, and by reading `kernel_fn`.
4. **Coverage, local GPU.** a4 cold (buckets 512 and 1024), W128 at S=8, the one-pass `bs > 1024` path, and wgmma were not executed here. They are the paths the H200 judge ran. This gate covers the new hybrid at bucket 256 with S=4 and `mma.sync`, plus the unchanged board buckets.

## Verdict

CLEAN
