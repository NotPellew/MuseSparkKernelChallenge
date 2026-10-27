# REVIEW cand_r12_frozen_b

CLEAN

`problems/attention_decode/cand_r12_frozen_b.py` md5 `8b7445a0829234ed52af3668608b255f`. Judge `e36e678389fc48cf`: 2.150472×, CI [2.118215, 2.185880], 16/16 passed. Board is `cand_r11_frozen_b.py` md5 `bdb24acdf74b8032582ddb39506dbf14`, judge `6a40ca411b9549c4` at 2.127803×.

The delta is SL only: push merge on sliding and full decode B1, and per-tile `cp.async` mbarriers (PIPE) on full decode B1. Regenerating with `r12/mk_r12frozen.py cand_r11_frozen_b.py <out> --push-b1 --pipe "f1=2,0,8,66,1,1"` matches the candidate byte for byte (`+79/−18`). The WV9 consumer fence is outside that diff.

The O1 racecheck on `wv9_kernel<128,1,2,0,4864>` displays 26 hazards. They are the `cp.async` / mbarrier racecheck blind spot. A sync-load rebuild of that same shape reports 0 hazards. Classification is in the last section. That route is the unchanged r11 full-verify path, and the driver's own "do NOT submit" line is its string heuristic, not this classification.

## Issues

None.

## Notes

1. **info.** SL racecheck of the PIPE kernel prints 12 hazards. They are `LDGSTS` (cp.async) writes against `LDSM` / `LDS` reads inside `sl_kernel<false,8,0,true>`. The sync-load rebuild of those shapes prints 0 hazards. A deleted new-token wait prints 1 hazard, so the tool still reports a missing wait. Log: `/tmp/r12b_review/san_racecheck.log`, `pipe_race_sync.log`, `pipe_pos.log`.
2. **info.** Full B1 ctx 100000 page 1 `dist edges` differs from r11 by max abs `3.815e-06`. KV cache compares equal. Stress of that shape passed relative L2 (0/8 mismatches). The spec is relative L2.
3. **info.** On this RTX 5070 Ti the long-context launches are not the table's cluster size. Sliding B1 ctx 80000 prints `sl/n16/p` and launches geom `(8, 75920, 65536, 8, 1, 1)` (ns 8, push, no PIPE). Full B1 ctx 80000 prints `sl/n2/c66/p/q` and launches `(4, 92392, 81920, 8, 66, 3)` (ns 4, ncl 66, push|PIPE). The tuple is `(ns, smem, qs_off, nw, ncl, push|(pipe<<1))` from `_sl_geom` (`:2917`). Short forced `(2,0,8,66,1,1)` tails did run ns 2 and passed.
4. **info.** `sl_clusters` (`:2763-2764`) queries the non-PIPE kernel `sl_kernel<false,8,0>`. On the frozen sm_120 cubin that kernel is REG 115; the PIPE kernel `sl_kernel<false,8,0,true>` is REG 113, STACK 0. The query is the tighter register case locally. The H200 profile of the scored full-d1 shape launches `sl_kernel<false,8,0,true>`.

## Evidence

Local GPU is an RTX 5070 Ti (sm_120). Jobs went through `dev/gpurun`. Python is `.venv-judge/bin/python`. `CUDA_HOME` is `/usr/local/cuda-13.4`. Logs are under `/tmp/r12b_review/`.

### (a) Delta

`diff -u cand_r11_frozen_b.py cand_r12_frozen_b.py` is `+79/−18`. The regenerated file's md5 equals the candidate. `fence_async` does not appear in the diff. The WV9 lines that do appear are unchanged table entries and the pre-existing `_choice` fallback, carried as context.

Judge walls on the two B1 decode rows (`profiles/cand_r12_frozen_b.e36e678389fc48cf.txt` vs `cand_r11_frozen_b.6a40ca411b9549c4.txt`):

| row | r11 wall | r12 wall | r11 kernel | r12 kernel |
|---|---:|---:|---|---|
| sliding d1 | 7.32 µs | 6.84 µs | `sl_kernel<false,8,0>` 6.1 µs | `sl_kernel<false,8,0,false>` 5.8 µs |
| full d1 | 17.83 µs | 17.03 µs | `sl_kernel<false,8,0>` 10.7 µs + `sl_merge` 2.5 µs | `sl_kernel<false,8,0,true>` 10.0 µs + `sl_merge` 2.4 µs |

The scored sliding kernel is the non-PIPE template. PIPE is the fourth template argument on the full-d1 kernel. The profile's 17.83 µs is the r11 number behind the "17.90" claim.

### (b) PIPE

`sl_kernel` is `template <bool VER, int NW, int MINB, bool PIPE = false>` (`:2113`) with `static_assert(!PIPE || (!VER && NW == 8))`. The host sets `pipe` only when `length == 1` and `nw == 8` (`:2890`), packs it as bit 1 of the launch word (`:2805`), and launches `sl_go<false,8,0,true>` only on that path (`:2810-2811`). The device keeps `p.push` as bit 0.

Per CTA, thread 0 inits `nt` tile barriers at count 32 and one new-token barrier at count 32, then `__syncthreads` (`:2213-2218`). Each issuing lane does up to 16 `cp.async.cg` of 16 B and one `cp.async.mbarrier.arrive.noinc` (`:2233-2238`). The new-token row is skipped by the async copy and stored by warp 0, which then `mbarrier.arrive.release.cta` on `ntbar` (`:2276-2280`). The consumer `mbarrier.try_wait.parity.acquire.cta` on phase 0, and on `ntbar` when `k == (ncached>>5)-t_lo` (`:2323-2327`). After the tile loop, `cp.async.wait_group 0` then `__syncthreads` (`:2336-2337`). Barriers are single-use phase 0 and re-inited every launch. `.noinc` is an arrival, not `expect_tx`. The acquire wait is the proxy for the async copies.

Forced short tails at ctx 1, 31, 32, 33, 63, 64, 2048, and 9000 with `(2,0,8,66,1,1)`, plus page-16, pipe-only, and sliding push shapes, passed eager and three graph replays (`probe.log`, `PROBE ALL OK`). Relative L2 on those rows is about 1e-3 to 6e-3.

### (c) Push

Push on decode B1 is the same cluster-mbarrier path the board already uses for sliding d16/d32. `p.push` is taken from the launch argument each call (`:2804`). `ncl > 1` writes `ws`/`wsl` and PDL-launches `sl_merge`. Empty splits still store zeros and `-inf`. Graph replay re-runs the init. Stress replays with a fresh input and a reference check every replay passed, including the new push shapes.

### (d) Numerics and SL sanitizers

| run | result |
|---|---|
| `harness_ad.py --set tests --graph` | 32 PASS, ALL OK |
| `--set scored --graph` | 24 PASS, ALL OK |
| `--set nearby --graph` | 22 PASS, ALL OK |
| `r12/attn_stress.py`, 23 shapes × 8 replays, fresh input and reference every replay | ok=23 fail=0 |
| memcheck, SL shapes including PIPE | ERROR SUMMARY: 0 |
| synccheck, same | ERROR SUMMARY: 0 |
| racecheck, same, no `--racecheck-memcpy-async no` | 12 hazards, then `done ALL OK` |
| racecheck, `-DSL_SYNC_LOAD` on the PIPE shapes | 0 hazards |
| positive control, non-PIPE `__syncthreads` removed | 1 hazard on `cp_async16` writes |
| positive control, the single `mbar_wait_cta0(ntbar)` deleted | 1 hazard, `ldsm_x4` / `lds32` vs the PIPE kernel write |

Bitwise r12 vs r11, output and KV cache, is equal on the compared shapes except the one abs-diff in note 2. Cache compares equal there too. Out-of-band controls (ctx 5000, ctx 9000, page 64, batch 2) stay on the r11 route and compare equal.

Representative SASS of the 12-hazard log, frozen cubin `ad_m1_8cd933` (sm_120, `-O3 -DWV_EMU`, no lineinfo): `/*25c0*/ LDGSTS.E.BYPASS.128` and `/*44b0*/ LDSM.16.M88.4`.

### (e) Routes

Printed tables (`probe.log`):

```
r12  fB1L1:sl/n2/c66/p/q   sB1L1:sl/n16/p
r11  fB1L1:sl/n2/c132      sB1L1:sl/n16
```

The other eight printed rows match, including every WV9 upgrade (`15136`, `14848`, `4864` all `ok`).

`_TABLE` gains one key, `(False, 1, 1, 16, 2, 1) -> ('sl', (2, 0, 8, 66, 1, 1))` (`:3202`). `_TABLE_R12A` is the pre-pipe table (`:3201`). If the pipe bit is set and `_sl_usable` fails, `_choice` takes `_TABLE_R12A` (`:3250-3252`). That key is in `_TABLE_R12A` as the r11 `n2/c132` push entry, so the `[:5]` arm is not the one that fires for it. `_heuristic_sl` does not set pipe or push.

Span filter is `[0.8, 1.25]` of `_TUNED_SPAN` (full 83000). ctx 66400, span 66401, ratio prints 0.8000 and stays on `sl/n2/c66/p/q`. ctx 66398, span 66399, prints 0.8000 and both candidates take c1 (`66399/83000 = 0.799988`). ctx 103750, span 103751, prints 1.2500 and both take c1 (`103751/83000 = 1.250012`). Page 64, batch 2, q_len 8, and dp heads do not land on PIPE or the new push. Sliding d16 stays `sl/n6/p`.

## O1 racecheck classification

**Blind spot, not a real shared-memory race.** Sync-load of the same route reports 0 hazards. Memcheck and synccheck of the same route report 0 errors.

### What was reproduced

`h200/dev1028/o1.sh --shapes 33` through `dev/gpurun`, `OKC_MEM=12G`, output `/tmp/r12b_review/o1out/o1/`. The completed 16:01 driver scope peaked at 11.9G; caps of 8G and 10G were OOM-killed at the start of racecheck, before a summary. The 12G run finished in 61 s, exit 0.

The driver hardcodes `h200/candidates/attention_decode/round13/cand_r11_frozen_b.py`, which is byte-identical to `problems/attention_decode/cand_r11_frozen_b.py` (md5 `bdb24acd…`). The r12 delta does not change the WV9 device body.

Route evidence, eager, no sanitizer:

```
[b=33] check=ok route=void wv9::wv9_kernel<128, 1, 2, 0, 4864>(wv9::Params),void wv9t::merge_t<4>(wv9t::MParams)
```

Relative L2 `8.560e-02`, worst row `1.201e-01`, bound 0.150 (`o1_shapes.json`).

Sanitizer flags are `o1.sh:42`: `--tool $tool --kernel-name regex=wv9 --launch-count 400 --target-processes all`. There is no `--racecheck-memcpy-async no`.

| tool | summary |
|---|---|
| racecheck | `RACECHECK SUMMARY: 26 hazards displayed (25 errors, 1 warning)` |
| synccheck | `ERROR SUMMARY: 0 errors` |
| memcheck | `ERROR SUMMARY: 0 errors` |

The warning is `Maximum number of hazards reached` (log line 8). The 26 lines are a display cap. Per-site counts in the log run from about 74k to 274k. The write-PC set and the read-PC set match `h200/results/dev1028/o1/san_racecheck.log` exactly.

The driver's summarizer then prints `DECISION O1: HAZARDS … real={'racecheck': 25, …} fp-async={'racecheck': 0, …} -> do NOT submit this route`. That bucket is a string test (`o1_attention_san.py:125-127`): only a line containing `Invalid memcpy_async` counts as the false positive. These reports say `Race reported between Read access` / `Write access`, so they increment class `Race` and land in `real`. The SASS class is below.

### Why the r11 review reported 0

`REVIEW_grok_r11b.md:179` matches `r11/gate/cand_r11_frozen_b_san_racecheck.log`, which ends `RACECHECK SUMMARY: 0 hazards`. Two differences from O1:

1. `r11/gate_r11.sh:47` adds `--racecheck-memcpy-async no` on the normal racecheck only. That flag hides async-memcpy hazards. O1 does not pass it. The r11 sync-load racecheck (`gate_r11.sh:51`) does not pass it either, and that log is also 0 hazards, on the short list below.
2. `SAN_SH` (`gate_r11.sh:45`) tops out at ctx 3000. The static-SYNC 4864 rows in the r11 log are B36 ctx 600, B3 ctx 1500, and B50 ctx 400. O1 is B33, ctx 20000, q_len 8, page 1, full, with `--launch-count 400`, and it hits the hazard cap.

### The `_cid9` remap

`_cid9` (`:6987-6995`), when the device is not sm_90 and `bn == 128`:

```
bn, st, mode = (128, 1, 0) if mode == 0 else (64, 3, mode)
```

`nld` and `var` stay. The board tuple `(128, 4, 2, 0, 0)` is upgraded by `_R11_UP` (`:7015`) to `(128, 4, 2, 0, 4864)` (VAR bits TS+DS+LD = 256+512+4096). Emulation of that upgraded tuple is `(128, 1, 2, 0, 4864)`. The kernel that ran is `wv9_kernel<128,1,2,0,4864>`. MODE stays 0 (static SYNC). Stages become 1. This is not a `(128, 1, 0)` kernel, and it is not the H200 BN64 OVL config `(64, 6, 2, 1, 14848)`.

`Lay` for BN=128, ST=1, TS (`:5907-5915`): `TB = 0x4000`, `VTB = 2*9216 = 0x4800`, `SB = 2*TB+VTB = 0xC800`, `QOFF = ST*SB = 0xC800`. Stage 0 is K `[0, 0x4000)`, V raw `[0x4000, 0x8000)`, V^T `[0x8000, 0xC800)`, Q at `0xC800`. NOFC is bit 4 and is clear, so the consumer still executes `if (!NOFC) fence_async_smem()` (`:6390`).

### The 26 hazards are instruction PCs

`0x1e40` and `0x29c0` are program counters of the write accesses, not shared-memory addresses. SASS is `nvdisasm -c` of `~/.cache/torch_extensions/py312_cu130/ad_m2_a3930f4c5933/ad_m2_a3930f4c5933.so` (the M2 cache hit; function `_ZN3wv910wv9_kernelILi128ELi1ELi2ELi0ELi4864EEEvNS_6ParamsE`, `/tmp/r12b_review/m2.sass` from line 7029). Build flags match the sanitizer module: `-O3`, `sm_120`, `-DWV_EMU`, no lineinfo. Every hazard write in that function is `LDGSTS.E.BYPASS.128.ZFILL` or `.ZF` (`cp.async.cg` 16 B, zero-fill). Every hazard read is `LDS` or `LDSM.16.M88.4`. The reported set has no `STS`, no `HMMA`, and no `WGMMA`. `WV_EMU` lowers the operand reads to `LDS`/`LDSM`.

| PC | opcode | shared address |
|---|---|---|
| `0x1e40` | `LDGSTS.E.BYPASS.128.ZFILL` | `[R19+0x4c00]`, V raw |
| `0x29c0` | `LDGSTS.E.BYPASS.128.ZFILL` | `[R19+0x7c00]`, V raw |
| `0x1660` | `LDGSTS.E.BYPASS.128.ZFILL` | `[R19]`, K raw |
| `0x29b0` | `LDGSTS.E.BYPASS.128.ZFILL` | `[R19+0x3c00]`, K raw |
| `0x0ad0` | `LDGSTS.E.BYPASS.128.ZFILL` | `[R15+0xc800]`, Q at `QOFF` |
| `0x3080`…`0x31f0` | `LDS` | `[R+0x4000]`, V raw |
| `0x3fb0`, `0x4090` | `LDSM.16.M88.4` | `[R149]`, `[R148]` |
| `0x3fc0`…`0x4210` | `LDSM.16.M88.4` | register-indirect, offsets `0`…`0x3800` |

The 16 V-tile writes cover `[R19+0x4000 .. +0x7c00]` in steps of `0x400`. The 16 K-tile writes cover `[R19+0 .. +0x3c00]` the same way. No displacement in the hazard set reaches V^T (`0x8000`) or the barrier block (`BOFF = 0xE800`).

Pairing in the log:

- Each `LDS` at `0x3080`–`0x31f0` is reported against V-tile `LDGSTS`, including `0x1e40` (`[R19+0x4c00]`) and `0x29c0` (`[R19+0x7c00]`).
- `LDSM` sites `0x3fc0`–`0x4210` are reported against K-tile `LDGSTS` (`0x1660` is `[R19]`).
- One report lists the write first: `LDGSTS` at `0x0ad0` (`[R15+0xc800]`, the Q tile) against `LDSM` at `0x3fb0` and `0x4090`, 274432 hazards each.

That is `cp.async` vs `ld.shared` / `ldmatrix` of the K, V, and Q tiles. It is not `st.shared` vs `ld.shared`, and it is not a wgmma operand read on this binary.

### Sync-load of the same route

`r11/san_wv9.py` mode `syncload` rebuilds WV9 with `-O3 -gencode sm_120 -DWV_EMU -DWV9_SYNC_LOAD -lineinfo` (`san_wv9.py:28-29`). `WV9_SYNC_LOAD` replaces `cp.async.cg` with `st.shared.v4.b32` and `cp.async.mbarrier.arrive.noinc` with a plain `mbarrier.arrive` (`cand_r12_frozen_b.py:5661-5669`). The comment there says racecheck does not follow `cp.async.mbarrier.arrive` across threads. The consumer wait is unchanged: `mb_wait` is `mbarrier.try_wait.parity` without `.acquire` (`:5675-5679`), then `fence.proxy.async.shared::cta` because NOFC is clear.

Command, same sanitizer flags as O1, no `--racecheck-memcpy-async no`, candidate `cand_r12_frozen_b.py` (same WV9 body):

```
compute-sanitizer --tool racecheck --kernel-name regex=wv9 --launch-count 400 --target-processes all \
  .venv-judge/bin/python r11/san_wv9.py cand_r12_frozen_b.py syncload \
  "batch 33, ctx 20000, heads tp8, layer full, page 1, q_len 8"
```

`/tmp/r12b_review/o1_syncload_race.log`:

```
syncload WV9 build ok; merge_t off: True
PASS wv9/s4/bn128/st4/ld2/sync/mt up=(128, 4, 2, 0, 4864) | batch 33, ctx 20000, … | relative L2 error 8.672e-02 (worst row 1.496e-01)
done ALL OK
========= RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)
```

`merge_t` is off in that process (`_mt_ok()` is false until M2 is loaded). The 26 hazards are all inside `wv9_kernel`, so the missing merge kernel is not where they were. The `/mt` in the route string is the pre-existing label that follows the `"t"` flag. The upgrade printed is still `(128, 4, 2, 0, 4864)`, and `_cid9` applies at launch the same way as the normal run.

Q on this non-FUSE route is `issue_q` before the tile loop (`:6098`). The `qfull` wait is `if (FUSE)` only (`:6371`). Those Q copies are prior `cp.async` of the same loader threads, so the first tile's `cp_arrive_noinc(landed(s))` (`:6163`) completes them too. The `0x0ad0` vs `0x3fb0`/`0x4090` report is that ordering, which racecheck does not connect. Sync-load turns the same copies into `st.shared` plus a plain arrive, the consumer still waits `landed`, and the report is gone. Relative L2 stays inside the 0.150 bound (`8.672e-02`, worst row `1.496e-01`, `PASS`).

### Relation to the H200 2,688

`dev/research/RENTAL_2026-10-27.md:30` says WV9 memcheck and synccheck are 0, and racecheck is 0 outside the known mbarrier/`cp.async` blind spot, with 2,688 hazards of that class on BN64 OVL. BN64 OVL is the other upgrade, `(64, 6, 2, 1, 0) -> (64, 6, 2, 1, 14848)`, six stages, MODE 1, measured on the H200. The 26 hazards here are the same tool class (async copy vs a later shared read, invisible through `cp.async.mbarrier.arrive`) on a different kernel: the sm_120 one-stage emulation of static SYNC 4864. This GPU does not run the H200 `wv9_kernel<128,4,2,0,4864>` wgmma binary. The hazards O1 displayed are the emulation kernel's, and the sync-load rebuild of that kernel clears them.
