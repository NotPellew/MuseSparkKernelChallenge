# PRESUBMIT review (Opus): cand_r10_frozen_e.py (round 10, F-e)

- **Check:** job 5ac71a4903ea4d8e, done: **2.1023x [2.071, 2.149], 16/16 passed** (paired estimate ~2.05-2.06: the
  code-identical decode C1 shapes drew ~4% fast in this run, NOTES round 10).
- **Board file:** cand_r4_frozen_d.py (1.852x). **Previous lead:** cand_r9_frozen_b.py (c94d30f8 1.985x; my review
  PRESUBMIT_opus_r9b.md: CLEAN with MAJOR M2, mixed-length B16/B32 full verify 1.32-1.52x slower than the board).
- **Reviewed:** 2026-10-26 UTC. No okc check or submit was spent; only read-only `okc status`. The reviewed file was not
  modified. Scratch: /tmp/r10erev/ (sm_90a SASS + scanners, CPU models, GPU drivers; logs in run/).
- Kimi's parallel review (dev/research/kimi_presubmit_attention_r10e.md) was not read.

**Verdict: CLEAN.** No blocker, no correctness or rules defect, and r9b's MAJOR M2 is resolved. The TU split now
covers the whole mixed band: the judge measured 1.87-2.77x over r9b's static split there, which puts it about
1.4-1.8x ahead of the board's h128 route. Every class whose route changed against the board file has judge evidence
of being faster, with 0 bad replays. What remains is minor: interpolated (not measured) speed at a few batch sizes,
the real-sm_90a sanitizer run still owed, a cosmetic label, and invariants to keep.

What was checked, in one line each:
- hash MATCH; file mtime 05:28 UTC < job created 06:06 UTC; md5 ebc0f6f2 = pin round10/52_r10_frozen_e.py.
- Diff vs r9b read hunk by hunk (17 hunks, 438 added lines); all CUDA strings except `_MT_CU` and the 2 WV9_CFGS
  lines are byte-identical to r9b's, so the r9b WV9 review carries; the new device code is merge_t / merge_tu and the
  now-instantiated TU (VAR 32) paths of wv9_kernel, which I read in full.
- sm_90a SASS (nvcc 13.4, the exact M2 source and flags): PDL contract holds in all 4 merge kernels and wv_merge;
  TU wv9_kernel 168 regs, 0 stack/local, setmaxnreg 64/216, no ACQBULK; register-hazard scan 0 hits.
- TU slot coverage proven 3 ways: CPU model of the device formulas (60,000 random cases, 0 bad), NaN-poisoned
  ws/wsl/out on the GPU (132 shapes, 0 bad), compute-sanitizer.
- compute-sanitizer on merge_t / merge_tu / TU wv9 (emulation): memcheck 0, synccheck 0, racecheck 0 (cp.async build
  and sync-load build); positive control fires.
- Judge-like replays (capture once, fresh inputs, 256 MB L2 flush, reference check on every replay): **38 shapes,
  1,178 checked calls, 0 bad** (TU B5-32 incl. the mixed band, guard edges, kv 1/64 and 4, T < G; B1-4 static;
  sliding B16-40; off-WV9 controls).
- Capture-first: 4 / 4 PASS (TU, sliding WV9 + `_pre_kernel_r` RoPE, untuned sliding B24, static B3).
- Routing sweep (judge view: sm_90a ids, FA3, all builds): only full verify B1-32 and sliding verify B16-40 differ
  from the board file; both classes have H200 evidence of being faster.
- Import budget re-derived independently: worst case 245 s at +15% with late failures (250 s at 1.0x), <= 270 s up to
  1.5x; the whole run stays far below 15 min.

## 1. Proof that the file is what the check ran
- `python3 dev/okc_hash.py 5ac71a4903ea4d8e problems/attention_decode/cand_r10_frozen_e.py` ->
  **MATCH** job=5ac71a4903ea4d8e problem=muse_attention_decode status=done.
- md5 ebc0f6f2eebacce8e1e2a306f565bd81 = h200/candidates/attention_decode/round10/52_r10_frozen_e.py. File mtime
  2026-10-25 05:28:26 UTC < job created_at 06:06:17 UTC.
- Judge log: `[m1] ... 48.8s`, `[m2] ... 38.0s`, table `fB16L8 / fB32L8: wv9/s132/bn128/st4/ld2/ovl/mt`,
  `sB16L8: wv9/s8/bn64/st6/ld2/ovl/mt`, `sB32L8: wv9/s4/bn64/st6/ld2/ovl/mt`, `fB1L8: wv9/s132/bn64/st6/ld2/ovl`; no
  `[prep] ... skipped` line.

## 2. What changed against r9b (diff read line by line; line numbers are cand_r10_frozen_e.py)
1. :28 `_IMPORT_T0 = time.time()` before `import torch` (the build clock includes the torch / triton / sgl_kernel
   imports: conservative).
2. :3109-3111 table: full B16 / B32 -> TU OVL `(132, (128, 4, 2, 1, 32), 't')`; sliding B32 -> static BN64 OVL s4 + "t";
   sliding B16 -> s8 + "t". Same exact keys and span guard as before.
3. :3161 `_choice`: a sliding wv9 route without merge_t (`not _mt_ok()`) falls back like an unusable WV9 route
   (`_TABLE_R8` = the board's SL routes).
4. :3182-3188 untuned sliding verify 16 <= B <= 40 -> WV9 BN64 OVL s(128 // B) + merge_t, only if `_mt_ok()` and
   `_wv9_ok`; placed before the SL rule.
5. :3193-3203 untuned full verify (q_len > 1): B1 BN64 OVL s132 + wv_merge; B2-4 BN128 SYNC s(128 // B) + wv_merge;
   B5-32 TU OVL + merge_tu (needs `_mt_ok()`); each gated by `_wv9_ok`; else the old h128 / hyb rules.
6. :3444-3445 `_fmt` label "/mt" (label only).
7. :6562-6563, :6569-6570 `WV9_CFGS += X(128, 4, 2, 1, 32)` (emulation twin `(64, 3, 2, 1, 32)`).
8. :6700-6725 `_run_wv9`: `mt` (static: ns <= 16; TU: batch <= 32; both need `_mt_ok()`); `q8 = _pre_r(data)`;
   `wv9_launch(..., nomerge = int(mt))`, then `wv9m_launch` (PDL) with `seq`, `window` and
   `tu_bn = _cid9(c) & 255` (the compiled BN).
9. :6731-7035 `_MT_CU` (merge_t<4/8/16>, merge_tu<8>, wv9m_launch), `_mt_ok`, `_m_flags`, `_m1_module`, `_m2_module`.
10. :7038-7090 `_pre_kernel_r` / `_pre_r`. :7092-7112 `_BUILD_EST`, `_PREP_DEADLINE_S = 270`, `_admit`.
    :7115-7162 `_init`: M1 -> C1 / SL / WV -> M2 -> WV8 / WV9, each admitted.

## 3. New device code, read in full
**merge_t** (:6791): warp per row (`rg = blockIdx * 8 + warp`, `act` warp-uniform), lane = 2 dims, MAXP 4 / 8 / 16 >=
nsplit (host dispatch, TORCH_CHECK nsplit 1..16). Loads unconditional with the index clamped to split 0 and weight 0
past nsplit (finite data x 0). Static slot `(b * nsplit + c) * 128 + j * 16 + h` = the consumer's
`g.slot = b * nsplit + sp`. Gate row and `v_scale` before `griddepcontrol.wait`; `if (!act) return` after it is
warp-uniform; RMSNorm by 5 full-mask xor-shuffles with all 32 lanes present. Every out row (B*L*16 x 64) is written
by exactly one warp.

**merge_tu** (:6865) + `mt_tu_slots` (:6838): the full warp (inactive warps too) recomputes request b's
`(off_b, n_b)` before the wait, from inputs only (`seq`, B, L, window, `tu_bn`, nsplit = G), with the same
expressions as `wv9::tu_scan` (:5749): nt with the window `lo`, inclusive shfl_up scan, T from lane 31,
`cf = cof(excl)`, `n = cof(incl - 1) - cf + 1`, second scan for `off`. `tu_bn` on the host is `_cid9(c) & 255`, which
is the BN the main kernel was compiled with (`wv9_launch` sets `p.tu_bn = cfgid & 255` from the same id), G = ns =
132 in both launches, and seq / window / L / B are the same tensors and values. The nb loop is warp-uniform, chunks of 8
with every load in flight, clamped reloads of slot c0 (always written) with weight 0. Online rescale between chunks:
`sc = 0` while the running max is -inf; an all-empty chunk keeps `sc = 1` and adds 0. `den = 0` gives out = 0, never
NaN.

**TU paths of wv9_kernel** (VAR 32; R9 source, first routed in F-d):
- Segment table (:5824-5843): warp 0 builds it from `tu_scan` over this CTA's tile range [cT/G, (c+1)T/G).
  `has` = non-empty intersection, or an empty CTA strictly inside a request's CTA range (it writes an empty
  partial so the slot range has no hole). Slot = `off_b + (c - cf_b)`. A `__syncthreads` precedes the
  `launch_dependents` and every role reads the table.
- Loader: `advance` walks (segment, tile); `ptload` clamps the segment index and marks tiles past the last segment
  invalid. At a segment's first tile the q tile goes into slot `sgi & 1`, after
  `mb_wait(qempty(sgi & 1), ((sgi >> 1) - 1) & 1)` for segments >= 2. Its cp.async copies are ordered before the
  same k's `cp.async.mbarrier.arrive.noinc` on landed, so the landed -> full -> consumer chain that publishes K
  also publishes Q.
- Consumers: per segment they reset m / l / o and use flat stage index `kf0 + k`. Each consumer thread releases
  every tile exactly once, as in r9b (SYNC, and OVL prologue / loop / epilogue). After a segment's partial is
  written, all 256 consumer threads arrive on `qempty(sgi & 1)`, which matches the 256 it was initialized with.
  `kf0 += nt_s`, so `ntall` is the same in every role.
- Deadlock: the loader's qempty wait for segment sgi - 2 depends only on consumers finishing tiles the loader has
  already issued. `ST >= 2` for OVL still holds.
- Empty CTA (nseg 1, nt 0): no loads, waits or arrives. It writes o = 0 and lse = -inf, and its unused qempty
  arrive is never waited on.
- Registers: setmaxnreg 64 x 128 + 216 x 256 = 63,488 <= 168 x 384.

**_pre_kernel_r** (:7046): the same expressions as `_pre_kernel` in the same order. Even d is `xe cs - xo sn`, odd d is
`xe sn + xo cs` (= `xp sn + xn cs`), angle `pos * invf[d // 2]`. The partner comes from reshape [HP2, 32, 2] + split
(row-major, pairs (2i, 2i+1)) instead of a second load. V is stored un-normalized `x / vsc`, K normalized + roped,
and gate rows (h >= 20) are masked. It was bit-identical to `_pre_kernel` locally on 6 shapes (r10/test_pre_r.py) and
is judge-checked on every timed WV9 call since R10-5.

## 4. Lessons 1-8
- **L1 (weights): n/a, clean.** No weights. New allocations are per-call (q8 E4M3, FP32 ws / wsl, bf16 out) in the
  graph pool. Nothing derived from `data` is cached; `_M1` / `_M2` hold only modules.
- **L2 (PDL): clean, verified in sm_90a SASS** (/tmp/r10erev/sass/m2.sass, the exact `_WV8_CU + _WV9_CU + _MT_CU`
  built by load_inline with `-O3 -gencode=arch=compute_90a,code=sm_90a`, as `_m2_module` on major 9).
  Param offsets: ws 0x210, wsl 0x218, qkv 0x220, v_scale 0x228, seq 0x250.

  | kernel | regs | loads before ACQBULK | ws / wsl loads after ACQBULK |
  |---|---|---|---|
  | merge_t<4> | 28 | v_scale (LDG.E.CONSTANT), gate (LDG.E, qkv + 0x500) | 4 x LDG.E.STRONG.GPU + 4 x LDG.E.64.STRONG.GPU |
  | merge_t<8> | 48 | gate (v_scale sunk after the wait) | 8 + 8 STRONG.GPU |
  | merge_t<16> | 80 | v_scale, gate | 16 + 16 STRONG.GPU |
  | merge_tu<8> | 64 | seq[lane] (LDG.E.CONSTANT, c[0x250]), v_scale, gate | 8 + 8 STRONG.GPU (in the chunk loop) |
  | wv9::wv_merge (TU fallback) | 80 | seq (tu_scan), gate x2 | 6 + 12 STRONG.GPU |

  All the pre-wait loads are inputs: no kernel of the call writes qkv, v_scale or seq_lens. `wv9_kernel` (all 3
  configs, TU included) has no ACQBULK; its PREEXIT follows the segment table / barrier init `BAR.SYNC`. It is
  launched with `<<<>>>` from `wv9_go`, so it is stream-ordered after `_pre_kernel_r`. Between `wv9_launch(...,
  nomerge = 1)` and `wv9m_launch` no other work reaches the stream (the tensors are allocated before them), so the
  merge's PDL primary is wv9_kernel. Invariant (unchanged): the pre-wait input loads are correct only while
  wv9_kernel itself is never PDL-launched.
- **L3 (cp.async / mbarrier / wgmma; sanitizer): clean.** The r9b invariants hold: the barrier counts
  64 / 64 / 320 and every thread's single release per tile are unchanged, and TU adds qempty x2 (256) as read in
  section 3. TU OVL SASS: QK `QGMMA.64x128x32` x2 (S R24-R87), PV RS `64x64x32` x4 (o R88-R119, A R120-R135),
  `DEPBAR.LE gsb0 0x1` then `0x0` in the loop. Register-hazard scan (/tmp/r10erev/regscan.py, linear, by commit
  group) finds 0 non-wgmma accesses to in-flight accumulator or A registers in all 3 configs (4 / 2 / 4 groups).
  USETMAXREG TRY_ALLOC 0xd8 / DEALLOC 0x40 (TU), 0xe0 / 0x38 (the r9b configs). 0 LDL / STL.
  merge_tu was not entirely unsanitized before: r10/profiles/local_dfix.log has a memcheck 0 / racecheck 0 run
  (`kns=merge_t` also matches merge_tu), but no synccheck and no sync-load racecheck. Those are new here.
  compute-sanitizer (CUDA 13.4, RTX 5070 Ti, `--kernel-name kns=wv9` = wv9::wv9_kernel, wv9::wv_merge,
  wv9t::merge_t, wv9t::merge_tu; driver /tmp/r10erev/san10.py). There were 12 cases through the file's own
  `kernel_fn`, each output reference-checked and PASS:
  - TU + merge_tu: B5 ctx 100 (T < G, 122 empty CTAs); B32 ctx 150 mixed q_len 4; B12 ctx 700 mixed page 16
    q_len 7 kv 1/64; B16 ctx 3000 agentic; B7 ctx 2000 mixed page 64 edges.
  - static + wv_merge: B3 s42; B1 s132; B2 s64 page 16 kv 1/64.
  - sliding static + merge_t: B16 s8, B24 s5 page 16 q_len 5, B40 s3 ctx 300, B17 s7 page 64 q_len 2 kv 1/64.

  | tool | build | result |
  |---|---|---|
  | memcheck | the file's cp.async emulation build | **0 errors** |
  | synccheck | same | **0 errors** |
  | racecheck | same, `--racecheck-memcpy-async no` | **0 hazards** |
  | racecheck | M2 rebuilt with `-DWV9_SYNC_LOAD` (sync copies + plain arrive; merge_t / merge_tu in use) | **0 hazards** |
  | racecheck positive control | file build, async-copy tracking on, 1 TU case | 2 hazards (the known cp.async.mbarrier class: the filter is live) |

  Uncovered locally, as in r9b: QGMMA, setmaxnreg, ST 4 and BN128 for TU (the emulation runs mma.sync, BN64 ST3
  TU), and real cp.async.mbarrier completion. These are covered by the SASS checks above and by the judge (every
  timed call reference-checked, ~4,500 lab replays 0 bad). Rental item `attention.nx.r9.san.wv9` should move to this
  file.
- **L4 (guards, nearby shapes): clean.**
  - *Slot range = tu_scan's:* by reading (section 3), and by a CPU model of the device integer formulas
    (/tmp/r10erev/tu_sim.py): 60,000 random cases, B 1-32, L 1-8, BN 64 / 128, G in {132, 1, 2, 7, 64, 131, 133, 192},
    full and window, tiny / agentic / mixed lengths. Every tile is in exactly one segment, request b's slots are
    exactly [off_b, off_b + n_b), each slot is written once, max slot < G + B (= `nslot`), <= 32 segments per CTA,
    n_b >= 1: **0 bad**.
  - *The split covers every request:* the same model, plus NaN-poisoned workspaces on the GPU
    (/tmp/r10erev/poison10.py: the module's `torch.empty` returns NaN-filled fp32 / bf16 tensors). A read of any
    unwritten ws / wsl slot, or any unwritten out element, would then show as NaN even with weight 0. **132 shapes,
    0 bad**, all on WV9: TU B5-32 at ctx 20 / 200 / 3000 / 20000 mixed, q_len 8 / 3, page 1 / 16; static B1-4 at
    ctx 10 / 1000 / 30000 page 64; sliding B16-40 at ctx 10 / 300 / 2047 / 5000, edges, page 1 / 64. Max err /
    bound 0.594.
  - *Routing* (/tmp/r10erev/route_sweep.py, CPU, judge view: capability 9.0 so `_cid9` is the identity, FA3, every
    build served, sm_90a config ids; B 1-41 x full / sliding x q_len 8 / 4 / 1 x page 1 / 64 x ctx 80K agentic /
    20K mixed / 3K / 200K fixed; compared with cand_r4_frozen_d.py under the same fakes):
    - Full verify, any span: B1 `wv9/s132/bn64/ovl` (board: wv in the guard, else hyb); B2 / B3 / B4 `wv9/s64 /
      s42 / s32 bn128 sync` (board hyb); B5-7 TU (board hyb); B8-32 TU (board h128); B33+ h128 (= board).
    - Sliding verify: B16 s8, B17-18 s7, B19-21 s6, B22-25 s5, B26-32 s4, B33-40 s3 (board SL n6 / n7); B1-15 and
      B41 = board.
    - Decode (q_len 1), dp heads (hyb) and everything else: identical to the board.
  - *Speed of every changed class vs the board's route (H200, lab replays reference-checked, 0 bad):*

    | class | evidence | vs board route |
    |---|---|---|
    | full B16 / B32 agentic 80K (scored) | F-e 119.68 / 220.05 us vs board 161.46 / 297.38 | 1.35x / 1.35x |
    | full B16 / B32 guard edges 64K / 96K, kv 1/64 | R10-2 static 1.18-1.22x vs h128; R10-4 TU vs static x1.00-1.03 | ~1.2-1.25x |
    | full B16 / B32 mixed ctx 16.6K-26K (r9b's M2) | R10-4 TU vs static x1.87-2.77; R10-2 static vs h128 ns16 / ns8 0.66-0.75 | ~1.4-1.8x |
    | full B8 / B24 agentic, mixed | R10-4 TU vs h128 x1.35 / x1.40, mixed x1.74 / x3.59 | faster |
    | full q_len 4, page 64 + kv, ctx 50K / 100K, B32 30K mixed | R10-4 x1.33, x1.19, x1.32 / x1.35, x3.87 | faster |
    | full B2 / B4 | R10-4 static vs hyb x1.49 / x1.50 (B4 mixed x1.29) | faster |
    | full B1 out of guard | R10-2 vs hyb x1.55 / x1.58 (ctx 50K / 120K) | faster |
    | sliding B16 (+ q_len 4, page 16 + kv, ctx 3K) | R10-5 vs sl/n6/w16 x1.072 (x1.074, x1.052, x1.079); F-e 15.68 vs F-d 17.16 us | 1.05-1.09x |
    | sliding B24 / B32 / B40 | R10-5 x1.38 (B24), x1.29 (B32); R10-2 x1.78 (B40, before _pre_r) | faster |

    Interpolated rather than measured (minor m1): full B3 and B5-7 (bracketed by B2 / B4 at x1.37-1.50 and B8 at
    x1.35), sliding B17-23 / B25-31 / B33-39 (bracketed by B16 x1.07 and B24 / B32 / B40), and full verify at very
    short contexts (< 3K) on TU. No measured class is slower than the board.
  - *Judge-like replays* (/tmp/r10erev/jl10.py; `kernel_fn` captured once per shape with the file's own routing;
    every replay = fresh `reference.generate_input` copied into the captured buffers + 256 MB L2 flush + replay +
    full `reference.check_implementation`): **38 shapes x 31 = 1,178 checked calls, 0 bad** (log
    /tmp/r10erev/run/jl.log). Routes are the local emulation's labels: TU BN128 OVL runs as BN64 ST3 TU locally, and
    the empty column counts replays where a TU CTA owned no tile (T < 132) or a static split was empty.

    | route (file's own) | shape | bad | max err/bound / worst-row/(5 bound) | seq seen | replays w/ empty |
    |---|---|---|---|---|---|
    | wv9/s132/bn128/st4/ld2/ovl/mt | B16, 80000, full, p1, agentic, L8, coherent | 0/31 | 0.339 / 0.185 | 74015-85992 | 0 |
    | wv9/s132/bn128/st4/ld2/ovl/mt | B32, 80000, full, p1, agentic, L8, coherent | 0/31 | 0.341 / 0.209 | 74010-85983 | 0 |
    | wv9/s132/bn128/st4/ld2/ovl/mt | B16, 16600, full, p1, mixed, L8, coherent | 0/31 | 0.362 / 0.172 | 567-66400 | 0 |
    | wv9/s132/bn128/st4/ld2/ovl/mt | B16, 25900, full, p1, mixed, L8, soft | 0/31 | 0.480 / 0.151 | 888-103600 | 0 |
    | wv9/s132/bn128/st4/ld2/ovl/mt | B32, 20000, full, p1, mixed, L8, normal | 0/31 | 0.587 / 0.212 | 523-80000 | 0 |
    | wv9/s132/bn128/st4/ld2/ovl/mt | B32, 25900, full, p1, mixed, L8, edges, kv 1/64 | 0/31 | 0.582 / 0.204 | 750-103600 | 0 |
    | wv9/s132/bn128/st4/ld2/ovl/mt | B16, 62000, full, p1, agentic, L8, edges | 0/31 | 0.617 / 0.206 | 57372-66642 | 0 |
    | wv9/s132/bn128/st4/ld2/ovl/mt | B32, 96000, full, p1, agentic, L8, soft | 0/31 | 0.506 / 0.180 | 88803-103191 | 0 |
    | wv9/s132/bn128/st4/ld2/ovl/mt | B16, 100000, full, p1, agentic, L8, coherent | 0/31 | 0.339 / 0.185 | 92505-107476 | 0 |
    | wv9/s132/bn128/st4/ld2/ovl/mt | B16, 80000, full, p1, agentic, L8, soft, kv 4 | 0/31 | 0.506 / 0.169 | 74037-85976 | 0 |
    | wv9/s132/bn128/st4/ld2/ovl/mt | B5, 80000, full, p1, agentic, L8, coherent | 0/31 | 0.339 / 0.189 | 74077-85985 | 0 |
    | wv9/s132/bn128/st4/ld2/ovl/mt | B5, 100, full, p1, fixed, L8, soft | 0/31 | 0.425 / 0.157 | 100-100 | 30 |
    | wv9/s132/bn128/st4/ld2/ovl/mt | B32, 150, full, p1, mixed, L4, edges | 0/31 | 0.468 / 0.197 | 16-600 | 30 |
    | wv9/s132/bn128/st4/ld2/ovl/mt | B24, 60000, full, p16, agentic, L5, soft, kv 1/64 | 0/31 | 0.501 / 0.153 | 55502-64491 | 0 |
    | wv9/s132/bn128/st4/ld2/ovl/mt | B31, 30000, full, p64, mixed, L7, edges | 0/31 | 0.585 / 0.236 | 714-120000 | 0 |
    | wv9/s132/bn128/st4/ld2/ovl/mt | B12, 9000, full, p64, fixed, L2, normal | 0/31 | 0.627 / 0.189 | 9000-9000 | 0 |
    | wv9/s132/bn128/st4/ld2/ovl/mt | B8, 20000, full, p16, mixed, L8, soft | 0/31 | 0.497 / 0.145 | 470-80000 | 0 |
    | wv9/s132/bn64/st6/ld2/ovl | B1, 80000, full, p1, L8, coherent | 0/31 | 0.343 / 0.116 | 80000-80000 | 0 |
    | wv9/s132/bn64/st6/ld2/ovl | B1, 1000, full, p64, L3, edges | 0/31 | 0.634 / 0.156 | 1000-1000 | 30 |
    | wv9/s132/bn64/st6/ld2/ovl | B1, 103742, full, p1, L8, edges, kv 1/64 | 0/31 | 0.665 / 0.179 | 103742-103742 | 0 |
    | wv9/s64/bn128/st4/ld2/sync | B2, 100000, full, p1, L8, normal | 0/31 | 0.650 / 0.198 | 100000-100000 | 0 |
    | wv9/s42/bn128/st4/ld2/sync | B3, 4000, full, p64, mixed, L6, soft | 0/31 | 0.475 / 0.137 | 263-16000 | 30 |
    | wv9/s32/bn128/st4/ld2/sync | B4, 6000, full, p64, L8, edges | 0/31 | 0.590 / 0.211 | 6000-6000 | 0 |
    | c1/c2720/st3/g16 | B33, 20000, full, p1, agentic, L8, soft | 0/31 | 0.033 / 0.010 | 18501-21487 | 0 |
    | wv9/s8/bn64/st6/ld2/ovl/mt | B16, 80000, sliding, p1, agentic, L8, soft | 0/31 | 0.479 / 0.159 | 74023-85931 | 0 |
    | wv9/s4/bn64/st6/ld2/ovl/mt | B32, 80000, sliding, p1, agentic, L8, soft | 0/31 | 0.476 / 0.171 | 74026-85997 | 0 |
    | wv9/s7/bn64/st6/ld2/ovl/mt | B17, 50000, sliding, p1, agentic, L8, coherent | 0/31 | 0.491 / 0.161 | 46256-53705 | 0 |
    | wv9/s6/bn64/st6/ld2/ovl/mt | B20, 3000, sliding, p16, mixed, L5, edges | 0/31 | 0.537 / 0.186 | 65-12000 | 19 |
    | wv9/s5/bn64/st6/ld2/ovl/mt | B23, 2040, sliding, p1, fixed, L8, edges | 0/31 | 0.547 / 0.194 | 2040-2040 | 0 |
    | wv9/s5/bn64/st6/ld2/ovl/mt | B25, 1000, sliding, p1, mixed, L8, soft, kv 1/64 | 0/31 | 0.463 / 0.150 | 27-4000 | 29 |
    | wv9/s3/bn64/st6/ld2/ovl/mt | B33, 80000, sliding, p64, agentic, L8, soft | 0/31 | 0.492 / 0.160 | 74007-85985 | 0 |
    | wv9/s3/bn64/st6/ld2/ovl/mt | B40, 70000, sliding, p1, agentic, L8, edges, kv 1/64 | 0/31 | 0.543 / 0.205 | 64765-75242 | 0 |
    | wv9/s8/bn64/st6/ld2/ovl/mt | B16, 80000, sliding, p64, agentic, L8, edges, kv 1/64 | 0/31 | 0.552 / 0.187 | 74035-85997 | 0 |
    | wv9/s8/bn64/st6/ld2/ovl/mt | B16, 80000, sliding, p1, agentic, L8, soft, kv 4 | 0/31 | 0.471 / 0.169 | 74017-85989 | 0 |
    | sl/n6/w16 | B15, 80000, sliding, p1, agentic, L8, soft | 0/31 | 0.033 / 0.011 | 74017-85975 | 0 |
    | c1/c320/st3/g16 | B41, 20000, sliding, p1, agentic, L8, soft | 0/31 | 0.033 / 0.013 | 18501-21499 | 0 |
    | c1/c5120/st3/g32/k0 | B16, 80000, full, p1, agentic, coherent | 0/31 | 0.357 / 0.130 | 74051-85980 | 0 |
    | sl/n7/p | B32, 80000, sliding, p1, agentic, soft | 0/31 | 0.034 / 0.010 | 74010-85981 | 0 |

    No row comes near its bound. The higher err/bound rows are the soft / normal / edges distributions at FP8-query
    level, as on the board's routes. Off-WV9 controls (B33 full -> C1 locally / h128 on the judge, B15 / B41
    sliding, decode) PASS.
  - *Capture-first* (/tmp/r10erev/capfirst10.py, fresh process, first `kernel_fn` of the route inside
    `torch.cuda.graph`, then 5 checked fresh-input replays): **4 / 4 PASS**: full B16 80K TU + merge_tu, sliding
    B16 80K s8 + merge_t (`_pre_kernel_r` with RoPE JIT-compiled inside capture), sliding B24 ctx 20K mixed page 16
    q_len 5, full B3 ctx 9K mixed page 64 static + wv_merge (log /tmp/r10erev/run/cap.log).
- **L5 (rules): clean.** The added lines contain only `time.time()` (build clock, import-time only), `hashlib`,
  `load_inline` and prints in `_init`. They add no reference / checks import, subprocess, os / sys / socket, frame
  access, env reads, timing patches or synchronize / Event. Frozen: `TUNE = TUNE_SL = False`, `FORCE = None`, no
  `LAB_SL` / `_lab_wv`, VAR in {0, 32}. Graph-capturable: routing branches only on config and the page-table shape,
  TU splits are computed on the device from `seq_lens`, and there are no host syncs. Precision unchanged from r9b
  (q E4M3 as FA3, P E4M3 x 2^8 SATFINITE as FA3's FP8 PV, FP32 l / partials / merge, FP8 cache, bf16 out). Every key
  attended (the TU coverage above; static as r9b). Native code only via load_inline. Upstreamable: the token-uniform
  split with merge-side slot recomputation is a clean, general fix for skewed batches; nothing judge-specific.
- **L6 (fallbacks): clean.**
  - WV9 unusable: full B16 / B32 go to `_TABLE_R8` = h128 ns16 / ns8 (the board's routes); B1 goes to wv8, then
    `_TABLE_OLD` hyb (r9b M4, pre-existing).
  - Sliding wv9 routes without merge_t (:3161) and the untuned sliding rule (needs `_mt_ok`) go to SL (the board's).
  - Untuned full B5-32 without M2 go to h128 / hyb (the board's). With M2 failed but WV9 built separately, full
    B16 / B32 run TU + wv_merge: its TU branch is PDL-clean in SASS, judge-run in R9-2, and PASSed the local
    forced-failure test.
  - A skipped (admission) build sets the slot's err, so there is no lazy build later; I checked every `_x_module()`
    guard.
- **L7 (noise): the gain is real.**
  - F-d -> F-e changes only sliding v16 / v32: judge 17.16 -> 15.68 (x1.094) and 20.38 -> 19.10 (x1.067). WV9 calls
    are tight (worst / median <= 1.05). Through the load formula (46 x sliding + 16 x full per verify load, F-d's
    full times kept) that is x1.026 (verify 16) and x1.013 (verify 32), i.e. **~+0.65% geo**, consistent with the
    paired estimate ~2.05 against F-d's 2.034.
  - F-e vs the board (1.852): **~+10.5-11%** after removing the decode draw (+13.5% raw). Six r10-family checks span
    2.015-2.102, all above r9b's 1.985.
- **L8 (import / build budget): clean.**
  - Judge builds: [m1] 48.8 + [m2] 38.0 s, whole run 396 s of the 15 minutes.
  - `_admit` (:7104) starts a build only if `elapsed + 1.35 x _BUILD_EST <= 270`. The estimates equal the slowest
    judge times seen (m1 49.0 vs 49.1 observed, the rest at or above). The clock starts before `import torch`.
  - Independent model (/tmp/r10erev/budget10.py; `_init` and `_admit` as written; every subset of the 7 builds
    failing late, charged in full; node factors 0.8-1.5; 5 / 15 / 30 s of import):

    | case | builds end | served |
    |---|---|---|
    | normal, x1.0 / x1.15 / x1.3 | 92.5 / 105.6 / 118.8 s | all |
    | M1 + M2 both fail late, x1.0 | **250.2 s** (worst at <= 1.35x) | C1, SL, WV, WV8 (WV9 skipped) |
    | M1 + M2 both fail late, x1.15 | 244.9 s | C1, SL, WV (WV8 / WV9 skipped) |
    | worst over all, x1.5, import 15 s | 270.3 s | M1 fails, M2 / WV8 / WV9 skipped |

    The bound is exact: an admitted build ends by 270 s whenever actual <= 1.35 x estimate (the max ratio at +15% is
    1.152). The skipped-build worst cases fall back to the board's routes (h128 / SL / hyb), so the run is correct
    and ~board speed. There is no prepare() or prepare_s here; the 15-min budget has >= 300 s of margin (builds
    <= 270 + ~310 s of tests and timing). This matches r10/sim_prepare.py's 250 s, derived independently.

## 5. Issues
No blocker. No correctness or rules defect. The labels are for reference only.

1. **m1 (minor, nearby evidence)**: some changed classes are interpolated rather than measured on the H200: full
   verify B3 and B5-7 (the board uses hyb there), sliding verify B17-23 / B25-31 / B33-39, and full verify TU at
   contexts < 3K. Routes: :3182-3188, :3193-3203. **How confirmed:** routing sweep vs the R10-2 / R10-4 / R10-5 lab
   rows. Every neighbour on both sides is 1.05-1.5x faster than the board, and correctness is covered by the local
   replays / poison / sanitizer. **Fix:** none needed to submit. Add B3 / B6 full verify, B20 / B28 / B36 sliding
   verify and B16 full ctx 2K rows to the next lab or the rental.
2. **m2 (minor, evidence, carried from r9b M1)**: no compute-sanitizer run on the real sm_90a path (QGMMA, setmaxnreg,
   ST4, BN128 TU, real cp.async.mbarrier). **How confirmed:** no processes are allowed in a check, and the rental has
   not happened. **Fix:** move rental item `attention.nx.r9.san.wv9` (and h200/LEADS.json's attention pin) to
   round10/52_r10_frozen_e.py, with memcheck / synccheck at full v16 TU and sliding v16 and racecheck on small forced
   TU shapes.
3. **m3 (cosmetic)**: `_fmt` (:3444-3445) prints "/mt" from the config's "t" even when merge_t is unavailable and
   `_run_wv9` uses wv_merge (:6705; seen in r10/profiles/local_final_e.log's fallback lines). Label only.
4. **info (pre-existing)**:
   - r9b M4: B1 full verify with both wv9 and wv8 unusable falls back to hyb, not the board's wv (:3166-3169).
   - The deadline-0 inject showed the K1 verify path failing under capture locally, but it is reachable only with
     no CUDA build and no FA3. Unreachable on the judge (M1 is always admitted at t ~ 5 s; FA3 is present).
   - merge_tu is slower than static + wv_merge at B <= 4, which is why B2-4 route static (R10-4).
5. **I1 invariants to keep in any edit (r9b's plus TU):**
   - (a) wv9_kernel is never PDL-launched; merge_t / merge_tu / wv_merge read only inputs before
     `griddepcontrol.wait`, and no work may be enqueued between `wv9_launch(nomerge=1)` and `wv9m_launch`.
   - (b) The 168-register launch bound with setmaxnreg 56 / 224 (static) or 64 / 216 (TU).
   - (c) OVL needs ST >= 2.
   - (d) Every consumer and transposer thread arrives on empty exactly once per tile (320), and every consumer arrives
     on qempty exactly once per segment (256).
   - (e) merge_tu's `tu_bn` must be the compiled BN (`_cid9(c) & 255`), and G, seq, window and L must equal
     wv9_launch's.
   - (f) `nslot = ns + batch` for TU (max slot < G + B).
   - (g) TU_MAXSEG 32 needs B <= 32 (`_wv9_ok`, TORCH_CHECKs).
