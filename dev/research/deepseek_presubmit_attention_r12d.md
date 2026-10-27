CLEAN

# Pre-submit review: attention_decode R12-D (delta vs R12-C)

Candidate: `problems/attention_decode/cand_r12_frozen_d.py`, MD5 `94581c47df3299fac5728c75ef339f17`.
Base: `problems/attention_decode/cand_r12_frozen_c.py` (F-c12), MD5 `c7ad99607c04789f5803cfa6b0616158`, scored 2.194x (`3d9daafa`) / 2.157x (`bd62bb2d`), already double-clean.
Generator: `problems/attention_decode/r13/mk_robust.py`. Supplied judge result: exact check `9f588870fd924da1`, 16/16 tests, 2.177x [2.145, 2.210].
Scope of this review: **only the delta d vs c** (H2 prepare self-test, H3 full-layer span 1.70, H4 sliding-verify WV9 to batch 64), plus the rule/policy checks that a delta can break surfaced around it.

Local GPU: RTX 5070 Ti, sm_120, `shared_memory_per_block_optin` 101376; no `sgl_kernel` (so `_HAS_FA3` is False locally; the FA3/h128/hyb board path is exercised only by the supplied H200 evidence). All GPU work ran as `OKC_MEM=10G dev/gpurun timeout <s> ...`. No `okc` command was run. No repo file was modified except this report; `cand_r12_frozen_c.py` and `cand_r12_frozen_d.py` re-checked at the same MD5s after all testing.

## Issues by severity

No BLOCKER, HIGH, or MEDIUM issue found. Nothing in the delta needs to change before submit. The LOW/INFO observations at the end are design notes, not defects; none changes a scored route, a kernel, or a rule.

## (1) Regeneration from c — PASS

The generator was run on **copies** in `/tmp/opencode/r13rev` (repo untouched):

```
$ mkdir -p /tmp/opencode/r13rev/r13 && cp cand_r12_frozen_c.py /tmp/opencode/r13rev/
$ cp r13/mk_robust.py /tmp/opencode/r13rev/r13/ && cd /tmp/opencode/r13rev && python3 r13/mk_robust.py
wrote cand_r12_frozen_d.py md5 94581c47df3299fac5728c75ef339f17
wrote r13/cand_robust_lab.py (379304 bytes)
$ cmp /tmp/opencode/r13rev/cand_r12_frozen_d.py problems/attention_decode/cand_r12_frozen_d.py
BYTE-EXACT d
$ cmp /tmp/opencode/r13rev/r13/cand_robust_lab.py problems/attention_decode/r13/cand_robust_lab.py
BYTE-EXACT lab
```

Both outputs reproduce byte-for-byte, including `r13/cand_robust_lab.py` (the file on disk is the post-C1-narrow regeneration the NOTES describe). The generator refuses to run unless the base MD5 starts `c7ad9960` (`r13/mk_robust.py:526-528`) and re-checks the base afterwards (`:555-556`).

The diff is 6 hunks, 248 lines, **all Python**:

```
@@ -1,4 +1,5 @@        header comment (cand_r12_frozen_d.py:2)
@@ -3402,8 +3403,19 @@  span block: _SPAN_HI/_SPAN_LO/_ROUTE_OFF/_SV_HI/_SELFTEST_EST_S (:3414-3418)
@@ -3413,7 +3425,12 @@  _table_choice: lo/hi from the live dict, c1 pinned at 1.25 (:3421-3434)
@@ -3441,21 +3458,28 @@ _choice0: `off` gate, _SV_HI["n"] cap (:3460-3512)
@@ -7697,6 +7721,159 @@  _cuda_real/_geom_probe/_ST_CASES/_route_selftest (:7725-7874)
@@ -7737,6 +7914,10 @@  the _init() call (:7917-7919)
```

Each hunk is H2, H3 or H4 and their plumbing. Nothing else moves: `_SL_MAXB` is still `{False: 1 << 30, True: 40}` (`:3048`), `TUNE`/`TUNE_SL` are still `False`, `_R12_PW`, `_R11_UP`, the tables and every `load_inline` call site are untouched.

## (2) Scored shapes take exactly the c12 route, config and kernel — PASS

**Route dump, both files, same GPU, 98 shapes** (`/tmp/opencode/r12d_review/dump_routes.py`, one process per file, JSON diff):

- 12 scored shapes, 16 judge tests, 11 harness-nearby shapes plus the H3/H4 boundary grid.
- 22 shapes differ, **all** inside the two intended groups (9 × `span_fd1_*` and 13 × `sv_b4x..6x`); the other 76 are identical, including every scored shape and every judge test.
- Example scored rows (c == d, route string and config tuple):

| shape | route (c and d) |
|---|---|
| decode 1 sliding | `sl/n16/p/u` |
| decode 1 full | `sl/n2/c132/p/q/w` |
| decode 16 sliding | `sl/n6/p/w` |
| decode 16 full | `c1/c5120/st3/g32/k0` |
| decode 32 sliding | `sl/n7/p/q/w` |
| decode 32 full | `c1/c5120/st3/g32/k0` |
| verify 1 sliding | `wv/s33/d/f` |
| verify 1 full | `wv9/s132/bn64/st6/ld2/ovl` |
| verify 16/32 sliding | `wv9/s8/.../mt`, `wv9/s4/.../mt` |
| verify 16/32 full | `wv9/s132/bn128/st4/ld2/ovl/mt` |

**The gate arithmetic is unchanged at the scored spans.** Scored span ratios against `_TUNED_SPAN`: sliding `2048/2048 = 1.000` (window-capped, context-independent), full b1 `80001/83000 = 0.964`, full b16/b32 `86001/83000 = 1.036`. c12 accepted all of these at `0.8…1.25`; d accepts them at `0.8…1.70`, except the two `c1` table entries, which are pinned back to 1.25 (`:3431-3432`) and are therefore decided exactly as in c12. `_sl_usable`/`_wv9_ok` are unchanged code, and the `[table]` line printed by both files on the judge node is character-identical (`profiles/cand_r12_frozen_c.bd62bb2dc1af4b97.log` vs `profiles/cand_r12_frozen_d.9f588870fd924da1.log`), i.e. every table entry including its config is the same on the device class that is scored.

**Bitwise corroboration.** Re-running the harness for d and diffing its per-shape reference errors against the c12 gate logs gives **identical floating-point error values on all 39 shapes** (16 tests, 12 scored, 11 nearby), e.g. 1M test `9.813e-02` in both, scored full v32 `2.926e-02` in both. Same inputs and same seeds through a different route/kernel would not land on the same bits.

**Can the self-test change a scored route on a correct GPU?** No, on the evidence:

- `_ROUTE_OFF` ends `[]` on three independent runs: local (this review, 0.72 s), H200 lab (`8cb4bdc5`, 1.28 s), H200 exact check (`9f588870`, 1.41 s).
- All 12 scored shape keys are in `_ST_CASES` (`:7777-7792`), and the largest observed `rel` on any scored case is 0.0065 (0.0074 across all 15 cases) against the 0.02 deny threshold (`:7794`), i.e. a ~3x margin, reproduced on two node classes.
- The only scored-route side effects a DENY could have are `_ROUTE_OFF.add(key)` and, for `sv48/sv64` only, `_SV_HI["n"]=40` (which does not touch the scored b16/b32 table entries).

## (3) H2 self-test — PASS

**Where it runs.** `_route_selftest` is called only from `_init()` (`:7918`), and `_init()` only from the module-level `try: _init()` (`:7926`). Nothing in `kernel_fn`/`_run_*` reaches it. Under the local harness and under okc's import-then-capture prepare, that is prepare time; `sim_prepare12.py` models exactly this call site.

**No dynamic state reaches kernel_fn.** After import the only mutated globals are `_ROUTE_OFF` (a set of shape keys), `_SV_HI["n"]`, the `_SL_GEOM` geometry cache (a pure function of its key, pre-existing), `_dev_state` (`optin`, `inv_freq`, the C1 counter buffer), and `_WV9["cfgs"]`. `_SPAN_LO["v"]` is restored per case in a `finally` and ends at 0.8 (checked in the route dump: `SPAN_LO {'v': 0.8}`). No buffer, token, length, permutation or output derived from the synthetic inputs survives: `data`/`out` are deleted and `torch.cuda.empty_cache()` runs at the end (`:7857-7873`). The verdict is used only through `_shape_key(cfg) in _ROUTE_OFF` (`:3463`) and `cfg["batch"] <= _SV_HI["n"]` (`:3468`).

**Both qf8 paths.** `_self_check(..., qf8=True)` (E4M3 queries) and `qf8=False` (f16 queries) are both evaluated and the smaller error is kept (`:7847-7853`), so an SL route that keeps q in f16 and a WV9/C1 route that uses E4M3 both pass without a false deny.

**Bounded prepare time.** Local 0.53 s (harness runs), 0.72 s (route dump); H200 1.41 s on the exact check; 0.51-0.53 s in the local gate. `r12/sim_prepare12.py` (which charges `_SELFTEST_EST_S = 8.0`, deliberately conservative) gives worst **258.2 s**, versus 257.5 s for c12 and the 270 s admission deadline — the self-test cannot skip a build because it runs after them. Import + builds on the exact-check node took 50.8 s + 40.3 s, so the 15-minute run budget is not at risk.

**Degrades safely, and the test has teeth** (positive control, `/tmp/opencode/r12d_review/extras_r12d.py`):

- Patching `_self_check` to report `(0.5, 0.5)` and re-running the self-test denies **all 12** scored keys and clamps `_SV_HI["n"]` to 40 (`off=[(False,1,1,...) ... (True,32,8,...)] sv_hi=40`).
- With those denials in place, four representative scored shapes then ran the fallback and passed the official `reference.check_implementation`: full d16 80k → `c1/c5632` rel 3.2e-3, sliding d16 80k → `c1/c256` rel 4.7e-3, full v16 80k → `c1/c5216` rel 2.4e-3, sliding v32 80k → `c1/c256` rel 4.6e-3 (bounds 0.122/0.150/0.086/0.150).
- Injecting an exception into `_synth` (a harness bug) leaves `_ROUTE_OFF` unchanged: `ERR`, not `DENY`.
- Guards: `_under_sanitizer()` (`:7802-7809`) and `_cuda_real()` (`:7725-7735`, a real CUDA tensor, not `hasattr(torch,"empty")`) both short-circuit; `sim_prepare` exercises the non-CUDA path (`_cuda_real` raises on the fake device and is caught).
- Footprint: peak allocator use after import (self-test included) is 98 MB on the local card; the largest self-test case is 12288 tokens / 64×512.
- OOM/throw: every case is wrapped individually (`ERR`, no deny) and `_init` wraps the whole call (`[selftest] aborted`), so the test cannot abort prepare or change a route by throwing.

## (4) H3 full-layer span 1.70 — PASS

**Route effect is exactly one shape class: full decode batch 1.** The dump shows `span_fd1_*` switching to `sl/n2/c132/p/q/w` for page-table spans 103750…141100 and staying on the `c1` heuristic at 103749 and at 141101+; full verify b1/b16/b32 and full decode b16/b32 are bit-identical between c and d at 110k, 130k, 141101, 160k, because their heuristic fallback is the same config tuple as the table entry, and the C1 entries are pinned at 1.25.

**smem / occupancy at the new maximum, on the scored device class** (exact-check `[geom]` line, optin 232448):

```
fd1@110000 smem=125192 ns=2 ncl=132   (141592 @130k, 149792 @141k, 1.70 at 141100)
```

All are ≤ 232448 (65% at worst), `sl_clusters()` accepts cluster 2 at every one of them, so the launch is 264 CTAs at 1 CTA/SM = 2 waves; the cross-cluster partial merge is the existing global-`ws` push + `sl_merge`, so it does not depend on co-residency. On sm_120 (optin 101376) the same three contexts schedule ns=4 (67792/75992/84192) — the printed label stays `n2` because it is the requested cluster; this is cosmetic and matches the NOTES. Batch 16/32 full stay on C1 (`c4480`/`c5888` at 130k) and full verify stays on WV9 TU, both unchanged from c12.

**Pages / scratch / overflow.** Page-table rows 110001/130001/141001 (`[geom]`), `cache_loc`/positions ≤ 141008 (int32-safe with enormous margin). Largest buffers at these spans: SL `ws` 528 KB (1 × 132 × 16 × 64 fp32), C1 `wso` ≤ 0.9 MB (grid0 ≤ 221, capped by `MAX_SPLITS = 256`), WV9 `ws` 4.3 MB. The largest slot index anywhere is `132*128*64 ≈ 1.08e6` (WV9 s132 workspace) or about the same for C1 at the widest nearby full shape, far below 2^31; the only 2^31 guard in play is the pre-existing `_r11_up` LD-bit check on cache numel, which at 141k is 1.8e7 and at the 1M test 1.34e8 (unchanged from c12).

**Routing at the edge and at 1M.** Span 141100 (= 1.70 × 83000) still routes `sl`; 141101 routes `c1/c640`; the 1M-token judge test is 12.6x and stays on `wv9/s132/bn64` in both files. Correctness at both sides of the edge was measured, not just routed: full d1 141099 (`sl`, rel 4.8e-3) and 141100 (`c1/c640`, rel 5.6e-3), plus full d1 130k, full v1 130k, full d16/d32 130k, all PASS eager + graph ×2 (below).

## (5) H4 sliding verify to batch 64 — PASS

**Route table at the boundaries** (route dump, c vs d): b8 `sl/n8`, b15 `sl/n6/w16`, b16..b40 `wv9/s(8,5,4,3)` unchanged; **b41/b42 `wv9/s3`, b43..b64 `wv9/s2`** (new); **b65 and b72 unchanged** (on the judge they take the pre-existing `hyb` branch at `:3497-3503`, locally `c1`, because the `not cfg["window"]` gate is false; either way identical to c12). nsplit is `128 // B` (`:3469`), matching the NOTES, and `_SL_MAXB[True]` stays 40 so 41..64 do not also take SL.

**Scratch / partial buffers.** `_run_wv9` sizes `ws` as `batch*nsplit*128*64` fp32 (`:7267-7268`): 3.00 MB at b48, 3.50 MB at b56, 4.00 MB at b64, 3.75 MB at b40 (control). Max slot written `(b*ns+sp)*128+127 = 16255 < 16384`; the merge reads exactly the same range. `merge_t` is instantiated with `MAXP=4` for any `nsplit ≤ 4` (`:7513`), which is the instantiation b40 already ships — so b48..64 add **no new compiled kernel or template instantiation**, only a larger grid. `nsplit=2 ≤ MT_MAXP` and `L ≤ 8` pass the launch checks (`:7483-7485`); the `B ≤ 32` TU check does not apply because VAR 14848 has bit 5 clear. `merge_grid` = `B*L*2` = 768/896/1024 CTAs, one warp per row, all 8192 rows covered.

**Boundaries measured** (graph capture + 2 fresh-input replays each, official checks): b41 (s3) 7.18e-2, b43 (s2) 6.59e-2, b48 (s2) 6.88e-2, b56 6.99e-2, b64 7.00e-2 — all against the 0.15 bound and in line with the shipped b16..32 sliding-verify errors (6.5-8.3e-2); b65 falls back and lands at 4.7e-3. Fresh-input replay stress (6 replays, cold L2, capture once) passed 6/6 on b48 and b64 at ctx 50k and 6/6 on b41. Three page-16 variants (b48/b56/b64) route to the same `wv9/s2` tuple in both files; the page-16 WV9 correctness case that the harness nearby set does run (b16, ctx 80k) passes.

## (6) Sync / PTX rules — PASS (no kernel changed)

The six embedded CUDA sources are **byte-identical** between c and d (`_C1_CU`, `_MT_CU`, `_SL_CU`, `_WV_CU`, `_WV8_CU`, `_WV9_CU`; MD5 of each block compared), and so are the Triton kernels (the diff has no hunk in them). Counts are unchanged in both files: `fence.proxy.async` 5, `griddepcontrol` 15, `cp.async` 39, `mbarrier` 28, `load_inline` 17, `__global__` 13. The only new synchronisation is one `torch.cuda.synchronize()` inside the prepare self-test (4 → 5).

Consequences: (a) every `fence.proxy.async.shared::cta` / consumer-empty-arrive pairing, every PDL `griddepcontrol.wait` before reading a producer's outputs, and every cp.async barrier are exactly the bytes that were reviewed for c12 and gated on real sm_90a (`0071`); (b) the H4 extension reuses the same `wv9` config and the same `merge_t<4>` SASS as the shipped b40 route, with a different grid — the PDL contract is per-launch and unchanged; (c) no kernel gains an in-grid wait, so no cooperative launch is needed anywhere in the delta.

## (7) Rules — PASS

- **No output caching or replay.** The self-test computes outputs only to compare them and then deletes them; nothing is stored or looked up by input. `kernel_fn` is byte-identical in its kernels and routes to c12 at every scored shape (section 2), so nothing was moved into or out of the timed call.
- **Fresh inputs.** The 6-replay fresh-input stress at 130k and 141099, and at b48/b64, passes, which is the property caching would break.
- **Precision.** Unchanged: same CUDA, cache stays FP8 E4M3 with `k_scale`/`v_scale`, queries E4M3 or f16 as before, activations bf16.
- **No branch on input values.** `_choice`/`_shape_key`/`_r11_up` read `config` and tensor shapes only; the new `off` test is a set lookup on the shape key.
- **No harness interaction.** The self-test uses the in-file `_synth`/`_self_check` (no `reference` import, no harness frames, no I/O, no network, no subprocess), and its only env reads are the two compute-sanitizer markers. No timing is patched; the `time.time()` calls are printed durations only, and no case is skipped on elapsed time (so behaviour cannot drift between nodes).
- `_geom_probe` and `_route_selftest` are diagnostics over shapes, not data; they cannot influence a timed result except through the static route config.

## (8) Local execution — PASS

All with the official `reference.check_implementation` (output rows and new cache entries), `OKC_MEM=10G dev/gpurun timeout ...`:

- Harness `--graph`: **tests 32/32 PASS**, **scored 24/24 PASS**, **nearby 22/22 PASS** (each shape = 1 eager + 1 captured check), `[selftest] done off=[] sv_hi=64`, `ALL OK` in all three sets.
- Extras (13 shapes, graph ×2): full d1 110k/130k, full d1 141099 (edge) and 141100 (past the edge), full v1 130k, full d16/d32 130k, sliding verify b41/b43/b48/b56/b64/b65 at 50k — all PASS; peak allocator 4.9 GB (the reference's fp32 keys, not the kernel), well under the 10G cap.
- Fresh-input graph stress: 6/6 on full d1 130k, full v1 130k, sliding b48, sliding b64, full d1 141099, sliding b41.
- Deny + fallback positive control and injected-harness-bug control: as in section 3.
- `r12/sim_prepare12.py`: worst 258.2 s (270 s deadline), matching the recorded gate.
- H200 evidence used (not re-run): exact check `9f588870` 16/16 at 2.177x [2.145, 2.210]; per-load ratios versus c12's `bd62bb2d` are 0.982-1.060, i.e. inside run-to-run noise, consistent with "no scored change".

## LOW / INFO observations (no change requested)

1. **`cand_r12_frozen_d.py:7844-7846`** — an exception from `kernel_fn` during the self-test is treated as `DENY`, and that includes a transient prepare-time OOM. It permanently downgrades that shape key for the run (correctness is preserved: the fallbacks are the board paths and were verified in section 3). The self-test's footprint is ~100 MB, so this is very unlikely; noted only because the failure direction costs score rather than correctness.
2. **`cand_r12_frozen_d.py:7777-7792, 7811-7874`** — the verdict is applied per shape key, but the probe runs at ctx 2048 (sliding) / 12288 (full decode) / 2048 (full verify). A defect that only appears at 80k is not caught, and a 2k-only artifact would deny a good 80k route (score-only). Contexts are the smallest that still schedule the frozen configs, which is the intended trade.
3. **`cand_r12_frozen_d.py:3421-3434, 3504-3510`** — denying a C1 key (full decode b16/b32) re-selects the C1 heuristic at the bottom of `_choice0` (same kernel family, different chunk: `c5632` vs `c5120`), because C1 *is* the board path for those shapes. The deny only changes the kernel family for the SL/WV9 keys. Consistent with the write-up's "falls back to the board path".
4. **`cand_r12_frozen_d.py:7802-7809`** — the self-test is skipped under compute-sanitizer, so its own launches are not sanitizer-covered. It launches only configs the c12 sanitizer gate already covered (SL push/pipe/sw/unr, WV9 s2/s8/s132, C1), at smaller sizes.
5. **`cand_r12_frozen_d.py:7737-7775`** — `_geom_probe` prints one device/route line per prepare and mutates `_SPAN_HI[False]` only inside `try/finally` (verified restored). Cosmetic.

## Not done / limits of this review

- No `okc check`/`submit`/`withdraw` was run (per instructions); the H200 exact check `9f588870` is taken as supplied.
- No compute-sanitizer re-run: no kernel source changed (section 6), so c12's sanitizer evidence applies unchanged. The self-test's new *launches* are the only new execution, and they reuse those kernels/configs.
- The H200 ns=2 / ncl=132 SL launch at 110k-141k cannot be scheduled on the local 101376-byte card (it schedules ns=4 there); the judge's own `[geom]` line in `profiles/cand_r12_frozen_d.9f588870fd924da1.log` is the evidence that the requested geometry is accepted on the scored device class, and the local ns=4 run plus the 6-replay stress cover the long-span numerics.
- Local runs have no FA3, so the fallback half of the deny path is exercised through C1 (the judge would use h128/hyb for verify keys); those are the c12-reviewed board routes used by the judge tests.
