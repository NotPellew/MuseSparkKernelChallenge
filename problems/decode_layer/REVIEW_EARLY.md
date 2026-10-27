# decode_layer pre-submit review: cand_final.py == submission.py (sha256 69962269...c6)

Reviewers: pre-submit review agent 1 (~18:30-18:43 UTC, killed by the host OOM), then agent 2 (restart, 18:46-19:30 UTC), 2026-10-23.
Agent 2 re-verified every fact agent 1 recorded and added the sections marked (new).
No okc checks spent, nothing submitted, candidate files untouched. Scripts are in /tmp/rev_dl/ and /tmp/rev_dl_hash/; they import reference.py and are local harness code only.

## Verdict
**No blockers. The frozen file is the checked file.** One major robustness finding (nearby-shape performance, F1) and three minor ones.
None of them touches the scored shapes, and the file can be submitted as is. F1 is worth fixing only in a future freeze, which would need its own check.

## Findings (most severe first)
| # | sev | verified | where | finding | fix |
|---|-----|----------|-------|---------|-----|
| F1 | major | yes: mechanism by code and local sanity timing; H200 size estimated from check-3 profile | cand_final.py:1051-1058 (AD_TABLE), :1067 (`_attn_choice` lookup) | The K1 table is keyed by (sliding, batch, q_len, page) and ignores the context. Full-decode entries fix the chunk (B16: 5120 tokens, B32: 10240), so at shorter contexts with the same batch the grid collapses (see below). | Gate table entries on the span, as the attention track did in cand_c1_frozen.py:1542-1554: use them only when 0.8 <= span / tuned span <= 1.25 (sliding 2048, full 83000), otherwise `_ad_heuristic`. Scored shapes keep their configs; the new file needs its own check. |
| F2 | minor | no (code reading) | cand_final.py:2506-2515 (`_snapshot`) | `state["dbg"] = {}` is popped only on success. If the last prepare-time snapshot raised, kernel_fn would keep filling `dbg` (holding tensors). With fuse_boundary it would also take `torch.cuda.current_stream().synchronize()` (:2346), which breaks graph capture. Not reachable with the frozen plans: fb=0 in every bucket, and the judge log shows every warm check ok. | Wrap `_layer` in `try/finally: state.pop("dbg", None)`. |
| F3 | minor | yes | cand_final.py:2421-2683, :1753-1754 | Dead tuning code ships in the frozen file: `_tune`, `_graph_time`, `_alternatives`, `SWEEP_SHAPES`, `TUNE_BUDGET_S`, `_ms_TUNE*`. It is gated off (TUNE=False; local prepare takes 1.5 s; the judge log has no [cal]/[tune] lines), but a human reviewer sees timing code. | Strip it in the next freeze (the attention track's frozen file removed its sweep). |
| F4 | minor | yes (code) | cand_final.py:2373, :2614 | Bucket 64 (T=33-64: decode batch 33-64, verify batch 5-8) was never timed on the H200: `SWEEP_SHAPES` has no 64. Its plan is the untuned default; correctness is covered (test batch 33 passes). | Add a T=64 shape to the next in-prepare sweep. |

### F1 detail
- Grid collapse, by context (B32 is the 10240-token chunk, B16 the 5120-token chunk):

  | batch, ctx | table CTAs | heuristic CTAs |
  |---|---|---|
  | B32, ctx 20K | 96 | 256 (chunk 2688) |
  | B32, ctx 10K | 64 | 256 |
  | B16, ctx 15K | 64 | 256 |
  | B16, ctx 30K | 112 | — |

  The B16 ctx-30K count is the case the attention track noted.
- Per-CTA time is set by the chunk, not by the total work: check 3's profile has K1 at 150 us (B16) and 300.6 us (B32), both about 34 keys/us per CTA. The attention NOTES say the K1 loop is issue-bound at about 62 instructions per token.
- Estimated on the H200 at B32 full, ctx 20K: K1 about 140-300 us versus about 80 us with the heuristic. That puts the layer near 340-500 us against SGLang's ~320 us, so roughly 0.65-0.95x: slower than SGLang on a nearby shape.
- Local sanity timing (5070 Ti, whole layer, graph replay, never used for tuning; table vs heuristic):

  | shape | table - heuristic |
  |---|---|
  | B32 ctx 80K | tie (-6 us) |
  | B32 ctx 20K | +58 us |
  | B32 ctx 10K | +87 us |
  | B16 ctx 80K | tie |
  | B16 ctx 15K | +32 us |

  Script: /tmp/rev_dl/nearby_time.py.
- Not affected:
  - Sliding entries: the span is capped at 2048.
  - The B1 full entry: its 320-token chunk keeps per-CTA work small.
  - Verify shapes: they use FA3, exactly as SGLang calls it.

## Hash check (new): MATCH
- The content_hash scheme is **sha256(problem + "\0" + team + "\0" + file bytes)**. It reproduces two independent known pairs:
  - muse_bf16_proj: dev/cand_v2_fixed.py and root submission.py -> e824ef10...818c;
  - muse_decode_layer: cand_final.py -> 54a2849f...a233.
- `cand_final.py` and `submission.py` (byte-identical, raw sha256 699622693cb0fa13046197dde2f7df8e6fa73438f0af8ef79a88a0af02aac1c6) both give 54a2849f9148dc9914bc8fa824d50308636f92e0a4445fe71059e3fd5208a233.
  That is the content_hash of check 5f0b29f4c3214ebc, which ran done/ok on an H200: 13/13, 1.4207x [1.399, 1.442], score 15921 us.
- Script: /tmp/rev_dl_hash/h2.py.
- Other tracks can use the same check: `python3 -c "import hashlib;print(hashlib.sha256(b'<problem>\0NotPellew\0'+open(f,'rb').read()).hexdigest())"`.

## Integrity / rules lens: clean (whole file read line by line)
- **TUNE=False is honoured.** Nothing is timed at import or in prepare.
  - `_tune` and `_graph_time` are unreachable. `_ms_TUNE` is never read.
  - prepare does only these things: repacking, the Marlin bank, the MS build, and `_warm_plans`. `_warm_plans` compiles and self-checks against SAFE_PLAN on synthetic ctx-600 inputs; it does no timing and keeps no data.
- **kernel_fn has no host syncs.**
  - No .item(), .cpu() or .tolist() on inputs.
  - The only `synchronize()` calls are in prepare-time helpers, plus the `dbg` branch (F2), which is unreachable.
- **Nothing branches or allocates on input values.**
  - Branches depend on T, batch, q_len, page, window, `config["kv_scale"]` (baseline.py does the same) and `scheduler_metadata is None` (structural).
  - Every `torch.empty` is sized by shape.
  - Value-dependent work stays on the device: K1 split count and early exit, MS routing.
- **No caching across calls.**
  - The counters (`cnt`, `ad_cnt`) reset themselves.
  - `mom` is unused (fb=0).
  - The workspaces are scratch, written before they are read.
- **No forbidden imports or harness access.** No reference import, no subprocess or network (load_inline is explicitly allowed), no frame or harness access.
  - TORCH_CUDA_ARCH_LIST is set and then restored around load_inline.
  - The judge's static checks flagged and rejected nothing.
- **Precision is at or above SGLang everywhere.**
  - KV stays FP8. The new k/v rows are clamped to ±448: saturating, safer than torch's NaN on overflow.
  - q is E4M3 of the normed (and RoPE'd) query, with the 5.473 factor folded into the softmax scale, exactly as the rules allow.
  - K1's PV uses fp16 P and fp16 V (exact from fp8). FA3's FP8 path uses fp8 P, so ours is finer.
  - NVFP4 stays NVFP4. The MS repack is a bit permutation; codes in zero-scale groups are zeroed, which is value-preserving.
  - The fast scale path (byte_perm*16 + 0x7700 = e4m3*2^118 in bf16) is exact for normal scales. It is enabled only when every scale byte is 0 or a positive normal (checked on the weights in prepare); otherwise the LUT variants run.
  - e2m1 x e4m3 products are exact in bf16. Activations are bf16 or finer at every point where SGLang keeps bf16.
- **The router is allowed as written.** bf16 h x (bf16 hi + lo) with fp32 accumulation at every T.
  - Checked against SGLang a55ab7d5 (/tmp/pf_sglang_a55ab7d5, fused_norm_residual.py:147-153, read only): its "FP32" router input at T<=8 is the bf16-rounded h upcast.
  - So the only difference from SGLang at T<=8 is the hi+lo weight split, which the rules explicitly allow.
- **Every key is attended.**
  - K1 covers [max(seq-2047, 0), seq) plus the new rows (full layers: [0, seq)). The splits tile it completely: nsp*chunk >= n, and nsp <= grid0 because n <= page-table capacity.
  - FA3 is called exactly as baseline.py calls it: window (W-1, 0), causal, same descale.
  - No values are skipped by weight.
- **Shape overfitting:** only F1 and F4. Plans are per T bucket, and the MS table uses the nearest log bucket.

## Correctness / robustness lens: all PASS
Local runs: RTX 5070 Ti, dev/gpurun (8 GB cap), graph capture plus a refill-and-replay check with fresh inputs, unless noted.

Agent 2 runs (new):
- **Test suites.** local_check: the 13 tests (seed 777), the 12 scored shapes and the 7 nearby shapes (seed 31337). ALL OK. Errors are 0.38-0.58x of each bound; every worst row is far below 5x its bound.
- **Generic-scale MS kernels** (sf_fast forced False, the held-out-weights fallback): 6 shapes at T = 1, 8, 16, 32, 128, 256 (kv 0.5, outliers, verify). PASS.
- **Large T:**
  - batch 64 q_len 8 (T=512) and batch 128 q_len 8 (T=1024, the MS bs limit): PASS.
  - batch 129 q_len 8 page 64 (T=1032): PASS. On the H200 this shape goes to Marlin; locally it ran the dequant fallback.
- **Large-batch decode on the K1 heuristic:** B = 65, 100, 128 (page 16, kv 0.25), 129, 200 (page 64), 256. PASS.
- **Odd nearby shapes:**
  - B15 / B17 / B31 at ctx 80-100K;
  - B33 sliding at ctx 60K;
  - B3 full at ctx 200K;
  - ctx 2048 sliding and ctx 2049 verify;
  - ctx 1;
  - q_len 4 at B8 ctx 80K, and q_len 2.

  PASS.
- **Race stress** (/tmp/rev_dl/stress.py): 5 graphs (decode, verify, B16 and B32 full, B32 verify) replayed 40 rounds interleaved with no host syncs, output cloned after every replay.
  - Max deviation from replay 0: 0 at T=1/8, and at most 9.6e-5 (hidden) / 6.4e-5 (stream) at T=16-256. That is the known FP32-atomic router nondeterminism; no route flips.
  - 30 interleaved eager calls without syncs: every output passes reference.check_implementation.
- **FA3 PDL (new, read only):** the combine kernel's semaphore-reset CTA calls wait_on_dependent_grids, so combine finishing implies fwd finished before our PDL o kernel's gdc_wait returns. In any case this is FA3-internal and shared with SGLang's baseline.

Agent 1 runs, re-verified by agent 2:
- **Byte identity and check status:** both confirmed again (cmp, sha256, okc status).
- **Local runs** (13 tests, 12 scored, 7 nearby at seed 4242; 19-shape decode grid; 9 verify shapes; 4-graph stress with router seed 987654321; back-to-back eager calls): superseded by agent 2's wider runs above, which pass.
- **FA3 + PDL** (sgl-flash-attn f89bc23 hopper source, untrusted, read only). Confirmed:
  - `prepare_varlen_num_blocks_kernel` is launched with plain <<<>>> (flash_prepare_scheduler.cu:232);
  - the fwd producer calls `wait_on_dependent_grids` before loading Q/K/V (flash_fwd_kernel_sm90.h:367).
- **MS chain is PDL-safe.** Confirmed by reading:
  - K1 is launched with pdl=False after main has joined the side stream;
  - K2 and combine read only routing outputs and weights before griddep_wait;
  - CTAs with no work exit early, but at least one CTA waits whenever there is work.
- **Side stream:**
  - the router runs ATOMIC with no ws/cnt;
  - the gate-rows qkv uses distinct tiles (head >= 20) and is joined before o;
  - the routing join comes before the experts.

  Confirmed.

H200-only items that were not forced locally, and why they are covered:
- FA3 itself (sgl_kernel is absent locally): check 3 ran the verify shapes, kv_scale 0.015625 (descale) and page-64 verify on the H200.
- Marlin and SGLang align (absent locally): run on the judge as the SAFE_PLAN warm reference, which every bucket agreed with.
- The num_stages 3/4 configs: shrunk to 2 locally (101 KB smem), but they ran on the judge.
