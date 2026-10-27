## Robustness round (Grok) — F-d, 2026-10-27

`cand_r12_frozen_d.py` (md5 `94581c47df3299fac5728c75ef339f17`) is F-c12 (`c7ad9960`) plus a prepare-time self-test, a wider full-layer span for SL and WV9, and sliding-verify WV9 through batch 64. Generator: `python3 r13/mk_robust.py` from `problems/attention_decode`. `cand_r12_frozen_c.py` was left as it is. Not submitted.

**H2, self-test.** `_route_selftest` runs once per adopted route at the end of `_init`, on a small synthetic input, against the in-file reference, both qf8 paths. A scored-route mismatch adds that shape key to `_ROUTE_OFF`, which skips the table and the fast heuristics. A mismatch on sv48 or sv64 clamps `_SV_HI["n"]` to 40. No new `load_inline`. `_SELFTEST_EST_S = 8.0` is charged by `r12/sim_prepare12.py` after `_init` (the fake clock does not move). The test no-ops unless the allocated tensor is CUDA, and it no-ops under compute-sanitizer (`NV_SANITIZER_INJECTION_PORT_BASE`, or `sanitizer` in `NVTX_INJECTION64_PATH`). Results, all `off=[]`, `sv_hi=64`: local 0.88 s (worst rel 0.0068), lab 1.28 s (worst rel 0.0074 on sv48), exact check 1.41 s (same rels). `sim_prepare` worst 258.2 s, under the 270 s deadline.

**H3, full-layer span.** The live table keeps an SL or WV9 full layer out to 1.70 × 83000 (~141100 tokens: ctx 110k, 130k, and the agentic +7.5% at 130k). A frozen C1 chunk stays at hi 1.25. Snapshot tables stay at 0.8/1.25. The 1M-token judge test stays outside 1.70.

Lab `8cb4bdc5e2114e4d` timed the pre-narrow file and the frozen C1 chunk lost at long context: fd16_130 ratio 0.914 (166.59/152.29 µs, `c5120` vs `c4480`), fd32_130 ratio 0.908 (317.63/287.01 µs, `c5120` vs `c5888`), CIs entirely below 1, bad 0. The generator now forces hi=1.25 when the live entry is `c1`. The exact-check geom on H200 prints `fd16@130000 c1/c4480/st3/g16` and `fd32@130000 c1/c5888/st3/g16`. Scored fd16/fd32 at 80k stay `c1/c5120`.

Full d1 past the old 1.25 window stays on SL. H200 opt-in 232448, and the requested ns=2 fits: smem 125192 / 141592 / 149792 at ctx 110k / 130k / 141k, ncl=132, pages 110001 / 130001 / 141001. The local RTX 5070 Ti opt-in is 101376, so those same contexts schedule ns=4 (the label stays `n2`).

**H4, sliding verify past 40.** Same BN64 OVL WV9 config for `16 <= batch <= _SV_HI["n"]`, `_SV_HI["n"]=64`. nsplit is `128 // B`, so b40 stays s3 and b48/b56/b64 are s2. `_SL_MAXB[True]` stays 40. The lab kept the wide routes (below). The self-test did not clamp.

**Lab** `8cb4bdc5e2114e4d` (check, H200, call `sfo3b:kc-8cb4bdc5e2114e4d`). File `r13/cand_robust_lab.py`. That job's payload is the pre-C1-narrow body, content hash `7f70d7d14bc96a2bc8aa5e67119f4404a6f7b4cc4037a0549866ab29ad7c1219`. The on-disk lab was regenerated with the C1 narrow afterwards and was not checked again. Its own geomean was 2.243× (CI 2.209–2.276); the useful output is the paired log. Ratio = old fallback / new. Scored routes matched the table string of F-c12. sd1 printed FLAG at 1.042 (same `sl/n16`, n=6, CI 0.926–1.172). The other scored medians sat in [0.979, 1.014].

**Exact check** `9f588870fd924da1` (call `sfo3b:kc-9f588870fd924da1`), the narrowed file, md5 `94581c47`. Passed 16/16. Speedup 2.177×, CI [2.145, 2.210], score 1729.9 µs vs baseline 3766.3 µs. Flagged empty, rejected empty. H200 self-test passed and the scored table string matches F-c12. F-c12's exact check `bd62bb2d` was 2.157× on another node. Quota after this check: 14/20 checks, 3/10 scored. Not submitted.

**Local gate** (sm_120, post-narrow file, `OKC_MEM=10G dev/gpurun`): harness tests 32 pass / 0 fail, scored 24/0, nearby 22/0, stress 18/0, sanitizer memcheck and synccheck 0 errors, racecheck 0 hazards with a positive control of 1 hazard, PIPE and WV9 sanitizers clean (including the syncload racecheck), `sim_prepare` worst 258.2 s. Extra harness eager+graph ALL OK: full b1 ctx 110k and 130k at q_len 1 and q_len 8; full b16 and b32 ctx 130k; sliding verify b48/b56/b64 at ctx 40k and 50k. Extra stress 12/0, routes `sl` (full d1), `wv9` (full v1 and sliding verify), `c1` (full d16/d32 at 130k). Sanitizer logs contain `[selftest] skip (compute-sanitizer)`. An earlier gate of the pre-narrow md5 `a88572f8` also passed; it did not cover full d16/d32 at ctx 130k.

**Nearby, before** (audit log `h200/results/rental_mirror/20261027_083818/logs/attention.nx.nearby.board.log`, vs SGLang):

| shape | us (ours / SGLang) | speedup |
|---|---|---|
| full d1 ctx 100k | 18.37 / 38.16 | 2.072× |
| full d1 ctx 120k | 27.38 / 41.23 | 1.509× |
| sliding verify b40 ctx 50k | 21.15 / 47.78 | 2.262× |
| sliding verify b48 ctx 40k | 43.15 / 49.58 | 1.144× |

**Nearby, after** (lab `8cb4bdc5`, same node, ratio = old fallback / new):

| shape | routes (new / old) | us | ratio |
|---|---|---|---|
| fd1 ctx 110k | sl/n2 vs c1/c512 | 25.31 / 29.63 | 1.172 |
| fd1 ctx 130k | sl/n2 vs c1/c512 | 25.86 / 30.62 | 1.175 |
| sv48 ctx 50k | wv9/s2 vs hyb | 27.04 / 46.18 | 1.714 |
| sv56 ctx 50k | wv9/s2 vs hyb | 27.78 / 40.45 | 1.479 |
| sv64 ctx 50k | wv9/s2 vs hyb | 28.35 / 40.48 | 1.445 |

fd16_130 and fd32_130 on that pre-narrow payload were the two losses above. The frozen file now takes those heuristic routes, so the ratio against the pre-robust fallback is 1, and the exact-check geom confirms them on H200. A cross-node sketch against the audit's SGLang times: the new full-d1 times at 110k/130k are 25.3–25.9 µs against 41.23 µs at ctx 120k (about 1.6×, from 1.509×), and sv48's 27.04 µs against 49.58 µs at ctx 40k (about 1.8×, from 1.144×). Those sketches mix nodes and, for sv48, contexts. The lab ratios are the measurement.

WV9 `fence.proxy.async` count is unchanged (5). No cluster size 1 paired with push.

## HANDOFF (round-12 agent, end of session 2026-10-27 ~19:00 UTC)

**Board:** `cand_r12_frozen_b.py`, 2.184x (c33f3be0).

**Best frozen: `cand_r12_frozen_c.py` (F-c12, md5 c7ad9960).**
- Exact check bd62bb2d: 2.157x (a slow-node draw).
- Judge paired lab R12-9 aab4f701, against F-b12's routes on ONE node: all 7 changed shapes are faster, with CIs above 1.00 (sd1 1.030, fd1 1.013, sd16 1.019, sd32 1.062, fv1 1.056, sv16 1.074, sv32 1.039). The controls came in at 1.00 and the score estimate is **x1.0153**. The lab file's own score was 2.180x.
- Real sm_90a gate passed (0071) and the local gate passed.
- **Submit status:** not submitted. The Kimi and Grok reviews are running; the coordinator handles the swap question with Yannic. No trim is needed.

**Decode port:** problems/decode_layer/o15/make_o12_att.py.
- The decode lab 1aeb0cf4 adopted **t32s, t256s**. They go to the integrator as `--freeze --adopt t32s,t256s`, about +0.13 % decode.
- Rejected: t1f and t16s (faster standalone, not faster in the layer) and t1s (SL2 is not faster than the r3 SL fork).

**Open items:**
1. The cheap-model work items W1 (full v16 / v32 role budget), W2 (sliding v1 chain) and W3 (decode t1f / t16s in-layer diagnosis). They are in the section below, each self-contained.
2. The F-c12 reviews, then Yannic's decision.
3. H200 agenda items 7-8 (full d1 sweep with SW + PIPE; fv1 merge_tw). These are low value.
4. Real sm_90a sanitizers of the decode SL2 port. The VM is stopped; the same transforms passed them in attention job 0071.

## W1 H200 commands -- full verify v16 / v32 on WV9 TU, step 1: the per-role budget (prep 2026-10-27 ~20:10 UTC)

Covers open item 1 / W1 step 1: measurement only, no kernel change. Base `cand_r12_frozen_c.py` (F-c12, md5 c7ad9960),
not edited.

**Files** (all new): `r13/w1/mk_w1.py` (generator) -> `r13/w1/cand_w1_lab.py` (md5 1bb0497d, 8149 lines = the base
byte-identical + a 399-line import-time lab). The lab builds its own WV9 module (`namespace wv9x`) with exactly two
configs: 15136 (the board's full-verify TU config, the paired control) and **15144 = 15136 | 8** (PROF). The board's
module, routes and SASS are untouched. Route at both shapes: `_TABLE[(False, 16|32, 8, 16, 2, 1)]` -> `_r11_up` ->
VAR 15136, then `merge_tu`; no PW (that is 14848 only, `_R12_PW`).

**Commands** (exclusive lane, strict FIFO; sync first):

```bash
bash h200/remote_dev.sh sync okc-h200 problems/attention_decode
bash h200/remote_dev.sh queue okc-h200 --timeout 1200 --label att-w1-prof --env W1_DEADLINE=1500 -- python3 problems/attention_decode/r13/w1/cand_w1_lab.py
bash h200/remote_dev.sh queue okc-h200 --timeout 900 --label att-w1-nsys16 -- nsys profile --capture-range=cudaProfilerApi --cuda-graph-trace=node --force-overwrite=true -o /okc_cache/w1_fv16 python3 h200/profile_one.py problems/attention_decode/cand_r12_frozen_c.py --problem attention --index 9 --single-range --iters 4
bash h200/remote_dev.sh queue okc-h200 --timeout 900 --label att-w1-nsys32 -- nsys profile --capture-range=cudaProfilerApi --cuda-graph-trace=node --force-overwrite=true -o /okc_cache/w1_fv32 python3 h200/profile_one.py problems/attention_decode/cand_r12_frozen_c.py --problem attention --index 11 --single-range --iters 4
bash h200/remote_dev.sh queue okc-h200 --timeout 300 --label att-w1-tr16 -- nsys stats --report cuda_gpu_trace /okc_cache/w1_fv16.nsys-rep
bash h200/remote_dev.sh queue okc-h200 --timeout 300 --label att-w1-tr32 -- nsys stats --report cuda_gpu_trace /okc_cache/w1_fv32.nsys-rep
bash h200/remote_dev.sh jobs okc-h200                       # the six ids, in this order (0001-... on an empty queue)
bash h200/remote_dev.sh wait okc-h200 <id-of-prof> --timeout 1800   # then the other five, or log <id> --tail 0
```

| job | what | expected |
|---|---|---|
| att-w1-prof | the PROF lab, fv16 + fv32 | 4-6 min cold (M1 ~40 s + M2 ~33 s + lab module ~15-20 s, 2 x 12 cold replays, reference checks); 2-3 min warm |
| att-w1-nsys16 / nsys32 | `--cuda-graph-trace=node` of full verify 16 / 32 (scored indices 9 / 11) on the frozen base | 3-4 min each (builds cached) |
| att-w1-tr16 / tr32 | the node-level trace table | seconds |

Total ~15 min. `queue` returns at once with the id on stdout. The nsys jobs profile `cand_r12_frozen_c.py`, not the lab:
that is the production route at these shapes (the lab only adds PROF stamps), and it keeps the lab's import cost out of
the profiled process. `cuda_gpu_trace` lists start / end / duration per kernel instance, so the gap between the last
`wv9_kernel` end and the `merge_tu` start is the exposed tail (4 replays = 4 rows each of `_pre_kernel_r`, `wv9_kernel`,
`merge_tu`).

**What the lab prints** (`grep '^W1 '` in the log):

- `W1 <tag> graph cold us n<reps> | route .. | prof .. x<ratio> b<bad> e<err> d<diff> | nomerge .. | merge_tu+1 node ..`
  -- the PROF build against the board route on the same data (`x<ratio>` is the PROF overhead, `d` must be 0) and the
  no-merge graph, so the last field = merge_tu + one node's launch.
- `W1 <tag> role cyc/tile` -- cons wait / qk / smx / pv / act / tot, load wait / iss / tot, tr wait / work / tot, median
  over CTAs and reps (slots 0-11 of `p.prof[CTA][16]`; the same readout as the r9 PROF lines and the r12 lab1 `wvprof`
  tail).
- `W1 <tag> role raw cyc` -- the per-CTA median sums, directly comparable to the r9 PROF numbers.
- `W1 <tag> ctas <n>/<N> empty <e> | span / own / skew | tiles p10 p90 max` -- TU split balance and kernel span (TU:
  nsplit = CTAs in total, so 132 CTAs = one wave on 132 SMs).
- `W1 <tag> us/tile@1.98GHz | cons act .. load iss .. tr work .. | span/tile .. | busy% cons .. load .. tr .. | binder ..`
  -- active cycles per tile per role, each role's busy share of its own total, and the argmax.

### Decision rule (step 1 -> which role binds -> step 2)

Read `binder` and `busy%` on **both** shapes: one config serves both, so the role has to bind on both. In order:

1. `merge_tu+1 node` >= 4 us (or the nsys trace shows >= 3 us from the last `wv9_kernel` end to the `merge_tu` start)
   -> do merge_tu first. It is a separate, small change (gate / v_scale before the wait are already there: check the wave
   count and whether the nsplit loads issue back to back). Alone it is worth only ~0.4 % of score over fv16 + fv32, so it
   rides along with the role fix, it does not replace it.
2. Otherwise the binder decides step 2:
   - `cons` (cons act/tile largest and `cwait` a large share of `ctot`: the consumer is the throughput limit and stalls on
     `full[s]`) -> FA3 inter-WG ping-pong (`r9/wv9_lab7.cu` VAR 256 "PP" is the template, re-based on the r11 consumer).
   - `loader` (`liss`/tile largest and `lwait` small: the loader is busy, not starved) -> per-key-row loader mapping with
     immediate cp16 offsets (one shfl + one row offset per key, not per chunk).
   - `transposer` (`twork`/tile largest and `twait` small) -> ldmatrix / stmatrix V^T (FA3's V^T path).
3. If `span/tile` > ~1.5x the largest role active/tile, no single role binds: the ring depth / the OVL dependency (ST4,
   the consumers hold stages k-1 and k) is the limit -> step 2 = decouple V^T slots from K/V-raw (the R9 reading)
   instead of instruction cuts.

Per-role reading of the slots: `liss` is loader warp 0 only and `twork` is transposer warp 0 only (NLD = 2: the second
warp of each role runs beside it), and the consumer slots are one consumer warpgroup (kh 0) of the two, which split the
kv heads. So all three per-tile numbers are wall times of a role and can be compared directly.

Calibration: R11 cut instructions (consumer 441 -> 344, transposer 616 -> 345, loader 528 -> 432) and gained only 9-12 %,
so a big instruction count is not by itself proof that its role binds; `busy%` and the `cwait` / `lwait` / `twait` shares
decide. Step 2 is accepted only if >= 3 % paired on **both** full v16 and full v32 (each shape alone is ~0.5 % of score).

### Per-role table (fill from the att-w1-prof log, before any edit)

| shape | graph us route / prof | span us | tiles/CTA p10-p90 | cons wait / qk / smx / pv (act) | load wait / iss | tr wait / work | binder |
|---|---|---|---|---|---|---|---|
| full verify 16 (idx 9) | | | | | | | |
| full verify 32 (idx 11) | | | | | | | |

r9 PROF reference (fB16 NLD1 OVL, per BN128 tile, cycles): consumers wait 2,928 | QK 375 | softmax 1,767 | PV 33 (act
2,175); loader wait 73 | issue 4,648; transposer wait 3,792 | work 1,192 -- that is NLD1, before the r11 cuts.

Notes
- If `cand_r12_frozen_d.py` (md5 94581c47, `r13/mk_robust.py`, written 19:57 by the r13 robust item) becomes the board
  before the session, re-base with `python3 r13/w1/mk_w1.py cand_r12_frozen_d.py r13/w1/cand_w1_lab_d.py`: the WV9_CFGS
  block, `_R11_UP`, `_R12_PW` and the full-verify route entry (132, (128, 4, 2, 1, 32), 't') are identical in c and d, so
  the generator's anchors hold; only the file name in the two commands changes.
- The lab's caches are the r12 lab1 synthetic ones (full layer, agentic +-7.5 % lengths, page 1, kv_scale 1.0); the scored
  shapes say `dist coherent`. VAR 15136 compiles no data-dependent path (no DR / LZ / LZW bit), so the role budget does
  not depend on the distribution; the nsys jobs use the judge-shaped inputs anyway.
- Local smoke (RTX 5070 Ti, sm_120 `WV_EMU`, `W1_ONLY=fv16,fv32 W1_REPS=0.34 dev/gpurun .venv-judge/bin/python
  problems/attention_decode/r13/w1/cand_w1_lab.py`), 20:08 UTC on the final file (md5 1bb0497d), exit 0: the lab module
  builds with exactly its 2 configs, both shapes print all 12 slots, `d 0.0e+00` (the PROF build is bitwise identical to
  the route), 0 bad replays, err 0.0090 / 0.0103 (the E4M3-q reference level), PROF overhead x0.991 / x0.986,
  `ctas 132/132 empty 0`, tiles p10/p90 150/151 and 305/306 (the TU split is even), binder `cons` with busy% 68 / 17 / 13.
  The local emu graph times (437 / 856 us) mean nothing.

## H200 DEV SESSION AGENDA -- EXECUTED 2026-10-27 15:40-16:40 UTC (results: "H200 RESULTS" in the R12 section; items 1-6 done, 7-8 open) (attention; tool: bash h200/remote_dev.sh up|sync|run|fetch okc-h200, RUNBOOK sec. 10)
Sync first: `bash h200/remote_dev.sh sync okc-h200 problems/attention_decode`. Every lab file below runs its lab AT IMPORT on
sm_90 (prints LAB12* lines, ~2-4 min incl. builds; builds cached after the first run): `bash h200/remote_dev.sh run okc-h200
--timeout 15m -- python3 -c "import runpy; runpy.run_path('problems/attention_decode/<lab.py>')"`. Scored-shape indices for
h200/profile_one.py (--problem attention): 0 sliding d1, 1 full d1, 2 sliding d16, 4 sliding d32, 6 sliding v1, 7 full v1,
8 sliding v16, 10 sliding v32. Priority order (score per us: sliding d1 1.33 %, sliding v1 1.10, full d1 0.45, d16 0.39,
full v1 0.37, v16 0.32):
1. **ncu source-level stalls of the sliding-d1 SL kernel** (the ~3.7 us after the K/V landing: tile 1.05 + in-CTA merge 0.5
   + push 0.3 + final merge / norm / gate / store 1.2 us that the SASS does not explain): `run --timeout 20m -- ncu --set full
   --import-source yes --kernel-name regex:sl_kernel --launch-skip 3 --launch-count 3 -o /okc_cache/r12_sd1 python3
   h200/profile_one.py problems/attention_decode/cand_r12_frozen_b.py --problem attention --index 0 --iters 6` (+ the same
   for --index 1 full d1, 2 sliding d16). Read: warp-state samples per SASS line in the tile loop and from the push-merge
   mbarrier wait to the output STG. Decide: the top 3 stall sites set the R13 kernel edits (e.g. LDS-after-st.async, MUFU
   chains, barrier waits); if the epilogue is mostly one wait, restructure it (merge on more threads / fewer phases).
2. **SW (swap-AB decode tile) + PW (PDL pre -> WV9), both built and locally correct: lab r12/cand_r12_lab4.py (md5 367bb254;
   = R12-3, cand_r12_frozen_b.py + lab 4)** -- if R12-3 already ran on the judge, run only the sweeps it suggests:
   `run --timeout 15m -- python3 -c "import runpy; runpy.run_path('problems/attention_decode/r12/cand_r12_lab4.py')"` ->
   LAB12B lines: SW / SW+PIPE vs F-b12's routes at sliding d1 / d16 / d32, full d1 (+ cluster-size variants, nearby d2 /
   d8 / full d2) and SW PROF stamps. Keep per shape if >= 3 % paired, 0 bad replays, error <= the route's (local: equal).
   Then R12-4 = r12/cand_r12_lab6.py (md5 25ac0ccc): sliding v1 split count + warp-per-row merge (MT33 / 24 / 17 / 16 /
   9, s17 / s9) and UNR (unrolled final merge) / SW+UNR at sd1 / sd16 / sd32 / fd1, same run command. Freeze with
   r12/mk_r12frozen.py (--sw / --unr / --pw / --wvmt all implemented and pre-validated on r12/spec_c12b.py).
3. **full d1 config sweep under PIPE** (only 6 points measured): n1 / n2 x c33 / c44 / c66 / c88 x push / pull, 1 vs 2 CTAs/SM.
   Keep the best if >= 2 % over n2/c66/p/q paired.
4. **nsys of sliding v1 (WV r4 s33 + wv_merge) and sliding v16 (pre + WV9 + merge_t)**: `run -- nsys profile
   --capture-range=cudaProfilerApi -o /okc_cache/r12_sv python3 h200/profile_one.py problems/attention_decode/cand_r12_frozen_b.py
   --problem attention --index 6 --single-range` (then --index 8): node gaps, PDL overlap of the merge, the pre-kernel's
   2.3-2.6 us (PW = PDL pre -> WV9 is built, see item 2: confirm the overlap in the timeline); add --index 1 (full d1:
   judge 17.0-17.9 us vs a 12.4 us kernel sum in the profile -> where is the rest?).
5. ncu of WV r4 (sliding v1, the 1.10 %/us shape; no in-kernel PROF exists for it) and of wv_merge: where its 9.1 us go.
6. **Real-sm_90a sanitizers** (local runs are sm_120: SL native, WV9 emulation): `run --env PY=python3 --env
   SAN=compute-sanitizer --env CUDA_HOME=/usr/local/cuda -- bash problems/attention_decode/r12/gate_r12b.sh
   cand_r12_frozen_b.py 10` (harness + stress + SL push / PIPE sanitizers + positive controls), for an SW / PW freeze
   `... r12/gate_r12c.sh <F-c12> 10` (+ SW items, WV9 PW routes normal / sync-load), and `... -- bash
   problems/attention_decode/r12/san_pipe.sh r12/cand_r12_lab2.py` (PIPE sync-load protocol check + positive control).
   Needs: memcheck / synccheck 0, racecheck 0 (async off / sync-load), the positive controls > 0.
7. If time remains: full d1 config sweep with SW + PIPE (n1 / n2 x c33 / c44 / c66 / c88); fv1's 132-split wv_merge (2.3 us)
   as 4 warps per row x 33 splits (merge_tw) + an smem combine.
8. Only if R12-3's PW wins: PW2 = issue the K/V tiles that hold no new rows BEFORE griddepcontrol.wait (decode's SL fork
   already does this), Q tracked by its own barrier (qfull: count 32 x NLD loader arrives, consumer mb_wait + proxy fence
   before the first QK); static-split configs only (TU keeps PW). Expect another -0.5 to -0.8 us at sliding v16 / v32.

## Cheap-model work items (standalone attention) -- written 2026-10-27 ~19:30 UTC by the round-12 agent
Base for every item: **cand_r12_frozen_c.py (F-c12, md5 c7ad9960)**, generated by `r12/mk_r12frozen.py` (command in the R12
section). Never edit a frozen file: write a generator `r13/mk_<item>.py <base> <out>` that patches by exact-string anchors
(assert each anchor occurs exactly once; no line numbers), as r12/mk_sl12.py / mk_sl14.py / mk_wv9pw.py do.
**What "1 % of score" costs per shape** (score per us saved; times = judge us on F-c12): sliding d1 1.33 %/us (~6.8 us), sliding
v1 1.10 (~9.7), full d1 0.45 (~16.3), sliding d16 0.39 (~9.9), full v1 0.37 (~17.6), sliding v16 0.32 (~14.2), sliding d32
0.21, sliding v32 0.19 (~16.9), full v16 0.115 (~104; DRAM floor 63.4), full v32 0.068 (~195; floor 126.8). So >= 1 % needs
about -0.75 us at sliding d1, -0.9 us at sliding v1, or -4.5 % on BOTH full v16 and v32 (one WV9 config serves both).
**Shared rules (all items):**
- A/B harness = an import-time lab tail appended to the base (copy r12/mk_r12lab6.py or mk_r12lab8.py: judge-like cold
  replays: fresh inputs per replay, 512 MB L2 flush, paired and rotated variant order, every replay reference-checked, bad
  count printed). Run it on the H200 dev queue: `bash h200/remote_dev.sh queue okc-h200 --timeout 1800 --label att-<item> --
  python3 problems/attention_decode/r12/h200_run_lab.py problems/attention_decode/r13/<lab>.py` (exclusive lane; add the
  lab's deadline constant name to h200_run_lab.py's list). Locally (sm_120) only correctness: `dev/gpurun python3
  r12/run_lab8_local.py`-style drivers (SL runs native, WV / WV9 as WV_EMU emulation: local timings mean nothing).
  No okc from a cheap model: the coordinator schedules judge checks.
- Reference precision: SL routes keep q in f16 (compare against a bf16-q reference), WV / WV9 routes quantize q to E4M3
  (E4M3-q reference); r12 labs already carry both (`qf8` argument of the self-check).
- Decision rule: adopt a variant on a shape only if paired time ratio <= 0.97 on the H200 lab (>= 3 % faster), 0 bad
  replays, error <= the route's, and nearby shapes not slower (sliding d2 / v2 / v24, full d2, page 64, kv_scale 1/64:
  final review reruns nearby shapes). Freeze only if the summed expected score gain (table above) is >= +1 %.
- Gate before any freeze: r12/gate_r12c.sh on the H200 exclusive lane (`--env PY=python3 --env SAN=compute-sanitizer --env
  CUDA_HOME=/usr/local/cuda`): memcheck / synccheck 0, racecheck 0 (cp.async.mbarrier.arrive.noinc is invisible to racecheck:
  use `--racecheck-memcpy-async no` plus the sync-load build), positive controls must fire; old configs must compile to
  IDENTICAL sm_90a SASS (r11/sass_cfgs.py / r12/build_check.py); sim_prepare (r12/sim_prepare12.py) stays < 262 s.
- Pitfalls: (1) SL with cluster size NS = 1 while push / DSMEM paths run is INVALID (H200 memcheck: "Cluster needs to have
  at least 2 blocks") -- every SL push route uses NS >= 2. (2) Keep WV9's consumer-side fence.proxy.async (NOFC rejected).
  (3) PDL: a dependent kernel reads only true inputs (qkv, scales, page table, seq_lens) before griddepcontrol.wait; the
  primary's outputs only after it, by ld.global.cg asm volatile (not hoistable); the primary triggers
  griddepcontrol.launch_dependents; WV9 (384 threads x 168 regs = the whole register file) cannot co-reside with any other
  CTA, so a PDL primary must leave SMs free. (4) Prepare is at 257.5 s of the 270 s admission deadline: no new load_inline
  module; new kernels go into an existing one, its `_BUILD_EST` entry raised by the measured build delta. (5) Graph-capturable,
  fresh inputs each call, FP8 KV, q >= E4M3, every key attended, no work outside kernel_fn.

### W1. Full verify v16 / v32 on WV9 TU (config 15136 via `_R11_UP`, merge_tu): measure the role budget, then cut the binder
Chance of >= +1 %: **~25 %** (largest absolute gap: 61-65 % of the DRAM floor; LOADONLY diagnostics fed 3.87-3.93 TB/s, the
kernel achieves ~2.9). Model: step 1 any cheap model (Grok 4.7 / DeepSeek); step 2 needs a strong model or a strong review.
- Files: `_WV9_CU` in the base (wv9_kernel: `// --- loader` block with `ptload` / `issue_q` / the `if constexpr (LD)` cp16
  loop; `// --- transposer` block; the two consumer warpgroups), VAR bits listed at the top of wv9_kernel (PROF = 8, TU = 32,
  TR 2048, LD 4096, TM 8192, PW 16384), host `_run_wv9`, `_R11_UP`, merge `_MT_CU` (merge_tu); source history r11/mk_wv9src.py.
- Step 1 (no kernel change): lab that builds VAR 15136 | 8 = 15144 (PROF: clock64 per role, read as in the r12 lab1 tail /
  the R9-3 "LAB r9 PROF" lines: consumer wait / QK / softmax / PV, loader wait / issue, transposer wait / work, cycles per
  tile) at full v16 and v32, plus nsys `--cuda-graph-trace=node` of both shapes (merge_tu tail after wv9_kernel; R11 saw ~5 us
  exposed at full v16). Write the per-role table into NOTES before any edit.
- Step 2 by the binder (R9 PROF before R11: consumers 2,540, transposer work 2,014, loader issue 1,613 cycles / tile; R11 cut
  consumer 441 -> 344 instr, transposer 616 -> 345, loader 528 -> 432 and gained only 9-12 %): loader -> per-key-row mapping
  with immediate cp16 offsets (one shfl + one row offset per key, not per chunk); transposer -> ldmatrix / stmatrix-based byte
  transpose (FA3's V^T path); consumer -> FA3 inter-WG ping-pong (r9/wv9_lab7.cu VAR 256 "PP" is a template, re-based on the
  r11 consumer); merge_tu tail >= 4 us -> make the tail shorter (gate / v_scale loads before the wait already; check the
  wave count and whether its loads issue back to back).
- Decide: >= 3 % paired on both full v16 and v32 (each alone is worth ~0.5 %).

### W2. Sliding verify B1 (WV r4 `wv_kernel<DEFER, FUSE>` /d/f s33 + wv_merge): shorten the dependent chain and the drain
Chance of >= +1 %: **~25 %** (1.10 %/us; nsys: wv_kernel 7.3-7.7 us for ONE 64-key tile per CTA + a 2.5 us wv_merge tail; fine
ncu 0052: long_scoreboard 27 % (FUSE q prologue's qkv load, seq -> page table, K/V wait), drain ~5 % at exit). Model: cheap.
- Files: `_WV_CU` in the base: `wv_kernel` (template <bool DEFER, bool FUSE>), its `// ---- q tile` block (FUSE branch:
  bf16x8 -> rms8 -> rope8 (own __ldg of invf, fp64 reduction, __sincosf) -> e4m3 -> st.shared -> fence_async_smem), the
  page-table prologue (`pt0[k] = pte(k)`, `pt_a`, `pt_b`), the partial stores (`p.ws` float2 stores, `p.wsl`), `wv_merge`
  (ld_cg / ld_cg4 of ws / wsl after griddepcontrol.wait), host `wv_launch` (variant 0-3 -> template) and `_run_wv` (ws / wsl
  allocation). Route: `_TABLE` entry for (True, 1, 8) = wv s33 /d/f.
- (a) Page-table loads first: fence_async_smem (asm volatile, memory clobber) pins the FUSE q prologue before every pte()
  load, so the page-table DRAM trip starts only after RMSNorm + RoPE of q. Move the `pt0 / pt_a / pt_b` loads (they need only
  `seq`) above the `if (!FUSE) ... else ...` q block. Output must be BITWISE identical (same math, only issue order).
  Expected -0.3 to -0.6 us.
- (b) Half-size partials: ws as f16 (normalized o = a convex combination of unscaled fp8 V values, |o| <= 448, fits f16), wsl stays fp32; the
  merge converts. Halves the 32 KB per-CTA store drain and wv_merge's 1.08 MB of L2 reads. Expected -0.2 to -0.4 us. Error
  must stay <= the route's on every shape incl. kv_scale 1/64; f16 is above both input precisions (FP8 KV, E4M3 q) but say
  so in the diff note for the reviewers. Do (a) first; (b) only if (a) is in.
- New template instantiations go into M1 (C1 + SL + WV build, `_BUILD_EST["m1"] = 61`): keep it to one extra variant.
- Decide: (a) alone >= 0.97 ratio at sliding v1 -> freeze candidate; (a)+(b) together if (b) adds >= 2 %.

### W2 (Grok) -- 2026-10-27, not frozen

(b) skipped. TASK.md keeps BF16 where SGLang keeps BF16, and it allows queries down to FP8 E4M3 and no coarser. reference.py checks the bf16 output and the fp8 cache (`QUERY_DTYPE` is bfloat16). An f16 attention partial is not a stated permission, so `ws` / `wsl` stay fp32 and `wv_merge` is unchanged.

(a) does not edit `wv_kernel`. `r13/mk_w2.py` appends `wv_kernel_ptf` and instantiates only `<true, true>` (one extra kernel, inside the existing WV / M1 module). Host variant 19 = 3|16. `r12/mk_r12frozen.py --ptf` applies that patch; without `--ptf` the F-c12 command still reproduces md5 c7ad99607c04789f5803cfa6b0616158. `cand_r12_frozen_c.py` was not modified. Lab file `r13/cand_w2_lab.py` md5 a08b3d93c530a805d17ed7b9dcc20b4f. The only table change is `(True, 1, 8, 16, 2, 1) -> ('wv', (33, 19))`. `_BUILD_EST` m1 61 -> 65 and wv 38 -> 42 (`BUILD_DELTA_S` 4.0). Device-only nvcc of the extra copy: sm_90a 1.14 s -> 1.31 s, sm_120 `WV_EMU` `WV_STAGES=3` 1.12 s -> 1.27 s. `sim_prepare12.py` on the lab: worst 250.2 s, and the x1.00 m1+m2 failure still skips only `_WV9`.

Memory model. The prologue load is a global `__ldg` of `p.pt`. Its inputs are `seq` (already loaded), the CTA tile range, and `tid >> 2`. The Q shared stores and `fence_async_smem()` stay in the FUSE branch. `issue_row`'s `cp.async` stays after that fence. Nothing written after the fence feeds the address. nvcc sinks a destination load past `fence.proxy.async` because that fence does not alias `p.pt`, so the patch also emits `prefetch.global.L2` of the same address (no destination). sm_90a SASS of `wv_kernel_ptf<true, true>`: five predicated `CCTL.E.PF2` at instructions 108, 120, 127, 133, 138, before the four q-prologue `LDG.E.128.CONSTANT` (199, 321, 444, 620) and before the first `FENCE.VIEW.ASYNC.S` at 708. One `LDG.E.CONSTANT` is at instruction 14; further scalar `LDG.E.CONSTANT` remain after the fence (860, 1047). Kernel length 1952 vs the original `<true, true>` 1928. The original `wv_kernel` instantiations plus `wv_merge` compare identical (5 functions in the base, 6 in the patch, 1 new symbol). WV9's `if (!NOFC) fence_async_smem();` still occurs once in the file and not inside `_WV_CU`.

Local sm_120, `WV_EMU`, 2 reps (timings are not a decision; n=2): ndiff 0, dmax 0, bad replays 0, errors matched on sv1 / sv2 / sv1p64 / sv1kv.

H200 lab check **b9674da031cd44ee** (`okc check` of `r13/cand_w2_lab.py`, not submitted). status ok, passed, 16/16, speedup 2.156623584791228, CI [2.1242742310193594, 2.1889729385630963]. This file's `kernel_fn` uses variant 19 on sliding verify v1, so that geomean includes the patch. F-c12 check bd62bb2dc1af4b97 was 2.1570986352562587, CI [2.1247, 2.1895]. Unpaired judge median, verify 1 sliding: F-c12 10.555 us (2.200x) vs this file 11.348 us (2.029x).

Paired lab. ratio = upper median of ptf/base raw graph times; dus = upper median of base−ptf. The A/B calls `_run_wv` with (33, 3) and (33, 19) on every shape. sv2 and sv1p64 print `[sl/n16]` because those shapes are not the s33 table key. 0 bad replays, ndiff 0, both errors 0.0018.

| shape | n | base us | ptf us | ratio | dus us | ndiff |
|---|---:|---:|---:|---:|---:|---:|
| sv1 | 48 | 13.79 | 14.88 | 1.0773 | -1.024 | 0 |
| sv2 | 20 | 14.46 | 15.65 | 1.0813 | -1.120 | 0 |
| sv1p64 | 12 | 13.98 | 15.10 | 1.0766 | -0.960 | 0 |
| sv1kv | 12 | 13.95 | 15.36 | 1.1047 | -1.216 | 0 |

sv1 ratio 1.0773 does not clear 0.97 (ptf is slower by about 1 us). Nearby shapes are slower too. The hoist is bitwise identical and loses time: the prefetches do not cover the page-table miss. Not adopted. No frozen file, no local gate, no second check. Frozen md5: none.

### W3. Decode in-layer diagnosis of t1f / t16s (the decode attention rows that won standalone but not in the layer)
Chance of keeping the gain: **~20 %**; value <= +0.13 % decode. This is a decode_layer item, kept here with the other
cheap-model items. Model: cheap (Grok 4.7 / DeepSeek); a judge lab check is needed (the coordinator launches; the H200 VM is stopped).
- Evidence (decode lab 1aeb0cf4902947c0, problems/decode_layer/NOTES.md "o12 attention port"):
  - t1f is SL2 (2,0,8,132) -> (2,0,8,132,7) = push+PIPE+SW. Attention alone 0.931 (19.92 -> 18.56 us); whole layer 1.0018 (88.3 -> 88.4).
  - t16s is the r3 SL fork (8,0) + sl_pdl -> SL2 ('sl2', (6,0,8,1,5), 1). Attention alone 0.960 (13.66 -> 13.15); layer 1.0061 (131.8 -> 132.6).
  - NOTE: the L2 prefetch stream beside attention is ALREADY OFF at buckets 1 and 16 (plan pfa_s = pfa_f = -1, pf = 0), so it is not the cause.
  - What does differ in-layer: the PDL chain (plan pdl True: the qkv GEMM is PDL-launched, then attention, then the PDL-launched o GEMM, `skinny` at T1 / `skinny_fused` at T16); SL2's PDL entry (a9 tuple [2]; only ncl == 1, so never at T1f); the L2 state after the qkv GEMM.
- Files: problems/decode_layer/o15/o12_att_tail.py (`_o12a_pair`, `_o12a_attn`, `_o12a_lab`, `O12A_ROWS`); problems/decode_layer/o15/make_o12_att.py (`main`: the `--lab` / `--freeze` flags); `_layer` honours `plan["_stop"]` (stage attribution: return after stage 1 qkv, 2 attention, 3 o projection, ...; it then returns None).
- Implement (tail only, no kernel change):
  1. `O12A_DIAG = False  # o12a-diag` plus `O12A_DIAG_ROWS = [(tag, row, base_overrides, cand_overrides, cand_route or None = the row's route), ...]`.
  2. In `_o12a_lab`: if O12A_DIAG, run ONLY the diag rows with `_o12a_pair(state, data, dict(plan, **bov), dict(plan, **cov, **{key: route}), key, tag, numerics=...)`. Print `[o12a] DIAG ...`; never adopt.
  3. Give `_o12a_pair` a `numerics=True` parameter. When False (every `_stop` row: `_snapshot` needs the full layer), skip the snapshot / `_agree` block. The routes' numerics are already proven by 1aeb0cf4.
  4. Add `--diag` to make_o12_att.py: sets O12A_LAB = O12A_DIAG = True.
- Diag rows:

| tag | row | base | cand | kind |
|---|---|---|---|---|
| t1f@stop2 | t1f | `{_stop: 2}` | `{_stop: 2}` | diagnostic |
| t1f@stop3 | t1f | `{_stop: 3}` | `{_stop: 3}` | diagnostic |
| t1f@nopdl | t1f | `{pdl: False}` | `{pdl: False}` | diagnostic |
| t1f@sw | t1f | `{}` | route `('sl2', (2,0,8,132,5), 0)`, push+SW without PIPE | SHIPPABLE |
| t1f@push | t1f | `{}` | route `('sl2', (2,0,8,132,1), 0)` | SHIPPABLE |
| t16s@stop2 | t16s | `{_stop: 2}` | `{_stop: 2}` | diagnostic |
| t16s@stop3 | t16s | `{_stop: 3}` | `{_stop: 3}` | diagnostic |
| t16s@np | t16s | `{}` | route `('sl2', (6,0,8,1,5), 0)`, no PDL entry | SHIPPABLE |
| t16s@np-both | t16s | `{sl_pdl: 0}` | route `('sl2', (6,0,8,1,5), 0)` | diagnostic |

- Commands:
  - Generate: `python3 problems/decode_layer/o15/make_o12_att.py problems/decode_layer/cand_o11a_cz_frozen.py problems/decode_layer/o15/cand_o12att_diag_cz.py --lab --diag`.
  - Local smoke (timings meaningless locally): `cd problems/decode_layer && OKC_MEM=12G ../../dev/gpurun ../../.venv-judge/bin/python local_check.py o15/cand_o12att_diag_cz.py --graph --cases "batch 1, ctx 80000, layer full, page 1, dist soft;batch 16, ctx 80000, layer sliding, page 1, spread agentic, dist soft"`. Expect one `[o12a] DIAG` RATIO line per diag row, PASS on both cases, and no `ADOPT`.
  - Also run o15/gate_o12_att.sh `lab` on it.
  - Then ask the coordinator for ONE decode lab check. Never run okc yourself.
- Decision rule:
  - (a) A SHIPPABLE row is adopted only under the unchanged O12A_RULE (attention-only <= 0.97 AND layer <= 1.000, numerics, rdy 0) against the UNMODIFIED base plan. Then add it to `O12A_ROWS` under a new tag (e.g. `t1f_sw`, `t16s_np`), regenerate, re-run the local gate, and hand the tag to the integrator via the decode NOTES.
  - (b) Diagnostic rows are never shipped. They locate the loss:
    - stop2 layer-prefix ratio <= 0.98 while stop3 / full ~1.00: the o-projection stage absorbs the gain. That is outside the attention region; write it up for the integrator.
    - stop2 ~1.00: the loss is at the qkv -> attention boundary. The PDL entry and the variants above decide.
    - nopdl / np-both ~0.98: PDL overlap hides the gain.
  - (c) If nothing ships, close W3 and record the readings.
- Pitfalls:
  - PIPE is never PDL-launched (_run_sl2 enforces it). T1f (ncl 132) never gets the SL2 PDL entry.
  - `_stop` graphs return None: no numerics there.
  - Keep each SL2 config's push bit set: push needs NS >= 2, and `_sl2_geom` refuses n = 1 with push.
  - Rows add ~0.2 s each to prepare (O12A_END_S 272 guards).
  - Do not touch the MoE / o11b regions.

### Rated below 25 % (not work items; reasons)
- Sliding d1 final merge (fine ncu: push wait -> store ~30 % of samples): UNR already took ~0.3 us; what remains after the push
  wait is ~1.3 us of an 8-thread chain (max over 16 lse, 16 ex2, weighted sum, RMSNorm, gate, store). A 64-128-thread merge
  plus a smem combine saves <= ~0.4 us (0.5 %); ~15 %. Measure first with the SL_PROF build (r12 lab1 tail, stamps 9-11).
- Full d1 cross-cluster merge in-kernel (drop sl_merge, ~3 us tail): needs a grid-wide wait over 264 co-resident CTAs
  (cooperative launch or a deadlock risk) -- strong-model work, ~15-20 %; also decode-relevant (decode full d1 = SL2 n2/c132).
- PW at sliding verify with the compact RoPE: `_pre_kernel_rb` still has libdevice cos / sin (only full v1 uses PW, no RoPE
  there), so PW + --pf at sliding v16 / v32 was never measured; a one-line generator change + lab, but sliding v16 / v32 are
  worth 0.32 / 0.19 %/us -> at most ~0.4 %; <10 % for >= 1 % (worth a lab only as a filler).

## ROUND 12 (agent, 2026-10-27 12:25-18:00 UTC): small-shape time budget (sliding B1-32, full B1) -> cheapest path per piece
**H200 SESSION LIVE (2026-10-27 ~15:40 UTC, moved up; queue = h200/remote_dev.sh queue, RUNBOOK 10a):** queued 0005-att-ncu-sd1,
0006-att-lab4 (= R12-3, replaces the judge lab check), 0007-att-lab6 (= R12-4), 0008-att-nsys-sv1, 0009-att-nsys-sv16 (exclusive);
0010-att-gate-b12, 0011-att-gate-spec, 0012-att-san-pipe (--shared, real sm_90a sanitizers). Outputs: h200/results/dev/att/
(ncu / nsys), job logs ~/okc_dev/jobs/<id>/log (fetch). Labs run via r12/h200_run_lab.py (deadlines raised to 1500 s).
**BOARD NOW = cand_r12_frozen_b.py: scored run c33f3be0d3f74437 = 2.184x [2.151, 2.216] (rank 100; Kimi + Grok CLEAN).**
**H200 RESULTS (dev session, judge-like labs, paired, every replay reference-checked; logs ~/okc_dev/jobs/<id>/log):**
- 0005 ncu sd1 (h200/results/dev_20261027/att/sd1.*): kernel ~7.9 us under ncu; only 88 PC samples; epilogue = 27 % of them
  for 14K of the kernel's instructions; its top single stall = CCTL.IVALL right after the push mbarrier's try_wait.acquire
  .cluster (long_scoreboard 6 samples; the L1 invalidate a cluster-scope acquire emits; the epilogue reads only the st.async
  staging in smem + registers -> a CTA-scope acquire MIGHT suffice: memory-model question, NOT shipped; ask Argon first).
  Finer ncu queued (0027 sd1, 0028 sd16: 30 / 20 launches, sampling every 32 cycles).
- 0006 lab4 (= R12-3): sd1 route 9.44 us | SW n16 x1.003, **SW n8 x1.049**, SW+PIPE n8 x1.017, SW n12 0.983; fd1 (n2/c66/q)
  19.46 | SWQ x1.116, **SWQ n1/c132 x1.196 (16.16 us)**, SWQ n2/c132 x1.139, SW n2/c132 x1.104, SWQ n2/c44 0.894; sd16 SW
  x1.021, SWQ 1.013; **sd32 SWQ x1.072**, SW 1.047; **fv1 PW8 x1.062** (RB8 alone 0.979); sv16 RB8 0.883 / PW8 0.946 / PW4
  0.979 and sv32 RB8 0.892 / PW8 0.939 / PW4 0.900 (PW LOSES at sliding verify: the blocked pre-kernel alone is ~12 % slower
  there, the PDL overlap does not pay it back); fv16 PW 1.012, fv32 1.008; nearby sd2 SW+push 1.057, fd2 SWQ n2/c66 1.143 vs
  C1. 0 bad replays. Fine sd1 stamps: push wait done 4.42 -> max 4.70 -> **weighted sum 5.47 (0.77 us)** -> norm 5.73 ->
  gate + store 5.95 -> exit 6.05.
- 0007 lab6 (= R12-4): sv1 MT33 x1.003 (warp-per-row merge = wv_merge), MT24 0.829, MT17 0.812, MT16 0.786, MT9 0.716, s17 0.833,
  s9 0.692 -> backlog A4 REFUTED, s33 + wv_merge stays (nearby sliding v2: WV s33 x1.246 vs its SL route); **UNR x1.043 at sd1
  (bitwise identical)**, SWU 1.031, SWU n8 1.017, UNR n12 0.987; UNR LOSES below 16 ranks (it always runs 16 iterations): sd16
  0.977, sd32 0.992, fd1 QU 0.976; sd2 UNR+push 1.070.
- **n1 CLUSTERS ARE INVALID with DSMEM (H200 memcheck, job 0024):** `san_pipe.py` imports the lab-2 file, whose lab
  auto-runs at import on sm_90, so memcheck saw the lab's fd1 variants: the cluster-SIZE-1 config (n1/c132: grid (1, 132))
  push path st.async's into its own CTA -> "Invalid __shared__ write of size 16 ... Cluster needs to have at least 2
  blocks", then a launch failure under the tool (it produced correct outputs without the tool: lab4 SWQn1c132 b0). So
  NEVER route SL with NS = 1 while push / DSMEM paths run (the pull path's mapa / ld.shared::cluster to self is the same
  class; NS = 1 is only a geometry fallback today). F-c12 regenerated with full d1 = n2/c132 (lab4 SWQ n2/c132 x1.139).
  Lab drivers that import lab files must strip the auto-run (TODO san_pipe.py). Confirmation run queued (0043).
- **F-c12 (SUPERSEDED, md5 40f5b287, full d1 n1/c132)**: `r12/mk_r12frozen.py cand_r11_frozen_b.py <out> --push-b1 --pipe
  "f1=1,0,8,132,1,1,1,0;s1=16,0,8,1,1,0,0,1;s16=6,0,8,1,1,0,1,0;s32=7,0,8,1,1,1,1,0" --sw --unr --pw "14848=8:full"`**:
  sliding d1 UNR (n16 push), full d1 SW + PIPE n1/c132 push, sliding d32 SW + PIPE, sliding d16 SW, full v1 PW (scope full:
  the BN64 config stays non-PW at sliding v16 / v32); _BUILD_EST m1 61 / sl 52 / m2 43 / wv9 43. Expected vs F-b12: sliding d1
  -0.28 us, full d1 -2.8, d16 -0.2, d32 -0.9, full v1 -1.0 -> about +2.3 % (2.184 -> ~2.23). Queued 0029 (paired replica vs
  F-b12), 0030 (vs SGLang), 0031 (real-sm_90a gate r12/gate_r12c.sh, shared); local gate running. Needs ONE exact okc check
  (2026-10-28) + Opus / Kimi review of the diff vs F-b12 (SW tile, UNR loop, PW + _pre_kernel_rb, the PIPE n1 route).
- **F-c12 = cand_r12_frozen_c.py (md5 0f6b4971) = the same command with `f1=2,0,8,132,1,1,1,0`** (full d1 SW + PIPE n2/c132
  push, 2 CTAs/SM, 264 CTAs; lab4 x1.139 vs the board route; everything else as above). Expected ~+1.9 % over 2.184.
  Queued: 0040 paired replica vs F-b12, 0041 vs SGLang, 0042 real-sm_90a gate (gate_r12c, shared), 0043 n1 memcheck.
  **0040 RESULT (H200 judge_replica --vs cand_r12_frozen_b.py, paired, tests first): geomean x1.0165 [1.001, 1.032]**:
  sliding d1 x1.060 (7.52 -> 7.09), full d1 x1.070 (17.46 -> 16.32), sliding d16 x1.028, sliding d32 x1.077, full v1 x1.048
  (18.48 -> 17.63), unchanged shapes 0.994-1.003; loads: decode 1 x1.065, d16 x1.007, d32 x1.014, verify 1 x1.014, v16 / v32
  x1.00. -> judge expectation ~2.184 x 1.0165 = ~2.22.
  0041 (F-c12 vs SGLang, H200 replica): 2.256x [2.222, 2.290] (loads d1 2.795 / d16 2.333 / d32 2.188 / v1 2.373 / v16 1.940 /
  v32 2.008); 0043 confirmed the n1 memcheck errors (16,578 invalid shared writes with n1/c132 push, then a launch failure).
- 0044 fine ncu sd1 (30 launches, 84K samples; h200/results/dev_20261027/att/sd1f.*): push wait -> epilogue -> store 29.9 %
  (CCTL.IVALL after the push wait 8.7 %, the merge loops ~21 %), prologue 16.2 % (imc / no_inst: param + code cold), K/V wait
  barrier 16.2 % (DRAM), pt + KV issue 14.1 % (seq / page-table trips), tiles 9.7 %, in-CTA merge + push 9.1 %.
- 0054 lab 7 (push wait at CTA scope = no CCTL.IVALL, DIAGNOSTIC): sd1 x1.000, sd16 0.997, sd32 0.992, fd1 1.038 vs ctl 1.016
  -> NO gain: the CCTL samples are the warps waiting for the pushed partials, not the invalidate. Dropped (no Argon question).
- 0045 ncu of _pre_kernel_r at sliding v16 (20 launches): 4.5 us, 1,608 SASS instr, achieved occupancy 6 %, stalls no_inst
  36 % + imc 14 % + long_sb 13 %: the inlined accurate libdevice cos / sin (slow-path branches, BSYNC no_inst spikes every ~74
  instr) make it instruction-fetch bound (full-layer pre-kernels, no RoPE, take 0.6 us). -> lab 8 (compact RoPE) queued 0065.
- 0042 / 0053 real-sm_90a gate of F-c12 (md5 0f6b4971): harness 32 / 24 / 22, stress 0 bad, SL push / PIPE / SW / UNR memcheck
  0 / synccheck 0 / racecheck 0 + positive control fires, WV9 PW routes memcheck 0 / synccheck 0 / racecheck (async off) 0 /
  sync-load racecheck 0 hazards (exit 1: the full v1 80K item printed no line in that run; covered by the normal build).
- **0067 lab 8 (compact RoPE in _pre_kernel_r: fp64 reduction + fast_cosf / fast_sinf, = SL's norm_rope8 math): sliding v16
  x1.070 (18.14 -> 16.93 us), v32 x1.049 (21.25 -> 20.26), nearby v24 x1.046, v16 page 64 x1.068; the pre-kernel alone
  6.27 -> 5.02 us (x1.255); q8 / cache bytes vs _pre_kernel_r: 1 / 131,072 (v16), 0 + 1 k byte (v32), 2 + 1 (v24); errors =
  the route's; 0 bad.** -> folded into F-c12 as --pf (full layers have no RoPE: unaffected).
- **F-c12 FINAL = cand_r12_frozen_c.py (md5 c7ad9960) = `r12/mk_r12frozen.py cand_r11_frozen_b.py <out> --push-b1 --pipe
  "f1=2,0,8,132,1,1,1,0;s1=16,0,8,1,1,0,0,1;s16=6,0,8,1,1,0,1,0;s32=7,0,8,1,1,1,1,0" --sw --unr --pw "14848=8:full" --pf`**.
  Queued 0070 (paired replica vs F-b12), 0071 (real-sm_90a gate incl. the WV9 part, exclusive lane).
  **0070 (H200 paired replica vs F-b12): geomean x1.0194 [1.004, 1.035]** -- sliding d1 1.045, full d1 1.042, d16 1.024, d32
  1.085, full v1 1.061, sliding v16 1.076, v32 1.063, unchanged shapes 0.995-1.001 -> judge expectation ~2.184 x 1.019 =
  ~2.23. **0071 (real sm_90a, r12/gate_r12c.sh on this exact file): harness 32 / 24 / 22, stress 0 bad, SL push / PIPE / SW /
  UNR memcheck 0 / synccheck 0 / racecheck 0 + positive control fires, WV9 PW memcheck 0 / synccheck 0 / racecheck (async off)
  0, sim_prepare 257.5 s.** The sync-load racecheck cannot run on sm_90 (it builds the sm_120 emulation config list; _cid9
  does not remap there -> "config not compiled"): it is a local-only check (passed on sm_120 for PW earlier); local gate of
  the exact file running (/tmp/r12/gate_c12pf_local.log).
- 0052 fine ncu of sliding v1's wv_kernel (WV r4 /d/f s33, 30 launches, 165K samples; h200/results/dev_20261027/att/sv1f.*):
  8.3-8.6 us under ncu, 128 regs, achieved occupancy 12 %; stalls long_sb 27 % (the FUSE q prologue's qkv load, seq -> page
  table loads, the K/V wait), wait 17 %, imc 5 %, no_inst 5 %; drain ~5 % at exit = the 32 KB per-CTA fp32 partial stores
  draining before the CTA can exit (then wv_merge reads 33 x 128 x 65 floats from L2). Next ideas for sliding v1 (1.10 % / us):
  bf16 / fewer partial bytes, or an in-kernel merge only if it removes both the drain and the merge node.
- nsys 0008 / 0009 (cold L2 per replay): sliding v1 = wv_kernel 7.3-7.7 us + wv_merge tail 2.5 us after it (span ~10);
  sliding v16 = _pre_kernel_r 3.3-4.0 us (more than the 2.6 estimated), WV9 starts 0.35 us after it and runs 8.6-9.1,
  merge_t tail 2.8 us (span 15.1). Next for v16 / v32: a faster pre-kernel (ncu 0045 queued), not PDL.
**HANDOFF (16:40 UTC 2026-10-27, after the H200 session):** board = cand_r12_frozen_b.py 2.184 (c33f3be0, rank 100).
**NEXT EXACT CHECK (first attention check of 2026-10-28): cand_r12_frozen_c.py (md5 c7ad9960)** -- H200 paired replica vs the
board file x1.0194 [1.004, 1.035] (expect ~2.23), real-sm_90a gate ALL OK (0071), local sm_120 gate running. Diff vs F-b12
(= r12/mk_r12frozen.py ... --sw --unr --pw "14848=8:full" --pf, every piece measured on the H200, see "H200 RESULTS"):
SW swap-AB decode tile (sliding d16 / d32, full d1 n2/c132 + PIPE), UNR unrolled final merge (sliding d1; bitwise identical),
PW = PDL from a blocked pre-kernel into WV9 (full v1 only), compact RoPE in WV9's pre-kernel (sliding verify). Every old kernel
compiles to identical SASS. Needs Opus + Kimi reviews of that diff before a submit (Yannic decides).
Refuted on the H200: PW at sliding verify (x0.94-0.95), warp-per-row merge / fewer splits at sliding v1 (A4: x1.00 / x0.69-0.83),
CTA-scope push wait (no gain), UNR below 16 ranks, SL with cluster size 1 (memcheck-invalid DSMEM -- never use n1 with push).
Next: sliding v1 (wv_kernel 7.5 us for one 64-key tile per CTA; fine ncu 0052 fetched into h200/results/dev_20261027/att/
sv1f.*, not yet read), the sliding d1 merge chain (fine ncu above), the 3-node sliding verify (pre 5.0 us after --pf, merge_t
tail 2.8 us). Decode-layer port notes: section "Decode-layer port" below.
### Check R12-9 (lab, r12/cand_r12_lab9.py md5 4f7ec41c = `python3 r12/mk_r12lab9.py cand_r12_frozen_c.py <out>`; kernel_fn = F-c12): job aab4f7013cd44245 DONE
Why: F-c12's exact check bd62bb2d (2.157x) ran slower than the board row c33f3be0 (2.184x) although every shape F-c12 changed
got faster (sd1 10.41 vs 11.07 / 10.84 us in c33f / e36e, fd1 20.84 vs 21.44 / 21.01, sd16 13.29 vs 13.72 / 13.61, sd32 16.42 vs
17.65 / 17.63, fv1 20.59 vs 21.88 / 21.57, sv16 17.99 vs 19.37 / 19.20, sv32 21.25 vs 22.08 / 22.09; sv1 unchanged). The 4
bandwidth-bound shapes with identical SASS (fd16 / fd32 = C1, fv16 / fv32 = WV9 TU 15136) were 1-5 % slower than in c33f (fd16
95.2 / 98.4 / 98.0 / 100.0 us over the 4 recent checks): node noise that dominates loads d16 / d32 / v16 / v32.
Lab: F-c12 + import-time paired A/B on ONE node: F-b12's routes (rebuilt from F-c12's modules: sd1 SL n16 push, fd1 SL
(2,0,8,66) push+PIPE, sd16 n6 push, sd32 n7 push, fv1 WV9 14848 no PW, sv16 / sv32 WV9 with F-b12's libdevice _pre_kernel_r)
vs F-c12's (kernel_fn); controls sv1 + fv16 (same code twice). 512 MB flush, fresh lengths / page table / qkv every replay,
order rotates, both outputs reference-checked every 4th replay (bf16-q ref for SL, E4M3-q for WV); 95 % CI of the median
paired ratio; final line LAB12I SCORE = the load-level estimate from F-c12's judge us. Local smoke (sm_120, 5 % reps):
code path OK, 0 bad, controls x1.000 / x1.007.
Hypothesis: paired b12/c12 sd1 1.04-1.06, fd1 1.04-1.14, sd16 1.02-1.03, sd32 1.07-1.09, fv1 1.05-1.06, sv16 1.06-1.08,
sv32 1.05-1.06, controls 0.99-1.01 -> LAB12I SCORE x1.015-1.02 (H200 replica 0070: x1.0194). If it holds, F-c12 is a real
+1.5-2 % and the exact-check deficit was node noise; if a shape is <= 1.00 on the judge, drop that piece from F-c12.
**R12-9 RESULT aab4f7013cd44245 (coordinator launch; 16/16, the file's own score 2.1796x [2.147, 2.212] = F-c12's code on
this node vs 2.157 in its exact check: node noise): every changed shape > 1.00 with the CI above 1.00 -> NO TRIM, F-c12 stays.**
paired b12/c12 (95 % CI): sd1 x1.0304 [1.022, 1.039] (10.85 -> 10.56 us), fd1 x1.0132 [1.005, 1.020] (19.65 -> 19.42), sv16
x1.0742 [1.069, 1.079] (19.65 -> 18.30), sd32 x1.0618 [1.057, 1.065] (17.76 -> 16.70), fv1 x1.0561 [1.052, 1.059] (22.05 ->
20.86), sd16 x1.0185 [1.014, 1.022] (13.79 -> 13.54), sv32 x1.0388 [1.036, 1.044] (22.46 -> 21.63); controls sv1 x1.0023
[0.993, 1.009], fv16 x0.9997 [0.996, 1.002]; 0 bad replays (max err b12 / c12: SL 0.0019 / 0.0019, fv1 0.0036 / 0.0036, sv16
0.0082 / 0.0103, sv32 0.0083 / 0.0083: all E4M3-q-reference level, bar 0.03). **LAB12I SCORE x1.0153** (loads d1 1.023, d16
1.005, d32 1.012, v1 1.019, v16 1.023, v32 1.009) -> F-c12 is a real ~+1.5 % over F-b12; on a node like c33f's that is ~2.22.
fd1 gains less on the judge (x1.013) than on the H200 dev box (x1.04-1.07).

### Check R12-1 (lab, r12/cand_r12_lab1.py = cand_r11_frozen_b.py byte-identical + appended lab; r12/mk_r12lab1.py)
Lab: one extra build (WV9 NOFC/PROF configs 14852 / 14856 / 15140 + the SL source with -DSL_PROF; CPU build check of the
exact source OK, sm_90a: 0 spills except PROF 16 B). Per small-shape route (sd1 / fd1 / sv1 / sv16 / fv1 / sd16 / sd32 /
sv32, + fv16): judge-like cold replays (fresh inputs, 512 MB flush, every replay reference-checked), and three budget
modes on the same graph: cold, codewarm (flush -> the same route on an independent data set B -> A: A's data cold, its
CODE warm), warm (A twice); a one-fill-kernel graph cold / warm as the launch reference. SL routes again on the SL_PROF
build (12 globaltimer stamps per CTA) in all three modes; WV9 BN64 routes with VAR 8 PROF (clock64 per role).
Variants (paired vs the route): sd1 push / n8 / n12 / m3 (80 regs); fd1 push / n4c66 / n8c33 / n2c96; sd16 / sd32
no-push; sv16 / sv32 / fv1 / fv16 NOFC (diagnostic of its BN64 cost; not shippable now) + node splits (pre alone, pre +
kernel without merge).
Hypotheses: (1) INSTRUCTION FETCH is a large part of the small-shape time: SL decode is 2,272 SASS instr = 36 KB
(r11_b source, sm_90a), above the 32 KB that cost ~+2 us cold on the judge (RESULTS.md ca88fb48); the R4 stamps show
~0.6-1.0 us of unexplained time in the one-time phases (tiles 1.0 us for ONE tile per warp, epilogue 1.3 us for 8
threads' merge). Predict cold - codewarm >= 1.0 us at sd1 and fd1 (=> compact kernels are the lever), ~0.5-1.5 at the
WV9 routes; (2) cold - warm (data + code) ~2.5-3.5 us at sd1 (3 dependent DRAM trips seq -> pt -> KV ~0.77 each + code);
(3) warm - triv (the kernels' own chain) <= 2.5 us at sd1; (4) config variants within +-2% of the route (swept before);
(5) NOFC at BN64 +0.5-1.5%; (6) 0 bad replays everywhere.
Decides: if (1) holds (>= 1 us at sd1), R12-2 = compact SL decode kernel (decode-only specialization: no VER / push /
ncl paths, rolled loops) + compact fd1; if not, the merge chain (cbar / DSMEM / epilogue) is the lever.
NOFC (WV9 consumer fence removal) REJECTED (orchestrator 12:40 UTC; Astra dev/research/ASTRA_wv9_fence.md: the PTX
proxy-causality definition does not clearly give the cross-thread composition) -> keep the consumer fence in every frozen
file. Conditions (1) NTR > 0 on shipped configs and (2) the transposer fences every stage before mb_arrive(fullb(s)) were
verified by reading, but that does not matter now. **Check R12-1 launched 12:39 UTC: job b713e7fa502f43bc (md5 9db690ec).**
**R12-1 RESULT b713e7fa502f43bc (12:39-12:47 UTC): passed 16/16, 2.1309x [2.099, 2.163] (an r11_b sample; fd926a5f 2.1218),
lab module 40.9 s, lab 51 s (import +144 s).** Log r12/profiles/cand_r12_lab1.b713e7fa502f43bc.log. The "b120 / b100" on
the SL routes are MY REFERENCE, not a fault: SL keeps q in f16, the lab reference rounded q to E4M3, so SL differs from it
by the E4M3 error itself (0.084 / 0.089 / 0.095 / 0.104, identical for every SL variant, bitwise d 0 between push / pull /
PROF); WV routes (E4M3 q) e 0.002-0.009, 0 bad. Later labs use a bf16-q reference for SL routes. The "warm" mode is biased
(it includes the CPU graph-launch gap: the 1-node fill graph is 5.1 us cold vs 8.8 us warm), so warm = in-kernel stamps only.
### R12 small-shape TIME BUDGET (judge H200, r11_b routes; us; lab cold replay - ~4.3 us fixed = judge time)
1 graph node ~1.0 us (fill-kernel graph 5.1-5.3 us vs the ~4.2 the judge subtracts); instruction fetch (cold - codewarm)
0.13-0.32 us on every route (sv16 / sv32 -0.3 = noise) -> NOT a lever (hypothesis 1 REFUTED: 36 KB of SASS costs ~0.3 us).
| shape (judge) | nodes | DRAM chain (seq -> pt -> KV landed) | main-kernel compute | merge | other |
|---|---|---|---|---|---|
| sliding d1 (7.08) | 1 SL n16 | 2.0-2.3 (warm-L2 1.4-1.7: ~0.6 is cold DRAM) | tiles 1.05 (ONE 32-key tile per warp) | in-CTA 0.45 + cluster bar 0.4-0.7 + DSMEM 0.45 + final merge/norm/gate/store 1.2 + exit 0.1 = 2.65 | launch 1.0 |
| full d1 (17.35) | 2 SL n2/c132 + sl_merge | kvland 4.7-6.5 (20.5 MB at ~4.5 TB/s after a 1.8-2.6 us issue phase) | tiles end 7.4-10.9: 2.7-4.5 us AFTER the last landing (2-3 tiles/warp) | in-cluster 1.5-2.0 + sl_merge ~3 (tail after the slowest CTA) | launch ~1.5 |
| sliding v1 (9.70) | 2 wv /d/f s33 + wv_merge | (no PROF in WV r4) | - | - | 9.1 us GPU over a fill node |
| full v1 (17.40) | 3 pre + WV9 BN64 s132 + wv_merge | consumer full-wait 3.2 | span 11.5: QK 1.2 + softmax 4.1 + PV 0.2 (9 tiles/CTA), loader issue 3.3 | wv_merge 2.34 (nomerge diag) | pre node 0.64 |
| sliding d16 (10.15) | 1 SL n6/p | kvland 3.2-4.4 (issue to 3.4) | tiles +2.5 (~3 tiles/warp: ~0.8 us per tile per warp) | part 0.55 + push 0.3-0.6 + store 0.8 | |
| sliding d32 (13.46) | 1 SL n7/p | kvland 3.8-6.7 (issue to 5.1) | tiles end 6.3-10.75 | ~1.7 | |
| sliding v16 (15.24) | 3 pre + WV9 BN64 s8 + merge_t | consumer full-wait 2.8 | span 7.7: QK 0.54 + softmax 1.77 + PV 0.12 (4 tiles/CTA) | merge_t 1.57 | **pre node 2.6** (RoPE, 128 programs; serialized: no PDL into WV9) |
| sliding v32 (17.86) | 3 pre + WV9 s4 + merge_t | full-wait 3.1 | span 10.9: QK 1.0 + softmax 3.65 (8 tiles/CTA) | merge_t 1.79 | **pre node 2.3** |
Score per us saved (r11_b numbers): sliding d1 1.33 %, sliding v1 1.10, full d1 0.45, sliding d16 0.39, full v1 0.37,
sliding v16 0.32, sliding d32 0.21, sliding v32 0.19, full v16 0.11, full v32 0.07.
Reading: (a) at sliding d1 ~3.7 us of the 6.0 us kernel comes AFTER the K/V landing and is identical cold or warm: serial
in-SM latency (one warp runs ~450 SASS instr per 32-key f16 tile at low IPC; then a 4-step merge with 3 CTA barriers, a
cluster barrier, a DSMEM trip); the DRAM chain (3 dependent trips) is ~2.2 us. (b) full d1 loads at ~4.5 TB/s but computes
only after ALL its tiles landed. (c) on the WV9 sliding routes the Triton pre-kernel node costs 2.3-2.6 us and runs
serialized before WV9. (d) the WV9 consumer softmax is the largest compute piece (0.44-0.45 us per 64-key tile at BN64).
Variants (paired vs route): **sd1 push x1.056 (10.85 vs 11.36, bitwise identical), fd1 push x1.024 (bitwise identical)**,
sd1 n8 x1.028, n12 x0.997, m3 (80 regs) x0.950; fd1 n4c66 x0.828, n8c33 x0.805, n2c96 x0.813; sd16 / sd32 no-push x0.991 /
x0.988 (push stays); NOFC x0.972 sv16, x0.996 fv1, x0.980 sv32, x1.008 fv16 (rejected anyway); PROF overhead 0-6 %.
The R4 FIX stage had reverted push at d1 / full d1 on unpaired cross-run judge numbers (noise +-0.5 us); the paired in-run
A/B (120 / 100 replays, rotated, bitwise identical outputs) says push wins at both.
### Check F-a12 (exact file cand_r12_frozen_a.py, md5 030c3ae4 = `python3 r12/mk_r12frozen.py cand_r11_frozen_b.py <out> --push-b1`)
Diff vs r11_b: one comment line + ONE _TABLE.update line (sliding decode B1 -> ('sl', (16, 0, 8, 1, 1)), full decode B1 ->
('sl', (2, 0, 8, 132, 1)); the push path is the board's own sliding d16 / d32 route code, and R4-5 4f8f5336 ran both B1
push entries on the judge). Fallback snapshots and the nearby heuristics unchanged. Hypothesis: 16/16, hash MATCH; sliding
d1 7.08 -> ~6.6 us, full d1 17.35 -> ~16.9 -> +0.9 % paired. Local gate (r12/gate_r12.sh, 12:54 UTC): ALL OK -- harness
tests 32/32, scored 24/24, nearby 22/22 (eager + graph); judge-like stress 18 shapes x 20 = 360 replays 0 bad; memcheck 0,
synccheck 0, racecheck 0 on the SL push routes (incl. forced n2/c132/p and n2/c40/p); racecheck POSITIVE CONTROL (the R3
race build) = 1 hazard (128 hazards) as required.
**F-a12 RESULT 277abe033f46425b: cand_r12_frozen_a.py = 2.1337x [2.102, 2.176], 16/16, content_hash MATCH -> ACCEPTED.**
Judge us: sliding d1 **6.82** (r11_b 7.08 / 7.09), full d1 17.90 (r11_b 17.35 / 18.42: run-to-run noise exceeds the 0.48 us
paired gain), every other shape = r11_b within noise. Builds m1 40.3 s / m2 33.4 s.
### SL decode PIPE (r12/mk_sl12.py; lab r12/cand_r12_lab2.py = cand_r12_frozen_a.py + lab 2, r12/mk_r12lab2.py)
PIPE (template flag, decode, 8 warps; host: bit 1 of `push`): per-tile mbarrier (count 32) armed by the issuing warp's
cp.async.mbarrier.arrive.noinc after its 16 copies of the tile; consumer warps wait on their tile's barrier right before
computing it. The new-token row gets NO cp.async (no zero-fill can race the store): warp 0 of the owner CTA st.shared's it
after the q __syncthreads and arrives (release.cta) on a new-token barrier the owner tile's consumers also wait on; rows past
it are zero-filled by cp.async as before. Barriers after q / the push staging (+8 x (maxt + 1) B smem). sm_90a: the 4
existing sl_kernel instantiations + sl_merge IDENTICAL SASS; PIPE <false, 8, 0, true> 102 regs, 0 spills, 2,528 instr.
Local (sm_120 native SL, r12/test_pipe_local.py): 20 cases ALL PASS, every output BITWISE identical to the non-PIPE kernel,
graph replays 0 bad. Sanitizers: memcheck 0, synccheck 0; racecheck sync-load build 0, real build with
--racecheck-memcpy-async no 0; with async tracking on 72 hazards, ALL LDGSTS (issue-loop cp.async writes) vs the tile LDSM /
LDS reads (SASS offsets mapped) = the known tool limit (racecheck does not follow cp.async.mbarrier.arrive across threads, as
for WV9's landed barriers); POSITIVE CONTROL (new-token barrier wait removed, sync-load build) = 1 hazard. In the sync-load
build the tile copies finish before the q __syncthreads, so the tile barriers rest on the cp.async.mbarrier.arrive semantics
(the WV9 landed-barrier pattern, judge-proven since R9) + the bitwise-identical outputs.
### Check R12-2 (lab, r12/cand_r12_lab2.py md5 1f95542c; kernel_fn = F-a12): job c063e953a55846f6
**R12-2 RESULT: passed 16/16, 2.1273x (an F-a12 sample), 0 bad replays, ctl x1.000-1.012, PIPE bitwise = route.** Paired:
| shape (route) | ctl | Q (PIPE, same cfg) | others |
|---|---|---|---|
| full d1 (n2/c132/p 20.26 us) | 1.000 | 0.998 | **Qn2c66 1.081 (18.75 us, 1 CTA/SM x 20 tiles)**, Qn1c132 1.071, Qpull 1.020, Qn2c100 0.821, Qn4c66 0.854 |
| sliding d1 (n16/p 10.98) | 1.003 | 0.983 | Qn8 0.983, Qn12 0.945, pn8 (push n8, no PIPE) 1.000 |
| sliding d16 (n6/p 13.95) | 1.012 | 0.976 | Qn4 0.962, Qn5 0.946, Qn8 0.977 |
| sliding d32 (n7/p 17.89) | 1.002 | 1.004 | Qn6 1.011, Qn4 0.771, Qn5 0.738 |
| nearby: sliding d8 / d2 / full d2 (C1) | | 0.982 / 0.997 / - | **d2 PIPE+push 1.041**; **full d2: SL PIPE n2c132 1.096, n2c66 1.053 vs C1** |
Reading: PIPE at the routes' own configs does not help (stamps: tile ends unchanged) -> the binder is each warp's serial tile
compute (~0.8-1.0 us per 32-key f16 tile), not the last landing. PIPE pays only where a CTA's tiles land over a long window:
full d1 with ONE CTA per SM (n2/c66, 20 tiles per CTA) -> x1.081, which without PIPE lost (R12-1 n2c96 0.81, n4c66 0.83).
### Check F-b12 (exact file cand_r12_frozen_b.py, md5 8b7445a0 = `python3 r12/mk_r12frozen.py cand_r11_frozen_b.py <out> --push-b1 --pipe "f1=2,0,8,66,1,1"`)
Diff vs F-a12: _SL_CU := sl12(_SL_CU) (md5 75779214 = the source SASS-checked and lab-measured); host glue: _sl_geom pipe
element (+8 x (maxt + 1) B smem; returns push | pipe << 1 for sl_launch), _run_sl / _sl_usable pass it, _fmt "/q";
_TABLE_R12A = the F-a12 table (fallback in _choice if a PIPE geometry cannot be scheduled); ONE route change: full decode B1
-> ('sl', (2, 0, 8, 66, 1, 1)) = 132 CTAs (66 clusters of 2) x ~20 tiles, 162 KB smem, PIPE + push. Local gate
(r12/gate_r12b.sh): ALL OK -- harness 32 / 24 / 22, stress 360 replays 0 bad (full B1 80K / 100K edges on the PIPE route),
push-route sanitizers 0 + positive control, PIPE routes memcheck 0 / synccheck 0 / racecheck (async off) 0, sim_prepare
worst 250.2 s.
**F-b12 RESULT e36e678389fc48cf (13:14-13:22 UTC): cand_r12_frozen_b.py = 2.1505x [2.118, 2.186], 16/16, content_hash MATCH
-> ACCEPTED, BEST CHECK (board r11_b 6a40ca41 2.128).** Judge us: **full d1 17.03** (F-a12 17.90; profile sl_kernel<false, 8,
0, true> 10.0 us + sl_merge 2.4), sliding d1 6.84, d16 9.40 / 94.80, d32 13.21 / 184.90, sliding v1 9.94, full v1 17.63, v16
15.22 / 108.18, v32 18.06 / 196.36. Builds m1 49.5 s (slow node) / m2 39.4 s. NOT submitted.
### r13 SW: swap-AB decode tile (r12/mk_sl13.py over the PIPE source) -- NOT yet judged
Why: the decode binder is each warp's serial 32-key tile (371 SASS instr in the base loop), and the base m16n8k16 holds the
kv head's 8 q heads TWICE (rows g and g + 8). SW computes S^T = K Q^T (M = 16 keys, N = 8 heads, K = 16 dims, the base's
permuted-dim trick): QK 8 HMMA from the same 4 ldmatrix.x4 (base 16), softmax over keys = over g (xor 4 / 8 / 16), 8 ex2
(base 16), P^T by movmatrix.trans of the packed C fragment (= the PV B fragment: head g, keys 2t / 2t+1), PV O^T += V^T P^T
with V^T rows = dims 4g + dm / 32 + 4g + dm from 8 lds32 + 8 prmt per 16-key step -> 8 HMMA (base 16); the partial lands
in the base's decode scratch rows (merge / push / PIPE / epilogue unchanged). Template flag (push bit 2); sm_90a: all 5
existing sl_kernel instantiations + sl_merge IDENTICAL SASS to F-b12's; SW 98 regs, SW+PIPE 80, 0 spills; tile loop 252
instr (base 371): HMMA 16 (32), MUFU 10 (18), FMUL 20 (36); F2FP 68 (72) = the e4m3 -> f16 conversions are now the largest
group. Local (r12/test_sw_local.py, 26 cases): ALL PASS, error = the base kernel's on every case, graph replays 0 bad;
memcheck 0, synccheck 0, racecheck 0 (async off and sync-load builds).

### r12 PW: PDL pre-kernel -> WV9 (r12/mk_wv9pw.py) -- NOT yet judged
Why (R12-1 node split): on the WV9 verify routes the Triton pre-kernel is its own serialized node (sliding v16 2.6 us,
v32 2.3, full v1 0.6 over a fill node); WV9's seq -> page-table -> K/V chain does not depend on it, only the q tile and the
new cache rows do. PW = WV9 VAR bit 16384: the loader warps issue their two page-table lookahead loads (inputs), then
griddepcontrol.wait, then the q tile and every K/V cp.async (the kernel's only reads of pre-kernel outputs; asm volatile
after the asm volatile wait); host: PW configs launch through cudaLaunchKernelEx with programmatic stream serialization.
_pre_kernel_rb = _pre_kernel_r with TOK tokens per program ([TOK, 32, 64] tile, the same per-element math) and
tl.extra.cuda.gdc_launch_dependents() at its start, so few programs (WV9 holds whole SMs: a WV9 CTA cannot share an SM
with a pre CTA) leave most SMs to WV9 at once. sm_90a: the 3 existing WV9 configs + wv_merge IDENTICAL SASS; PW configs
31232 / 31520 / 21248 = 168 regs, 0 spills, ONE ACQBULK, every LDGSTS after it (only 3-6 input LDG before it).
Local: _pre_kernel_rb BITWISE = _pre_kernel_r (q8 + both caches) on 5 shapes x TOK 8 / 32 (sliding RoPE, full, pages
1 / 16 / 64, kv 1/64, q_len 5 / 7 / 8); WV9 PW (emulation) 6 routes x TOK 8 / 32 (BN64 static + merge_t, BN64 s132 +
wv_merge, TU + merge_tu, SYNC) PASS eager + 3 graph replays each. Triton TOK 32 (32 warps -> 64 regs) spills 254 and
TOK 16 62 -> only TOK 8 (16 warps, 118 regs, 8 spills = the original's) and TOK 4 are measured.
### Check R12-3 (lab, r12/cand_r12_lab4.py md5 367bb254 = cand_r12_frozen_b.py + lab 4, r12/mk_r12lab4.py) -- READY, NOT LAUNCHED
(today's 4 checks are used; launch as the first attention check of 2026-10-28: `okc check r12/cand_r12_lab4.py --no-wait
--json`). One extra build (SL13 SW + PIPE source, its SL_PROF copy with FINE epilogue stamps 12-14, WV9 PW x 3).
Shapes in value order (a prepare-time cut drops the last): sd1 (ctl / SW / SWn8 / SWQn8 / SWn12 + SW PROF + base PROF with
the fine stamps), sv16 (RB8 = blocked pre only / PW8 / PW4), fd1 (ctl / SWQ / SWQn1c132 / SWQn2c132 / SWn2c132 /
SWQn2c44 + PROF), sv32 (RB8 / PW8 / PW4), sd16 / sd32 (ctl / SW / SWQ / 2 cluster sizes + PROF), fv1 (RB8 / PW8), fv16
(RB8 / PW8 / PW4), fv32 (PW8 / PW4), nearby sd2 / fd2. Reference: E4M3 q for WV9 routes, bf16 q for SL routes.
Local dry run (sm_120, 4-6 reps): every variant runs, 0 bad replays, PW bitwise = route, fine stamps print.
Hypotheses: (1) SW x1.03-1.06 at sd1, x1.05-1.10 at sd16 / sd32, x1.08-1.15 at fd1 (n2/c66/p/q); (2) PW: sv16 / sv32
x1.06-1.15 (-1 to -2.5 us: the pre node overlapped), fv1 / fv16 / fv32 x1.01-1.04; RB8 alone ~1.00 (it only changes the
program count); (3) the fine stamps split the sd1 epilogue (1.2 us) into max loop / weighted sum / norm / gate+store;
(4) 0 bad replays; ctl 1.000 +- 0.01. Decides F-c12 = F-b12 + every SW / PW entry >= 1.03 paired on its scored shape
(`r12/mk_r12frozen.py cand_r11_frozen_b.py <out> --push-b1 --pipe "<entries>" --sw --pw "<var>=<tok>"`; update
_BUILD_EST m2 by the added PW instantiations and rerun r10/sim_prepare.py; gate = r12/gate_r12b.sh + WV9 PW sanitizers
(r11/san_wv9.py normal / syncload on the PW routes) + r12/test_sw_local.py + r12/test_prerb_local.py).
**Pre-validated (14:14 UTC): speculative F-c12 = r12/spec_c12.py (md5 c03b5c73; `mk_r12frozen.py ... --push-b1 --pipe
"f1=2,0,8,66,1,1,1;s1=16,0,8,1,1,0,1;s16=6,0,8,1,1,0,1;s32=7,0,8,1,1,0,1" --sw --pw "14848=8;15136=8;4864=8"`: SW on
every SL decode route, PW on every WV9 family) passes r12/gate_r12c.sh (DSW=6 DPW=9): harness 32 / 24 / 22, stress 18 x 10 0
bad, SL push / PIPE / SW sanitizers 0 + positive control 1 hazard, WV9 PW memcheck 0 / synccheck 0 / racecheck 0 (normal,
async off) / 0 (sync-load), sim_prepare (+6 s M1 / SL, +9 s M2 / WV9) worst 256.6 s; a route probe confirms the PW configs
(31232 / 31520 after _pre_rb TOK 8) and the SW configs (/w) run. So after R12-3 only the table / --pw entries change.
**Pre-validated (14:34 UTC), everything at once: r12/spec_c12b.py (md5 23b204e2; `--push-b1 --pipe
"f1=2,0,8,66,1,1,1,1;s1=16,0,8,1,1,0,1,1;s16=6,0,8,1,1,0,1,1;s32=7,0,8,1,1,0,1,1" --sw --unr --pw "14848=8;15136=8;4864=8"
--wvmt 33`): r12/gate_r12c.sh (DSW=12 DPW=15) ALL OK (harness 32 / 24 / 22, stress 0 bad, SL / PIPE / SW / UNR and WV9 PW
sanitizers 0, positive control fires, sim_prepare worst 257.5 s with _BUILD_EST m1 61 / sl 52 / m2 55 / wv9 55); sliding
v1 route = ('wv', (33, 11)) -> wv_kernel then merge_tw<40> (probe), memcheck / synccheck / racecheck 0 on wv_kernel +
merge_tw. The generator still reproduces F-a12 / F-b12 byte-identically; tomorrow's F-c12 = the same command with only the
R12-3 / R12-4 winners.

### Lab 5: sliding verify B1 merge / split count (r12/cand_r12_lab5.py md5 33b8d6b8, r12/mk_r12lab5.py; its tail is part of R12-4 = lab 6)
= backlog A4 (both mechanisms: Grok's split count 33 / 17 / 9 and DeepSeek's merge_t past 16 splits). Lab module: the r4 WV
source (namespace wvx; kernels unchanged; host: variant bit 8 = skip wv_merge, kernel dispatch on variant & 3) + a copy of
r10 merge_t (namespace wv9t2) with __launch_bounds__(256, 1) and MAXP 40 / 64 (17..64 split loads per lane stay in registers;
the board's merge_t keeps (256, 2) and MAXP <= 16). Variants vs the route (wv s33 /d/f + wv_merge): ctl, MT33 / MT24 / MT17 /
MT16 / MT9 (split count + warp-per-row merge), s17 / s9 (split count with wv_merge); nearby ctx 3K and B2. Local dry run
(sm_120 emulation): all variants run, 0 bad replays on sliding v1 (the B2 "b4" = the E4M3 reference vs its SL route).
Hypothesis: MT33 x1.04-1.10 (wv_merge's per-row CTA + smem reduction -> one warp per row; sliding v1 = 1.10 % / us), a
smaller split count trades merge for a longer per-CTA chain (expect s17 ~1.00, s9 < 1). Decides the sliding v1 route of
F-c12 (needs the wvx host bit + merge_t40 in the frozen M1 / M2 builds; the existing kernels stay SASS-identical).
Backlog 2026-10-27 (dev/research/ideas/BACKLOG_2026-10-27.md) mapping: A4 -> this lab; A5 -> H200 agenda 1; A7 -> PW in
R12-3 (FUSE into WV9 needs NLD 1, which starves the ring: PDL instead); A8 -> R12-2 (PIPE alone no gain at the routes'
configs) + SW+PIPE in R12-3; A9 -> R12-3 fd1 variants + H200 agenda 3; A6 (row split) NOT pursued: 16 CTAs x a full
2,048-key window per kv head = 256 KB per CTA (> smem, ~2 us at per-SM L2 rates) and 8 sequential tiles per warp (~0.8 us
each) -- agrees with DeepSeek's drop; A10 settled by R11's SASS count (loader 528 -> 432 instr per tile with LD; R11-3: the
ring, not its address math, binds); A11 (C1 at fd16 / fd32) out of this round's small-batch scope.
### r13 UNR: unrolled final merge (r12/mk_sl14.py over the SW source) + Check R12-4 = r12/cand_r12_lab6.py -- READY, NOT LAUNCHED
UNR (template flag, push bit 3, decode): the final cross-CTA merge of a row (NS <= 16 partials) fully unrolled -- 16
unconditional clamped lse loads + 32 float4 loads, weight 0 past NS -- instead of `#pragma unroll 1` groups of 4 (an r3
compactness choice; R12-1: instruction fetch costs ~0.3 us, so compact code buys nothing, while the grouped loop is ~8
dependent LDS / MUFU rounds by 8 threads per row = the ~1.2 us "store" phase of sliding d1). Same accumulation order ->
BITWISE identical outputs (local: d 0 at every shape). sm_90a: every existing kernel (incl. PIPE / SW) IDENTICAL SASS; UNR
128 regs, SW+UNR 96, 0 spills. R12-4 lab file (md5 25ac0ccc) = cand_r12_frozen_b.py + lab 5 tail (sliding v1:
wvx no-merge + merge_t 40 / 64, split counts 33 / 24 / 17 / 16 / 9, nearby ctx 3K / B2) + lab 6 SL tail (sd1 ctl / UNR / SW
/ SWU / SWUn8 / SWUQn8 / UNRn12, fd1 QU / SWQU, sd16 / sd32 UNR / SWU, nearby sd2); one copy of the SL14 source (no PROF
twin, prepare ~215 s). Local dry run: every variant runs, 0 bad replays, UNR bitwise = ctl.
Hypotheses: UNR x1.05-1.12 at sd1 (-0.5 to -0.9 us of the 1.2 us epilogue), ~x1.01-1.03 at sd16 / sd32 (NS 6 / 7: 2 groups
today), ~1.00 at fd1 (in-cluster NS 2); SWU >= max(SW, UNR) and ~their product; SWUn8 may beat SWU at sd1 (half the ranks,
tiles now cheaper). sliding v1: see the lab 5 hypothesis above.
**Plan for 2026-10-28 (<= 4 attention checks; 00:00 UTC reset): (1) R12-3 = r12/cand_r12_lab4.py (SW + PW + fine stamps),
(2) R12-4 = r12/cand_r12_lab6.py (sliding v1 merge / split + UNR), (3) F-c12 = r12/mk_r12frozen.py with every winner
(needs --unr / sliding v1 options added to the generator if those win), gate r12/gate_r12c.sh, exact check, (4) reserve
(H200-session refinements).**

### Decode-layer port (the overall board follows decode_layer): what of r12 should go in next
0. FIRST CHECK the decode layer's SL: problems/decode_layer/cand_o10k_frozen.py carries an OLDER (r3-era) SL source --
   sl_launch(..., nw, pdl) with its own PDL flag (it is launched right after the layer's qkv projection), NO push / ncl > 1
   (SL-full) paths, and sliding-only SL_TABLE entries ((1, 1, 1): (16, 0), (16, 1, 1): (8, 0), (16, 8, 1): (4, 0, 16), ...).
   So every SL item below = port the attention problem's SL source (r11_b / r12: push, ncl > 1, PIPE, SW, UNR as
   assert-checked transforms) into the decode layer AND keep its PDL entry -- not just table lines. Its SL is a fork
   (Params.pdl: the K/V tiles (page table + cache rows below seq, not written by the qkv GEMM) are issued BEFORE
   griddepcontrol.wait, qkv after it; host attr[1] = programmatic serialization), so the cleanest port is the r12 edits
   applied to that fork: UNR (the final-merge loop only) and push (merge section + one mbarrier init / cluster-arrive pair)
   are local; SW = the tile function + the decode scratch write + l reduction; PIPE interacts with its KV-before-wait
   ordering (the per-tile barrier init must precede the KV issue, i.e. before griddepcontrol.wait -- fine, smem only).
   Its full-layer decode B1 route decides whether the SL-full + PIPE item applies at all.
1. SL push merge at sliding decode B1 (F-a12; push = the code attention already runs at d16 / d32): x1.056 paired, bitwise
   identical -> highest-value SL port (sliding d1 runs 46x per load).
2. SL decode PIPE + the full decode B1 route n2/c66/p/q (F-b12): one SL source transform (r12/mk_sl12.py; old kernels
   SASS-identical) + the route; the decode layer's full-attention B1 step gains the same -1.5 us if it routes SL-full there.
3. After R12-3: SW (r12/mk_sl13.py, SL source only) on whatever SL decode routes it wins; PW (r12/mk_wv9pw.py + the blocked
   pre-kernel) only if the decode layer keeps the separate Triton pre-kernel before WV9 (if its layer fuses q prep elsewhere,
   the PDL edge goes there instead).
4. All transforms are exact-replacement generators over the existing sources (assert-checked), so they apply to decode's
   combined build of the same sources.

## ROUND 11 (agent, 2026-10-27 10:20-17:00 UTC): WV9 consumer instruction budget -> softmax reductions
**HANDOFF (12:05 UTC): board = cand_r10_frozen_fp.py 2.049x (d5d57904). BEST FROZEN: cand_r11_frozen_b.py (md5
bdb24acd) = check fd926a5f3cfe44fb 2.1218x [2.090, 2.154], 16/16, content_hash MATCH; local gate ALL OK (12:03 UTC: harness
78/78, 264 judge-like replays, memcheck / synccheck / racecheck 0, sync-load racecheck 0 on every route). Fallback: cand_r11_frozen_a.py (md5 3e2ad1a0) = check fb6a462a 2.1082x (+ R11-3 sample 2.126),
local gate ALL OK. Judge F-b vs board: full v16 107.57 us (120.25, -10.5%), full v32 196.33 (221.25, -11.3%), full v1
17.40 (18.49), sliding v16 15.24 (16.05), sliding v32 17.86 (18.36); decode shapes = board code. NOT submitted (Yannic
decides; needs the Opus + Kimi pre-submit reviews: diff vs board = the WV9 source from r11/mk_wv9src.py (every change
behind new VAR bits; the board's three configs compile to IDENTICAL sm_90a SASS) + _R11_UP / _r11_up in _run_wv9 + the
B33-64 full-verify route in _choice0; F-b - F-a = TM (bit-identical) + B41-64).** Checks used today: 5 of 6 (R11-1,
R11-2, F-a, R11-3, F-b). What changed: TS row sum on the tensor core (PV n72 with a ones row), DS descriptors from
16-byte units, TR transposer index math hoisted (the transposer was binding: +6-7% alone), LD 32-bit loader offsets, TM
tree max, full verify B33-64 on WV9 static SYNC (x1.30-1.72 vs h128). Measured and rejected: vote-based deferred
rescale / lazy max (DR / LZ / LZW: 2-3% slower: the consumer is latency-bound, the vote serialized max and exp),
double-buffered P (ptxas serializes all wgmma: register pressure). Next binder: the load ring (consumers idle -> only
9-12% faster); then the consumer proxy fence (1.0-1.4%) and the merge_tu tail (~5 us exposed at full v16).
### R11 instruction budget (from the rental ncu of WV9 <128,4,2,1,32> full v16: h200/results/rental_mirror/20261027_083818/exp/attention.nx.r9.ncu_full_wv9_fB16/*.sass.csv; parsers r11/parse_sass.py, cls.py, stalls*.py)
Kernel 113.6 us, 196K cycles @1.71 GHz, ~75 tiles per CTA -> ~2,600 cycles per 128-key tile. Consumer main loop =
442 SASS instr per warp per tile (exec count 79,176 = 8 warps x 132 CTAs x 75; the causal-mask path is a separate
branch, only on edge tiles). Per consumer warp per tile:
| group | SASS | instr |
|---|---|---|
| exp argument | FFMA s*sc + (8 - m) (scales already folded into the one FFMA) | 64 |
| exp | MUFU.EX2 (64 P + 2 alpha) | 66 |
| P pack | F2FP.SATFINITE.E4M3.F32.PACK_AB_MERGE_C (already direct FP32 pair -> e4m3x2, merge into the A reg: no PRMT/LOP) | 32 |
| row max | FMNMX 70 (62 data, 2 redundant "max with -INF" inits, 4 after shuffles, 2 with m_old), linear 16-deep chain per row | 70 |
| row max shuffles | SHFL.BFLY | 4 |
| max bookkeeping | FMUL mx*sc 2, FSETP/FSEL (-inf guard) 4, FADD (8-mu, m-mu) 4, MOV 3 | 13 |
| row sum | FADD 64 (incl. 2 "RZ + x" inits) + FFMA l = l*al + ls 2 | 66 |
| O rescale | FMUL every tile (also when no row max moved) | 32 |
| wgmma | QGMMA 2 QK + 4 PV, WARPGROUP.ARRIVE 2, DEPBAR 2 | 10 |
| descriptors | R2UR 16, LOP3/SHF/VIADD/MOV (desc_sw128 per wgmma: & 0x3FFFF, >> 4, OR) | ~45 |
| stage / phase | signed (kf0 + k) % ST and / ST, twice (wait_full, release) | ~20 |
| barriers | TRYWAIT+BRA, fence.proxy.async (4 dummy LDS + MEMBAR.ALL.CTA + FENCE.VIEW.ASYNC), SYNCS.ARRIVE | 9 |
| mask test + loop | VIADD/IMAD/ISETP/BRA/UIADD3 | ~9 |
Where the consumer time goes (6,668 stall samples in the loop): MUFU 29% (wait 37 / mio 29 / not_selected 19),
FMNMX 17% (math 18 = ALU throttle, short_sb 14 = shuffle results), FADD 10%, FFMA 7%, F2FP 6% (math 27), DEPBAR 4%,
QGMMA issue ~10% (uncategorized), barrier waits for full ~2%. **ptxas hoists wgmma.wait_group 0 (PV k-1) and the
release to the start of the softmax** (SASS 1348 vs source order): the intended OVL softmax(k) / PV(k-1) overlap does
not exist in the binary (consistent with SYNC ~= OVL on the judge).
Pipes (SM, % of peak active): XU 43 (= 8 warps x 66 MUFU x 75 tiles at 0.5/clk), ALU 48, FMA 23, LSU 19, tensor ~21,
issue 57. No pipe is saturated: both consumer WGs run the same phase at the same time (same full barrier, shared
tensor core), so the MUFU-bound exp phase (2 warps x 64 x 8 = ~1,024 cycles per SMSP) and the MUFU-idle phases
(QK wait ~440, max chain + shuffles, rescale) add up instead of overlapping.
Other roles (same report): transposer 77 instr per 1 KB unit x 8 units = 616 per tile per warp, only 32 of them
LDS/PRMT/STS (45 index/XOR/add); loader 522 per tile per warp (32 LDGSTS + ~490 64-bit address math); r9 PROF:
transposer work ~2,014 + wait ~393, loader issue ~1,613 + wait ~523, consumers ~2,540 cycles per tile -> after a
consumer cut of > ~20% the transposer binds.
Ideas checked against the SASS: "cvt.rn.satfinite e4m3x2 from FP32 pairs" and "scales folded into the exp2 argument"
are ALREADY what the binary does; ex2.approx.f16x2 / bf16x2 on sm_90a = 2 x MUFU.EX2.F16 + PRMT (local cuobjdump):
no packed MUFU, so FP16x2 exponentials cannot halve the XU work (only add conversions).
Reductions designed (per warp per tile; numerics within the rules: E4M3 q bytes unchanged, P E4M3, every key):
- DR (exact deferred rescale): skip O/l rescale + the 2 alpha ex2 + the max shuffles when no thread's tile max
  exceeds its row's running max (vote.any): bit-identical to the board; saves ~40 when it fires (often only after
  ~20-40 tiles for 16 rows/warp).
- LZ (lazy max, FA4-style threshold): keep the reference max m while every score of the tile is within tau = 0.75
  log2 units above it (P <= 2^8.75 = 430 < 448 E4M3 max, no saturation); when exceeded, exact max + delta = 0.5
  headroom (P <= 2^7.5 in that tile) and the usual rescale. Saves ~4 SHFL + ~10 bookkeeping + 32 FMUL + 2 MUFU per fast
  tile and cuts the max -> exp latency (tree max, no shuffles on the fast path).
- TS (row sum on the tensor core): PV as m64n72k32 with a constant ones row (n = 64) + 7 zero rows appended to each
  V^T head block; l = O[:, 64] (sum of the E4M3 P actually multiplied, rescaled with O). Saves 64 FADD + 2 FFMA
  (+4 FMUL on rescale tiles), costs +12.5% PV tensor time (~+16 of ~512 tensor cycles per tile) and 1 KB smem per
  head-stage.
- DS (descriptor/stage arithmetic): unsigned stage math, descriptors from a pre-shifted (addr >> 4) base + constant
  (bit-identical descriptors for smem addr < 2^18): ~-25.
- Tree max / tree row sum: same count, shorter chains.
**Budget after R11 (local sm_90a SASS, per warp per 128-key tile, TU full verify): consumer 441 -> 346 (F-a) / 344 (F-b
+TM): FADD row sum 66 -> 0 (TS), descriptor + stage math ~65 -> ~25 (DS: uniform datapath), rest unchanged (FMNMX 70,
MUFU 66, FFMA 64, F2FP 32, FMUL 36 = rescale incl. the l column); transposer 616 -> 345 (TR: 64 LDS + 128 PRMT + 64 STS
+ 56 LOP3 + ~33 other); loader 528 -> 432 (LD). Judge kernel time full v16 115.4 -> 104.2 us, full v32 ~206 -> 194.8.**
Local sm_90a SASS (nvcc 13.4, r11/sass_cfgs.py; the board TU config gives 441 here = ncu's 442): common path per
warp per tile, BN128 TU: board 441 | DR / LZ 404 | TS 377 | DS 410 | LZ+TS 339 | LZ+TS+DS 288 (-35%); BN64 static
(full v1 / sliding verify): board 273 | LZ 223 | LZ+TS+DS 174 (-36%). 168 regs, 0 spills, no local memory, all
variants. The board configs compile to IDENTICAL SASS from the r11 source (every change behind `if constexpr`).
Local emulation (r11/test_local.py, 10 shapes incl. TU mixed / page 16 / kv 1/64, BN64 static + mt, BN128 SYNC with
the 9 KB TS head blocks, eager + graph replays, fresh inputs): ALL OK. DR, DS, DR+DS bit-identical to the board
(maxdiff 0); TS err = board's (diff ~2e-3 bf16 ulps: l is now the sum of the E4M3 P actually multiplied); LZ with a
0.5 headroom had ~+40% error (0.010 vs 0.007: the re-anchored top key was 2^7.5, not exact) -> DELTA = 1.0 (integer:
the top key of a slow tile is an exact power of two again).
### Check R11-1 (lab, r11/cand_r11_lab1.py = board + import-time lab; r11 module = r11/wv9_r11_lab.cu, 16 configs)
Hypotheses (paired, judge-like, every replay reference-checked + bitwise diff vs the board output):
(1) the consumer cuts pay at the TU shapes: LZ+TS+DS (-35% consumer instr) >= 1.06x vs board at full v16 / v32;
(2) TS alone >= 1.02x (64 FADD off the FMA pipe and the issue slots); DS alone >= 1.01x; DR <= LZ (DR's slow tiles
are ~55% at 16 rows/warp vs LZ's ~25%); (3) BN64 (full v1, sliding v16 / v32): LZ+TS+DS >= 1.03x (shorter tiles, more
latency-bound); (4) ctl (same config in the lab module) = 1.000 +- 0.005 and diff 0; 0 bad replays everywhere.
Refute / kill: any bad replay or nonzero ctl / DR / DS diff -> that variant is out; all variants < 1.01x at full
v16 / v32 -> the consumer is not the binder any more (transposer / loader next, per the role balance).
Decides: R11 freeze = the best variant per route (TU, BN64) if >= 1.02x on both scored shapes of that route.
Local before launch: r11/test_local.py ALL OK twice (all 11 variants; then LZ family again with DELTA 1.0: LZ err now ~= board on full shapes, +10-15% on sliding). **Check R11-1 launched 10:53 UTC: job 9e77d0a378214f4b (r11/cand_r11_lab1.py md5 cd8e4c04).**
**R11-1 RESULT 9e77d0a378214f4b (10:53-11:03 UTC): passed 16/16, 2.0414x [2.011, 2.072] (board code; noise), lab OK, 0
bad replays in ~2,000 checked, r11 module 43.0 s (16 configs), lab 57.5 s** (log r11/R11-1.log). Paired ratio board /
variant (> 1 = faster), median us:
| shape | board | ctl | DR | LZ | LZW | TS | DS | LZ+TS | LZ+TS+DS | LZW+TS+DS | DR+TS | DR+TS+DS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| full v16 (TU) | 122.66 | 1.000 | 0.967 | 0.974 | 0.979 | **1.021** | **1.021** | 1.002 | 1.022 | 1.026 | 0.992 | 1.012 |
| full v32 (TU) | 220.80 | 1.001 | 0.969 | 0.977 | 0.978 | **1.023** | **1.026** | 1.007 | 1.029 | 1.034 | 0.999 | 1.018 |
BN64 (LZ / LZ+TS+DS / LZW+TS+DS / DR+TS+DS): full v1 0.972 / 0.990 / 0.982 / 0.985 (ctl 0.990); sliding v16 0.975 / 0.992
/ 0.984 / 0.978; sliding v32 0.973 / 0.988 / 0.990 / 0.993. Nearby TU: fB8 mixed 1.001 / 1.001 / 1.012 (DR+TS+DS);
fB16 p16 kv1/64 1.019 / 1.025 / 1.015; fB24 q5 1.032 / 1.038 / 1.025; BN64 sB24 p64 kv 0.981 / 0.993 / 0.994, fB1 300K
1.001 / 1.005 / 0.986. Errors vs FP32 (E4M3 q): board 0.0088 / 0.0114 at v16 / v32 = TS, DS, DR (DR, DS, ctl bitwise
0); LZ 0.0124 / 0.0151, LZW 0.0142 / 0.0162 (+40%).
Reading: (1) REFUTED for the vote-based max cuts: DR and LZ remove ~37 instructions per warp-tile but run 2.1-3.3%
SLOWER: the warp vote makes both rows' max trees + the vote a barrier before ANY exp, while the board's code (SASS)
interleaves row 1's max with row 0's MUFU stream -> the consumer is latency-bound, not issue-bound: an instruction
only pays if it sits on the QK -> max -> exp -> pack -> PV chain. (2) TS (+2.1 / +2.3%) and DS (+2.1 / +2.6%) pay at
the TU shapes; LZ+TS+DS ~= TS x DS x LZ (1.021 x 1.023 x 0.975 = 1.018), so TS+DS alone should give ~+4.5%. (3) BN64
(few tiles per CTA): nothing pays; TS's ones-row init (6 stages) costs at kernel start. (4) ctl 1.000 / 1.001 / bitwise
0: the separate module has no build noise.
Next (R11-2): TS+DS directly, + TR (transposer index math hoisted: 616 -> 345 instr per warp-tile, bit-identical) and
LD (loader 32-bit row offsets: 528 -> 432, bit-identical) at TU; DS / TR / LD alone at BN64; full verify B36 / B40 on
WV9 static SYNC s3 + merge_t vs the board's h128 (rental: +16% at B40 with wv_merge).
### Check R11-2 (lab, r11/cand_r11_lab2.py = board + lab 2; module r11/wv9_r11_lab2.cu, 16 configs, 0 spills)
New bits (bit-identical, local emulation diff 0): TR 2048 (transposer per-unit index math hoisted: (A ^ c) + V =
(A + V) ^ c for V % 128 == 0 and c < 128, units unrolled: 616 -> 345 instr per warp-tile at BN128, 336 -> 213 at BN64),
LD 4096 (loader 32-bit row byte offsets, one per row for K and V; host guard caches < 2^31 B: 528 -> 432); config ids
now 64-bit (VAR >= 2048). TS+DS common path 346 per warp-tile (board 441).
Hypotheses: (1) TS+DS ~= TS x DS >= 1.04x at full v16 / v32; (2) TR, LD alone ~1.00 (+-1%: not binding while the
consumers bind); on top of TS+DS each adds >= +1% if that role binds once the consumers are faster; DS+TR+LD (all
bit-identical) >= 1.02x; (3) BN64 (full v1, sliding v16 / v32): DS / TR / LD 1.00 +- 0.01; (4) full verify B36 / B40
(nearby, today h128): WV9 static SYNC s3 + merge_t (ctl) >= 1.10x, + TS+DS+LD >= 1.02x more; short / mixed / page 16
/ kv 1/64 TU shapes >= 0.99x (TS init cost at ctx 3K).
Decides the R11 freeze: TU route = the best of {TS+DS, TS+DS+TR, TS+DS+LD, TS+DS+TR+LD} if >= 1.03x on both scored
TU shapes and >= 0.98x on every nearby TU shape; BN64 routes = board unless a bit-identical variant >= 1.02x on all
three; B33-40 full verify -> WV9 static if >= 1.05x at B36 and B40 (else unchanged).
Before launch: TR addresses verified equal to the board's on CPU for every lane / warp / unit / stage / layout (r11 /tmp/r11/tr_addr_check.py logic: 0 mismatches); LD offsets = row * 128 algebraically (guard < 2^31 B); sm_90a 0 spills; + fB4 (SYNC 32 splits, wv_merge) since a SYNC upgrade also serves B2-4. Local emulation run of the lab-2 configs queued behind other agents' GPU jobs. **Check R11-2 launched 11:08 UTC: job e1d4839b5aee4368 (r11/cand_r11_lab2.py md5 f3bb7c56).**
Local emulation of the lab-2 configs (r11/test_local.py on cand_r11_lab2.py, 13 shapes incl. SYNC s3 + merge_t at B5 / B6 page 64 kv 1/64): ALL OK, 62 cases; DS+TR+LD bit-identical (diff 0) on every shape; TS+DS(+TR+LD) err = board's. Freeze source fix: TR's precompute behind `if constexpr` -> all three board configs IDENTICAL sm_90a SASS again (the lab-2 module had 8 instr of producer-side drift in the BN64 board config; ctl measures it).
**R11-2 RESULT e1d4839b5aee4368 (11:08-11:22 UTC): passed 16/16, 2.0650x [board code], lab OK, 0 bad replays, module
43.8 s, lab 61.9 s** (log r11/R11-2.log). Paired ratio board / variant:
| shape | board us | ctl | TS+DS | TR | LD | TS+DS+TR | TS+DS+LD | TS+DS+TR+LD | DS+TR+LD (bit-identical) |
|---|---|---|---|---|---|---|---|---|---|
| full v16 (TU) | 122.98 | 1.000 | 1.055 | **1.060** | 1.008 | 1.100 | 1.051 | **1.107** (111.04) | 1.086 |
| full v32 (TU) | 220.93 | 1.000 | 1.061 | **1.067** | 1.007 | 1.106 | 1.058 | **1.116** (198.37) | 1.099 |
| fB24 q5 / fB16 p16 kv / fB8 mixed / fB6 c3K | - | ~1.00 | 1.062 / 1.048 / 1.030 / 1.006 | | | | | 1.115 / 1.099 / 1.057 / 1.014 | 1.100 / 1.082 / 1.058 / 1.021 |
BN64 (DS / TR / LD / DS+TR+LD): full v1 1.010 / 1.025 / 1.004 / **1.033**; sliding v16 1.006 / 1.010 / 1.000 / 1.018;
sliding v32 1.014 / 1.013 / 0.999 / 1.011; sB24 p64 kv DS+TR+LD 1.007 (ctl 0.993-1.006). SYNC: fB4 (32 splits) DS+LD
1.033, TS+DS+LD 1.045. **Full verify B33-40 on WV9 static SYNC s3 + merge_t vs the board's h128: B40 c50K x1.299, B36
c80K x1.719 (h128 506 us), B40 c80K x1.296; + TS+DS+LD x1.313 / 1.737 / 1.311.** Errors: TS variants = board
(0.0088 / 0.0114), bit-identical variants diff 0.
Reading: (1) TS+DS x1.055 / 1.061 ~= TS x DS (confirmed); (2) **the transposer binds next: TR alone +6.0 / +6.7%**, and
on top of TS+DS it adds +4.3 / +4.2% (TS+DS+TR 1.100 / 1.106); LD +0.7-0.8% alone, +0.6-0.9% on top; (3) BN64 gains are
small but positive on 4/4 shapes with the bit-identical DS+TR+LD; (4) WV9 beats h128 by 1.3-1.7x at B36 / B40.
**Freeze (R11 F-a): TU -> TS+DS+TR+LD (VAR 6944), BN64 -> DS+TR+LD (6656; rule said >= 1.02 on all three BN64 shapes:
sliding v32 1.011 misses, taken anyway as bit-identical and positive on 4/4), SYNC -> TS+DS+LD (4864; B2-4 + new
B33-40), full verify B33-40 -> WV9 static SYNC 132 // B splits + merge_t.** Expected judge: full v16 120.3 -> ~109,
full v32 221 -> ~198, full v1 -> -0.5 us, sliding v16 / v32 -0.2 us -> ~2.10-2.12x.
### Check F-a (exact file cand_r11_frozen_a.py, md5 3e2ad1a0 = `python3 r11/mk_r11frozen.py cand_r10_frozen_fp.py <out> "128,4,2,1,32=6944;64,6,2,1,0=6656;128,4,2,0,0=4864" --wide40`)
Pre-check: sm_90a SASS of the file's WV9 source: the 3 board configs + wv_merge IDENTICAL to the board's (so any
fallback is the board's code); the 3 upgrades 0 spills / no local memory (TU common path 441 -> 346 per consumer
warp-tile, transposer 616 -> 345); wv_merge loads only the gate row / v_scale before ACQBULK (unchanged); _MT_CU
byte-identical; the main kernel's PDL trigger unchanged. r10/sim_prepare.py worst 250.2 s (= board; one more
instantiation in M2 ~+2 s). Local gate (r11/gate_r11.sh) queued: the GPU is held by another session's
cross-session lock (vLLM TTS trial since 11:04 UTC) -> launched the check in parallel; a gate failure blocks the
submit recommendation.
Hypothesis: 16/16, hash MATCH, "[r11] WV9 upgrades: ... ok" x3, both "built as one module"; full v16 120.3 -> 108-111
us, full v32 221 -> 196-200, full v1 18.5 -> ~18.0, sliding v16 / v32 within -0.5 us of the board, decode shapes =
board -> 2.09-2.13x (board check samples 2.04-2.10). Refute: any test failing, MISSING upgrade, full v16 / v32 not
>= 6% faster than this morning's board run (d5d57904: 120.25 / 221.25).
**Check F-a launched 11:19 UTC: job fb6a462aa5a0408a.**
**F-a RESULT fb6a462aa5a0408a (11:19-11:31 UTC): cand_r11_frozen_a.py = 2.1082x [2.077, 2.151], 16/16, content_hash
MATCH (dev/okc_hash.py), "[r11] WV9 upgrades: ... 6944 ok; ... 6656 ok; ... 4864 ok", builds m1 48.3 s / m2 39.1 s ->
ACCEPTED (board d5d57904 2.0485 / 14b598ee 2.0681 on the same code: +2-3%).** Judge us (F-a vs board d5d57904): full
v16 **108.36** (120.25, -9.9%; wv9_kernel 104.2 vs 115.4), full v32 **197.61** (221.25, -10.7%; 194.8 vs ~206), full
v1 17.84 (18.49), sliding v16 15.38 (16.05), sliding v32 18.07 (18.36); decode shapes = board code (draw: sliding d1
7.42 / 7.02, full d1 17.50 / 17.77, d16 9.97 / 9.73 + 94.46 / 94.77, d32 13.88 / 13.92 + 184.20 / 184.69); sliding v1
9.87 (10.47, board code). merge_tu now 11.2 / 10.2 us at full v16 / v32 (PDL-overlapped: GPU busy 111.2 / 200.1).
Local gate of F-a (r11/gate_r11.sh, logs r11/gate/, done 11:26 UTC; sm_120 emulation build): harness tests 32/32
(16 eager + 16 graph), scored 24/24, nearby 22/22, "[r11] ... ok" x3; judge-like stress (o12/attn_stress.py: graph
captured once, fresh input + L2 flush + reference check per replay) 18 shapes x 12 = 216 replays ALL OK (TU B5 c3K /
B8 c500 mixed edges / B12 p16 mixed / B24 p64 q5 kv 1/64 / B16 kv 1/64 / B32 c96K edges / B32 c3K mixed, SYNC B33 q7 /
B36 / B40 c3K p64 kv 1/64 / B40 c50K, BN64 B1 / sliding B16 / B32, SYNC B2 / B4); compute-sanitizer on the r11 configs
(TU 6944, SYNC 4864 at B36 s3 + merge_t, BN64 6656; + merges): memcheck 0 errors, synccheck 0, racecheck (memcpy-async
off) 0 hazards; sync-load build racecheck 0 hazards -- but that run reached only the BN64 route (the swapped module
turns _mt_ok off, so B5-32 / B33-40 fell back to C1): rerun with the routes forced onto the sync-load module queued
(r11/gate/cand_r11_frozen_a_san_race_sync2.log) -> DONE: sync-load racecheck 0 hazards with every F-a route forced
onto the sync-load module (TU 6944 B16 c3K / B6 p16 mixed kv 1/64, SYNC 4864 B36 s3 + B3 s42, BN64 6656 full B1 +
sliding B16), all PASS. Prepare: r10/sim_prepare.py worst 250.2 s. sm_90a SASS: board
configs + wv_merge identical, merge loads only inputs before ACQBULK (see F-a pre-check).
### Check R11-3 (lab, r11/cand_r11_lab3.py = F-a + lab 3; module r11/wv9_r11_lab3.cu, 10 configs, 0 spills)
Questions: who binds after F-a, and the last cheap consumer cut. Variants vs F-a's own routes: ctl (= F-a config in the
lab module), TM (tree max per row, bit-identical: 16-long FMNMX chain -> depth 5), NOFC (no consumer fence.proxy.async
after the full wait; DIAGNOSTIC of its cost, not shippable without a proof), diagLO (ring only) and diagLVT (ring +
transposer; consumers only wait / release: wrong results by design, not checked). Also full verify B40 c20K / B48 c50K /
B64 c20K on WV9 static SYNC TS+DS+LD (2-3 splits + merge_t) vs F-a (h128 beyond 40). **Launched 11:28 UTC: job 1433c34d2d5d4d78 (md5 0b3291a2).**
Hypotheses: (1) TM >= 1.005 at full v16 / v32 (latency, not count); (2) diagLVT / F-a time ratio says whether the
producer side binds: diagLVT >= 0.9 x F-a -> transposer / loader bind (next: LDSM-based byte transpose); diagLVT << F-a
-> consumers bind; (3) WV9 static beats h128 at B48 / B64 by >= 5% -> widen the route.
Decides: R11 F-b = F-a + TM if TM >= 1.01 on both TU shapes (bit-identical, so no numerics question), + B41-64 route
if (3).
**R11-3 RESULT 1433c34d2d5d4d78 (11:28-11:42 UTC): passed 16/16, 2.1264x (an F-a sample: kernel_fn = F-a; F-a's two
samples 2.108 / 2.126), lab OK, 0 bad replays, module 40.1 s, lab 50.3 s** (log r11/R11-3.log). Paired vs F-a's routes:
| shape | F-a us | ctl | TM | NOFC (diag) | diagLO (ring only) | diagLVT (ring + transposer) |
|---|---|---|---|---|---|---|
| full v16 | 111.01 | 0.999 | 1.008 | 1.014 | 1.123 (98.9 us) | 1.116 |
| full v32 | 197.82 | 1.000 | 1.008 | 1.010 | 1.097 (180.3 us) | 1.090 |
| full v1 | 22.34 | 1.009 | 1.024 | - | 1.165 | 1.157 |
| sliding v16 / v32 | 19.55 / 22.46 | 0.997 / 0.994 | 1.000 / 0.997 | - | 1.128 / 1.140 | 1.134 / 1.135 |
Full verify on WV9 static SYNC TS+DS+LD (s2 + merge_t) vs F-a's h128: **B48 c50K x1.584 (432 -> 273 us), B64 c20K
x1.365 (170 -> 125 us)**; B40 c20K = F-a's route (1.001).
Reading: (1) TM +0.8% at both TU shapes, +1.5% vs ctl at full v1, 0 at sliding: below the 1.01 bar but bit-identical and
positive on 3/3 full shapes; (2) **the ring now binds**: with the consumers doing nothing (diagLVT) the kernel is only
9-12% faster, and the transposer adds ~nothing on top of the ring (diagLO ~= diagLVT): F-a's full v16 kernel (~104 us)
sits ~10% above its own load path (~94 us = ~3.5 TB/s); remaining consumer headroom <= ~10%, loader / DRAM next; (3) the
consumer-side proxy fence costs 1.0-1.4% (kept: the K tile comes from cp.async completed through an mbarrier, no thread
waits for its own copies, so the consumer fence is the conservative ordering; a TMA or wait_group-based K path with a
producer-side fence would remove it); (4) WV9 also wins 1.37-1.58x at B48 / B64 -> widen the full-verify route to 64.
**F-b = cand_r11_frozen_b.py (md5 bdb24acd) = `python3 r11/mk_r11frozen.py cand_r10_frozen_fp.py <out>
"128,4,2,1,32=15136;64,6,2,1,0=14848;128,4,2,0,0=4864" --wide64`**: F-a + TM on the TU and BN64 configs (bit-identical;
SYNC keeps F-a's 4864, TM unmeasured there) + full verify B41-64 on WV9 static SYNC (2-3 splits + merge_t). sm_90a: the
three board configs, wv_merge and SYNC 4864 IDENTICAL to F-a / board, TM configs 0 spills (common path 344 TU / 255
BN64). NOTE: the generator changed after F-a (TM, docstrings): F-a's checked bytes are the file cand_r11_frozen_a.py
(md5 3e2ad1a0), do not regenerate it. Local gate of F-b queued (r11/gate_r11.sh, + B44 p64 q6 edges / B48 / B64 p16
mixed kv 1/64 / B65 (h128) stress shapes, + B50 SYNC s2 sanitizer shape).
### Check F-b (exact file cand_r11_frozen_b.py, md5 bdb24acd)
Hypothesis: 16/16, hash MATCH, "[r11] ... 15136 ok; ... 14848 ok; ... 4864 ok"; full v16 / v32 ~0.8% under F-a
(108.4 / 197.6 -> ~107.5 / ~196), full v1 ~-0.3 us, everything else = F-a within noise -> 2.10-2.13x (F-a samples
2.108 / 2.126). TM was bitwise identical to F-a on the judge in R11-3 (d 0.0 over 240 replays). Refute: any test
failing, MISSING upgrade, full v16 / v32 slower than F-a's 108.4 / 197.6 by > 2%. Launched before its local gate
finished (GPU queue: 8 jobs of other agents); a gate failure blocks F-b's submit recommendation (F-a stays).
**Check F-b launched 11:38 UTC: job fd926a5f3cfe44fb.**
**F-b RESULT fd926a5f3cfe44fb (11:38-11:50 UTC): cand_r11_frozen_b.py = 2.1218x [2.090, 2.154], 16/16, content_hash
MATCH, "[r11] ... 15136 ok; ... 14848 ok; ... 4864 ok", builds 48.7 / 39.2 s -> ACCEPTED (F-a 2.108 / 2.126 samples).**
Judge us F-b (F-a): full v16 107.57 (108.36; wv9_kernel 101.8 vs 104.2), full v32 196.33 (197.61; 194.2 vs 194.8), full
v1 17.40 (17.84), sliding v16 15.24 (15.38), sliding v32 17.86 (18.07) -- all five WV9 shapes at or under F-a, as TM's
lab +0.3-1.5% said; decode / sliding v1 = board code (draw). F-b = F-a + TM + B41-64 route: recommended over F-a once its
local gate passes (F-a's passed).
**F-b local gate (r11/gate_r11.sh cand_r11_frozen_b.py 12, done 12:03 UTC, logs r11/gate/cand_r11_frozen_b_*): ALL OK** --
harness tests 32/32, scored 24/24, nearby 22/22 ("[r11] ... 15136 ok; 14848 ok; 4864 ok"); judge-like stress 22 shapes
x 12 = 264 replays ALL OK (+ B44 p64 q6 edges, B48 c20K, B64 c3K p16 mixed kv 1/64 on the new route; B65 keeps the old
route); memcheck 0, synccheck 0, racecheck 0 hazards; sync-load racecheck 0 hazards with every F-b route forced onto the
sync-load module (TU 15136, SYNC 4864 at B36 s3 / B3 s42 / B50 s2, BN64 14848 full B1 + sliding B16), all PASS.
**=> F-b is the recommended submit candidate (F-a the fallback).**
**Review pointers (F-b vs board cand_r10_frozen_fp.py; `diff` = 57 hunks, 320 changed lines):**
1. Docstring (r11 paragraph). 2. `_choice0`: full-layer verify 33..64 requests -> ("wv9", (132 // B, (128, 4, 2, 0, 0), "t"))
when `_mt_ok()` (else h128 as before). 3. `_WV9_CU` = `python3 r11/mk_wv9src.py <board _WV9_CU> <out> <cfgs>`; every edit
is in that script as an exact-match replacement: Lay<..., TS> (V^T head blocks 9 KB at BN128, +1 KB at BN64), wg_pv9
(m64n72k32) + emu_pvn<36>, desc_a16, tree_max, TS ones-row init before the role split's __syncthreads (+ fence.proxy.async
by the writers), TR transposer (address identity (A ^ c) + V = (A + V) ^ c for V % 128 == 0, c < 128; CPU-checked:
r11/tr_addr_check.py), LD loader (32-bit offsets), DS stage / descriptor math, TS epilogue (l from O[:, 64], lane t = 0),
DR / LZ code (compiled for no route), 64-bit config ids, WV9_CFGS + 3 upgrade configs. 4. `_R11_UP` / `_r11_up(c, data)`
at the top of `_run_wv9` (LD only if both caches < 2^31 B; falls back to the board config if the upgrade is not
compiled). 5. `[r11] WV9 upgrades` print after `_init()`. Unchanged: merges (_MT_CU byte-identical, wv_merge SASS
identical), pre-kernels, builds / admission, every other route.
**Next round (not done):** (a) the consumer proxy fence after the full wait (NOFC +1.0-1.4%): CUTLASS's
MainloopSm90CpAsyncGmmaWarpSpecialized (cp.async + cpasync_barrier_arrive producer, consumer_wait -> warpgroup_arrive ->
GMMA) has no consumer-side fence.proxy.async; needs a memory-model review before removing ours (our V^T is st.shared +
producer fence, K is cp.async + mbarrier); (b) merge_tu CH 16 at B <= 16 (2 dependent load rounds -> 1; ~1 us at full
v16); (c) the load ring is the binder now (diagLO ~94 us of F-a's ~104 us kernel at full v16 = ~3.5 TB/s on page-1 row
gathers): more ring depth needs smem (TS uses 217.8 KB), or a TMA-gathered K path (also removes (a)); (d) B > 64 full
verify (h128 today; WV9 static 1-2 splits unmeasured).


## ROUND o12 (decode_layer agent, 10-26 ~13:50 UTC): C1 decode-query tail risk in THIS problem -> fixed file r10f
**Result: cand_r10_frozen_fp.py (md5 ac1e5031) = AA-1 14b598ee5af748d9 2.0681x [2.037, 2.099], 16/16, hash MATCH ->
recommended over the board r10e (same score within noise, C1 scored shapes +0.3-0.4% paired, B1 cap tail removed).
Needs the usual Opus + Kimi pre-submit reviews (diff = the C1 source only: decode_layer/o12/c1_qsplit.py
patch_c1_cu_attn + patch_c1_early_attn, + C1_QSPLIT flag + docstring). Residual (not addressed): the verify routes
(WV8 / WV9 / h128 / hyb) and K1 at B1 80K keep E4M3 queries = the reference's E4M3 error, so the same cap tail applies
in principle at small-batch verify shapes (tests show B1 c1M q8 / B2 c100K q8 at ~0.09-0.10 of the 0.15 cap).**
**Question (orchestrator task 5):** does the decode_layer C1 routing edge (E4M3 query noise) give the attention board
cand_r10_frozen_e.py a comparable tail risk against ITS bound? **Answer: yes, at batch-1 (and to a lesser extent B2) full
decode shapes that C1 serves outside the tuned 80K B1 entry; different mechanism.**
- Mechanism: here C1's queries are the reference's own E4M3 bytes (input = the bf16 qkv, both round rms(q) once), so
  C1's error equals the reference's E4M3-query error (o12/attn_margin.py: err/e4m3 ratio p50 1.00, max 1.00-1.15). The
  bound is clamp(2.5 x e4m3 + 0.015, 0.03, 0.15): below the cap C1 sits at <= 0.4 of it, but the cap is fixed, so C1
  fails exactly when the reference's own E4M3 error exceeds 0.15 (an exact E4M3-query kernel fails the same inputs).
- Margin m = err / bound over fresh seeds (board r10e; routes all 'c1'): B4 c3K test m max 0.730 (1,000); B2 c9K kv1/64
  test 0.855 (20,000); B2 c9K 0.912 (20,000); B2 c2K 0.931 (20,000); B3 c500 0.789 (10,000); B32 c2K 0.599; B4 c80K
  mixed soft / coherent tests 0.564 / 0.446; scored d16f / d32f (coherent) 0.358; **B1 c3K 1.019: 1 FAIL / 20,000; B1
  c500 page 1 1.026: 3 FAIL / 20,000** (row margins <= 0.23 everywhere). Nearby B1 full-decode reruns of 60
  replays would fail ~0.3-1% of the time.
- Fix (same as decode_layer o10g, o12/c1_qsplit.patch_c1_cu_attn): C1 decode q as a hi/lo E4M3 pair in the
  block-diagonal A rows. **cand_r10_frozen_f.py (md5 1f8c9d6e) = `python3 o12/make_r10f.py cand_r10_frozen_e.py <out>`**
  (+ `--early` = cand_r10_frozen_fp.py, md5 ac1e5031: cp.async prologue before the query prep). Same seeds: B1 c500
  m max 1.026 -> 0.078, fails 3 -> 0 / 20,000; B1 c3K 1.019 -> 0.069, 1 -> 0; B2 c2K 0.931 -> 0.073; C1 error ~0.07 x
  the reference's E4M3 error. Local: harness tests 16/16 eager + graph (C1 tests 3.4-7.4e-3 vs E4M3-level ~0.08).
| # | job | file | hypothesis | result |
|---|-----|------|-----------|--------|
| AL-1 | 3039aec70be1444f (13:38 UTC) | o12/cand_r10f_lab.py (md5 ff0a5842; CHECK ONLY; kernel_fn = r10f) | 16/16 on H200 with the hi/lo C1; "[labq] variant C1 module (old, P) built in ~45-55s"; per part "old vs new ~7-9e-2, P vs new 0.0e+00". C1-only speed vs new: **old x1.004-1.009 at d16f / d32f** (decode_layer G-2 / G-4 measured the fix's cost at 0.4-0.8% there; this C1 already folds the scale into the FMA), **P x1.003-1.013** (G-4: FP vs F +0.4-0.8% at d16f / d32f). Score = an r10f sample ~2.05-2.10 (board check 5ac71a49 2.1023, paired ~2.05). Decision: AA-1 = exact check of r10fp if P >= old at d16f AND d32f (no cost), else of r10f. Refute: any test fails, "[labq] skipped/failed", old faster than P by > 0.5%. | **2.0532x [2.022, 2.084], 16/16, hash MATCH** (an r10f sample; board 5ac71a49 2.1023 "drew fast, paired ~2.05"). H200 C1 tests: B4 c3K 6.2e-3, B2 c9K kv 5.5e-3, B4 c80K mixed soft 4.8e-3 / coherent 2.8e-3 (E4M3 level before ~0.07-0.09). Builds m1 48.5 s, m2 38.7 s, lab module 54.3 s, lab done at import 146 s. All parts "P vs new 0.0e+00" (bit-identical), "old vs new 6-10e-2". **C1-only speed vs new:** d16f old 1.0041 / 1.0053, **P 1.0076 / 1.0071**; d32f old 1.0076 / 1.0050, **P 1.0114 / 1.0095**; t4 old 1.0235, **P 1.0558**; t2 old 1.0137, **P 1.0335**; n1 (B1 c3K) old 1.0307, P 1.0191; n1s (B1 c500) old 1.0259, P 1.0183; n32 old 1.0131, P 0.9992. => the fix costs 0.4-0.8% at d16f / d32f and 1.3-3% at short shapes; **P is faster than the old board C1 at both scored C1 shapes and both C1 tests** (d32f 189.98 vs 190.74 us), ~1% behind it at B1 / B32-c2K nearby shapes. Rule met -> **AA-1 = exact check of cand_r10_frozen_fp.py**. |
| AA-1 | 14b598ee5af748d9 (13:47 UTC) | **cand_r10_frozen_fp.py** (md5 ac1e5031 = o12/make_r10f.py cand_r10_frozen_e.py <out> --early) | Exact-file check. 16/16, hash MATCH, "[m1] ... built as one module", "[m2] ... built as one module", no "[prep] ... skipped"; C1 tests at ~3-6e-3. Score within noise of the board (5ac71a49 2.1023, paired ~2.05) / AL-1 2.0532; per AL-1 the scored C1 shapes d16f / d32f gain ~+0.3-0.4% vs the board C1. Local gate (o12/gate_r10f.sh): tests 16/16, scored 12/12, nearby 11/11 eager + graph; racecheck 0 hazards, memcheck 0, synccheck 0 on 4 C1 shapes; judge-like stress (o12/attn_stress.py: graph captured once, fresh input + 256 MB L2 flush + reference check per replay) 10 C1 shapes (scored d16f / d32f, the 3 C1 tests, B1 c500 / c3K, B16 page 64 kv1/64, B8, B48) x 30 = 300 replays ALL OK; P is bit-identical to r10f (lab), whose B1 tails are 0 / 20,000. Refute: any test failing, hash mismatch, score < 2.00. | **2.0681x [2.037, 2.099], 16/16, hash MATCH**, builds m1 39.8 s / m2 31.2 s, no "[prep] ... skipped" -> **ACCEPTED**. H200 C1 tests: B4 c3K 5.3e-3, B2 c9K kv 6.8e-3, B4 c80K mixed soft 5.1e-3 / coherent 3.7e-3 (bounds 0.136-0.150). C1 scored shapes (judge median): d16f 95.21 / d32f 183.78 us vs the old C1's 96.33 / 185.94 (earlier r10 run) and 91.45 / 179.79 (board 5ac71a49, the fast draw noted there) = inside the old kernel's run-to-run range, consistent with AL-1's paired +0.3-0.4%. Score inside the board's paired estimate ~2.05-2.06 (its 2.1023 drew fast). **= FROZEN ATTENTION CANDIDATE cand_r10_frozen_fp.py** (removes the B1 short-context cap tail: 1-3 / 20,000 -> 0 / 20,000). |

**2026-10-26 ~08:45 UTC: PRE-SUBMIT REVIEW (Opus) of cand_r10_frozen_e.py (check 5ac71a49 2.1023x, paired ~2.05; hash MATCH) = CLEAN, r9b's MAJOR M2 (mixed-length slowdown) resolved by TU -> PRESUBMIT_opus_r10e.md. No checks spent, file unchanged. sm_90a SASS: merge_t/merge_tu/wv_merge load only inputs (gate, v_scale, seq) before ACQBULK, ws/wsl LDG.E.STRONG.GPU after; TU wv9 168 regs, 0 spills, setmaxnreg 64/216, no ACQBULK, reg-hazard scan 0. TU slot coverage: CPU model 60,000 cases 0 bad, NaN-poisoned ws/out 132 shapes 0 bad; sanitizer (emulation) memcheck/synccheck/racecheck 0 on merge_t + merge_tu + TU (merge_tu's first synccheck and sync-load racecheck; the dfix run had memcheck/racecheck 0), positive control fires; judge-like replays (L2 flush, ref check each) 38 shapes / 1,178 calls 0 bad; capture-first 4/4. Routing vs board: only full verify B1-32 and sliding verify B16-40 change, all measured classes faster. Build budget re-derived: worst 245 s at +15% with late failures (<= 270 s up to 1.5x). Minor: B3/B5-7 full and sliding B17-23/25-31/33-39 interpolated not measured; real-sm_90a sanitizer still owed (move rental pin to 52_r10_frozen_e.py); '/mt' label cosmetic. Submit = per the standing rule once Kimi is CLEAN too.**

**05:25 UTC (orchestrator): Kimi's decode o9i blocker applies to every multi-build file: prepare must stay < 300 s even when a build fails LATE on a slow node (+12-15%) and fallbacks run. Check cand_r9_frozen_b.py's (5 builds, ~195 s) worst case under late build failure before freezing anything new; use remaining-time admission per build (elapsed + est*1.35 + reserve <= deadline), mandatory first.**

**2026-10-25 ~05:00 UTC: PRE-SUBMIT REVIEW (Opus) of cand_r9_frozen_b.py (check c94d30f8 1.985x, hash MATCH) = CLEAN for correctness/rules, with one MAJOR nearby-perf item -> PRESUBMIT_opus_r9b.md. No checks spent, file unchanged. WV9 read in full (barriers 64/64/320, parity, release by all consumers + transposers, proxy fences, V^T WAR, SYNC/OVL waits); sm_90a SASS 168 regs / 0 spills, no access to in-flight wgmma registers, merge loads only gate rows before ACQBULK; local racecheck/memcheck/synccheck 0 (emulation); 1,212 judge-like replays on 12 WV9 shapes (guard edges, kv 1/64, mixed) 0 bad; capture-first PASS. **M2 MAJOR (judge-measured in R10-2 41c942ba, r9b's exact route rows): mixed-length full verify B16/B32 ctx 16.6-26K runs 1.32-1.52x SLOWER than the board's h128 (est. 0.84-0.96x SGLang); every agentic/fixed nearby shape is 1.18-1.22x faster; fix = TU split, already in cand_r10_frozen_d.py -> prefer F-d if its review is clean, r9b is a safe fallback.** Minor: M1 real-path sanitizer still owed (rental san.wv9); M3 builds 194.7 s; M4 B1 double-failure net = hyb; M5 dead code. Scored-board gain is -17.2/-16.0/-17.7% vs b33a05d0. Submit = Yannic's decision.**

## ROUND 10 STAGE A HANDOFF (agent, 2026-10-25, updated 06:15 UTC; details: "2026-10-25 ROUND 10 STAGE A" at the end)
**BEST: cand_r10_frozen_e.py (md5 ebc0f6f2) = check 5ac71a4903ea4d8e 2.1023x [2.071, 2.149], 16/16, content_hash MATCH**
(pin h200/candidates/attention_decode/round10/52_r10_frozen_e.py). Judge us: sliding v16 15.68 (frozen_b 17.01), sliding
v32 19.10 (25.99), full v16 119.68 (133.62), full v32 220.05 (249.67), full v1 18.38, sliding v1 10.13, decode
shapes = board code (full d16 91.45 / d32 179.79 drew fast this run: ~+1.3% of the 2.10 is draw; paired estimate
~2.05-2.06x). Builds [m1] 48.8 s + [m2] 38.0 s, no build skipped, whole run 396 s. Local gate ALL OK
(r10/profiles/local_final_e.log), forced build failures OK (r10/profiles/local_inject_e.log), simulated worst-case
prepare 250 s (r10/sim_prepare.py). Earlier checked: cand_r10_frozen_d.py (md5 614f41d1) 4a2709e2 2.0338x;
cand_r10_frozen_c.py (md5 e0f8a48c) c1916ceb 2.0150x; r9 lead cand_r9_frozen_b.py c94d30f8 1.9850x (Opus review CLEAN
with the mixed-length MAJOR that TU fixes); board 1.852 (r4d). NOT submitted (Yannic decides). **Checks: this round's 8
are used (R10-1..5 labs, F-c, F-d, F-e); the attention daily cap still shows 12 left for the orchestrator.**
F-e still needs a pre-submit review (diff + hunk list: h200/candidates/attention_decode/round10/NOTE.md). h200/LEADS.json
still pins r9b (41_r9_frozen_b.py) as the attention lead: the rental's attention items (nearby, real-sm_90a sanitizer,
ncu) should move to round10/52_r10_frozen_e.py (orchestrator's call; the preflight checks pin bytes). No job pending.
What F-d / F-e change vs frozen_b (judge-measured; every lab replay reference-checked, 0 bad in ~4,500):
1. Prepare: 5 load_inline builds -> 2 (M1 = C1 + SL + WV, M2 = WV8 + WV9 + merge kernels; sources concatenated
   unchanged, sm_90a SASS of every old kernel identical; separate builds as fallback): judge builds 72-87 s (was 195 s),
   whole check run 367-389 s (was 498 s).
2. merge_t / merge_tu (r10/merge_t.cu, warp per row, one wave) replace wv_merge's B*L*16 one-row CTAs (3/SM behind a
   kernel that holds the whole register file: ~11 / ~20 us of tail at full v16 / v32).
3. Full v16 / v32 on TU OVL (132 CTAs share the batch's tiles) + merge_tu: 133.6 -> 121.1 us, 249.7 -> 222.3 us; TU also
   fixes mixed-length batches (static split lost to h128 by 1.2-1.4x; TU is 1.9-2.8x faster than static there).
4. Sliding verify B32 (and B24-40) on WV9 BN64 OVL + merge_t: 26.0 -> 20.4 us (F-d); F-e adds _pre_kernel_r (one DRAM
   trip, bit-identical output) and B16 / 16-23: judge sliding v32 19.1, sliding v16 15.7 (SL 17.0).
5. Full-layer verify off the scored keys on WV9 (B1 s132, B2-4 static, B5-32 TU): 1.19-1.58x vs the old routes
   (h128 / hyb / wv8) incl. mixed lengths; B > 32 and dp heads unchanged.
Local gates: F-c ALL OK (r10/profiles/local_final_c.log). F-d ALL OK except TU replays, which fail ONLY locally: merge_tu
was given the logical BN (128) while the sm_120 emulation runs BN64 (_cid9 remap); on sm_90a both are 128 (judge: 0 bad
in ~400 checked TU replays + the exact check). Fixed in the generator (tu_bn = _cid9(c) & 255) -> F-e carries it;
fix CONFIRMED (r10/profiles/local_dfix.log: the failing shapes 0/41 bad, harness all ALL OK, sanitizer incl. merge_tu
0). **F-e local gate ALL OK (r10/profiles/local_final_e.log, 06:05 UTC)**; forced build failures OK
(r10/profiles/local_inject_e.log: M2 fails / both fail -> separate builds, 14 shapes PASS eager + graph).
Prepare rule (orchestrator 05:25): r10/sim_prepare.py -- frozen_b worst 262 s (x1.30), **F-c / F-d 333 s if BOTH combined
builds fail late at x1.15** (normal 106 s); F-e adds per-build admission (elapsed + 1.35 x est <= 270 s, mandatory
first): worst 250 s. F-e is the compliant file.
Review pointers: h200/candidates/attention_decode/round10/NOTE.md (hunk list vs frozen_b). New code = r10/merge_t.cu,
_m1/_m2 builders, _mt_ok + fallbacks, the TU OVL instantiation (R9 source), widened _choice0 rules, r10/pre_r.py.
Remaining gap with F-e (practical floors of DESIGN_r9_roofline.md; F-d's C1 decode numbers to drop the draw; paired
estimate 2.056x): score gain if one shape reached its floor -- sliding v1 +5.8% (10.13 vs 4.34 us), sliding d1 +4.2%
(7.18 vs 3.84), full d1 +3.6% (17.3 vs 9.2), full v1 +3.1% (18.4 vs 9.7), sliding v16 +2.7% (15.7 vs 6.5), full v16
+2.7% (119.7 vs 93.1), full v32 +2.3% (220 vs 182), sliding v32 +1.7% (19.1 vs 9.3), sliding d16 +1.4%, d32 +1.0%,
full d16/d32 ~0.3%. Next levers: the four B1 shapes hold ~17 of the ~29 points and are latency-bound (one-kernel
cluster designs lost before: CLM); WV9 roles are balanced at
~2.4-2.5k cycles per 128-key tile (loader / transposer / consumers) so a one-role fix cannot pay (FMASK/PP/PEXP did not);
decode track: merge_t / TU / _pre_kernel_r apply to o9i's in-layer WV9 unchanged.

**2026-10-24 23:52 UTC: R9 F2 check c94d30f8ae544244: cand_r9_frozen_b.py = 1.9850x [1.955, 2.025], 16/16, hash MATCH -> NEW BEST FROZEN (F1 1.9431, board 1.852): WV9 SYNC NLD2 on full v16/v32 133.62 / 249.67 us (board 160.88 / 296.44), WV9 BN64 OVL NLD2 on full v1 18.10 us (board 20.99). Pinned h200/candidates/attention_decode/round9/41_r9_frozen_b.py. Not submitted (Yannic decides; pre-submit review pending).**

**2026-10-24 23:39 UTC: R9 F1 check bfec3e8ce5f444aa: cand_r9_frozen_a.py = 1.9431x [1.914, 1.972], 16/16, hash MATCH -> NEW BEST FROZEN (board 1.852, r8 1.859): WV9 (warp-specialized FP8 wgmma verify kernel, 2 loader warps) on full v16/v32: 135.76 / 256.09 us (board 160.88 / 296.44). Not submitted (Yannic decides). Details: section "ROUND 9 STAGE 1".**

**2026-10-24 22:55 UTC: R9 STAGE 1 (agent) started: implementing DESIGN_r9.md (WV9). Section "ROUND 9 STAGE 1" below.**

# muse_attention_decode: NOTES (score first)

**2026-10-25 ~01:00 UTC: R9 design JUDGED (no checks): DESIGN_r9.md replaces DESIGN_r9_roofline.md + DESIGN_r9_prior-art.md (same kernel).** WV9 = 1 CTA/SM; WG0 loader warp(s) with page-table ring + cp.async/mbarrier stages (K, Vraw, Vt per stage, 4 x 48 KB at BN128) + 2 transposer warps (wv8 512 byte transpose); 2 consumer WGs (KV head each, M=64, FP8 QK SS / PV RS, MODE SYNC/OVL/OVL2S A/B'd in one lab). L1 behind the board pre-kernel + static splits + wv8_merge; L2 FUSE + token-uniform + merge v2 + cluster-16 sliding v1 + full d1 L=1; L3 sliding decode. Struck: roofline sliding v1 6.0 us (SL chain says 7.75 [6.8-9]), prior-art '55% XU duty' (R8: ~42%), XQA last-arriver merge (MoE/bf16 measured slower); S0 premise corrected (LOADONLY 2.8 TB/s ran 2 waves). Predicted mid/pess/opt: after L1+F1 2.16/2.05/2.25, after L2+F2 2.30/2.12/2.46. Checks: L1, F1, L2, F2 (+ optional L3/F3, 2 reserve). Rental: N1 ncu FA3 h128 fv32 (page-table stall), N2 XU microbench, N3 WV8 fB16 stalls, N4 C1 fd32, N5 nsys sliding v1, N6 WV9-LOADONLY if built.

**2026-10-25 ~00:30 UTC: R9 design (no checks or submits): DESIGN_r9_roofline.md.** Practical floor per shape (1.1 us node + 0.6 us per cold trip + bytes/3.74 TB/s + tail + merge) gives 2.99x for all shapes (leader 2.844). Gap shares: verify 70% (sliding v1 16, full v16 16, full v32 15, full v1 11), sliding d1 12, full d1 11, full d16/d32 1.4. Design GV: warp-specialized FP8-wgmma kernel, 1 CTA/SM; producer warp(s) feed a cp.async/mbarrier ring (4 x 32 KB); 2 transposer warps build FP8 V^T; 2 consumer WGs (one per KV head, M=64); S double-buffered at BN128; token-uniform split + PDL merge (cluster-16 DSMEM for sliding v1). Predicted mid 2.47x (pessimistic 2.21, optimistic 2.73). Stages S0 risk probes -> S1 full v16/v32 (+9.8%) -> S2 B1 full -> S3 sliding v16/v32 -> S4 sliding v1 -> S5 sliding decode. Local sm_120 probe: the e4m3x2 pack overlaps MUFU (ex2+pack 34.6 vs ex2 34.0).

**13:24 UTC — attention scored run b33a05d037b74a2e (cand_r4_frozen_d.py): 1.852× [1.824, 1.887], passed → KEEP; attention rank 80.**

**FIX stage (12:32 UTC): best frozen = cand_r4_frozen_d.py, check 1c880d5cd9734ffe = 1.8639x [1.836, 1.892], 16/16, hash MATCH (pinned h200/candidates/attention_decode/round4/24_r4_frozen_d.py) = 22_ minus push on d1/full d1 + invf(0) in _init (review items 1+2). Not submitted.**

**Round 4 (agent, 11:35 UTC): best frozen = cand_r4_frozen_b.py, check 4f8f533659094838 = 1.8462x [1.818, 1.874], 16/16, hash MATCH
(pinned h200/candidates/attention_decode/round4/22_r4_frozen_b.py). Previous frozen R4-3 cand_r4_frozen_a.py bc0a28ca049a43f0 = 1.8175x.
All 5 round-4 checks used (b3dde664, a653b762, bc0a28ca, 5e8f950e, 4f8f5336).**

**09:25 UTC — attention scored run 3c5aa617f2a64ebb (cand_r3_frozen_sync.py, SL + barrier): 1.737× [1.711, 1.763], passed → KEEP; attention rank 101. Board: attention 101 (1.737), MoE 167 (1.636), decode 111 (1.508), bf16 109 (1.270), prefill 139 (1.228); overall 113. Round-3 submit pipeline ALL DONE; watcher disabled.**

**08:45 UTC — attention cand_r3_frozen_sync.py check 50efcfa6798c4e3a: 1.747× passed (race-fixed SL) → SUBMITTED 3c5aa617f2a64ebb.**

**Orchestrator 08:02 UTC — Kimi pre-submit of cand_r3_frozen.py: BLOCKER — SL kernel race: `cp.async.wait_group 0` only waits for the calling thread's copies, so the new-token smem store (`if (nown) ... = nw`) can be overwritten by another thread's pending K/V cp.async write/zero-fill (attention may read different K/V bytes than the FP8 cache holds). Fix: `__syncthreads()` between the wait and the store → `cand_r3_frozen_sync.py`. compute-sanitizer racecheck on a sliding verify shape: old 4 hazards (8191 errors), fixed 0; harness_ad --set all --graph ALL OK. Check **50efcfa6798c4e3a** launched 08:01 UTC (supersedes 916f5b4e). THE SAME BARRIER IS NEEDED in r3/sl_v2*.cu sources and in every round-3 SL copy under h200/candidates/attention_decode/round3/ (10–14) before any of them is submitted; for timing-only use on the H200 they are fine.**

**06:52 UTC — attention_decode scored run ae554c348e5b4443 (cand_r2a_frozen.py): 1.565× [1.541, 1.588], passed, ≥ board 1.473 → KEEP; attention rank/speedup now 145 1.5648; overall rank 137.**

**Round 3 (agent returned 06:45 UTC) — SL (compact one-launch sliding kernel, cluster/DSMEM merge): check 2e0dda1dd5fd4c01 cand_r3a.py (TUNE_SL) = 1.718x [1.692, 1.744] (best; r2a_frozen 1.562x). Frozen v2 cand_r3_frozen.py = check 916f5b4ea1d14e69 (PENDING at 06:45, 7 jobs ahead; content_hash MATCH) = proposed next submit candidate if it passes >= ~1.70x. Checks used this round: 2 of 4 (one in flight at a time; none left to launch before 07:15). Untested follow-ups pinned in h200/candidates/attention_decode/round3/ (13_ d32 m3, 14_ + v32 n6, 11_ w16, lab file).**

## 2026-10-24 ROUND 4 FIX stage (agent 12:06 UTC): review PRESUBMIT_opus_r4.md (CLEAN, 4 minor) -> cand_r4_frozen_d.py
- Re-verified: (1) full d1 n2/c132/p: smem 8192*maxt + 10384 -> maxt 13 (ctx 101.4K-103.75K, top of the 0.8-1.25 guard)
  does not fit 2 CTAs/SM (116880 > 115712) -> 2 waves. CONFIRMED; without push smem = 8192*maxt + 2048 -> maxt 13 =
  108544 fits, so dropping push on full d1 removes it for the whole guard (maxt 14 needs ctx > 109.8K, outside).
  (2) SL-full reads invf (theta 0 zeros), created lazily (in a capture it would be a graph-pool tensor written only by
  that graph's memset node). CONFIRMED (robustness only) -> created in _init next to the 500000 one.
  (3) push on d1 / full d1 slower on the judge: CONFIRMED from the records (raw median / paired ratio):
  full d1 no-push 19.92/1.938 (a653), 20.26/1.943 (bc0a) vs push 22.14/1.716 (5e8f), 21.73/1.782 (4f8f);
  sliding d1 no-push 10.21/3.314, 10.27/3.175, 10.75/3.080 vs push 10.82/3.094, 10.96/2.878. Confound: push came
  with the hoisted page-table loads (R4-4 source) and sliding d1 already rose at R4-3 (grouped merge loop), so the
  sliding d1 part may not be push. d16/d32 push neutral-to-better (2.718/2.775 vs 2.688/2.704) -> kept.
  (4) H200-only paths: process item, no code change. Nits (TORCH_CHECK after launch, nw=3 spill, lab code): not changed.
- cand_r4_frozen_d.py = cand_r4_frozen_c.py (= 23_: sliding d1 sl/n16, full d1 sl/n2/c132, no push) + invf(0) in _init.
  Everything else byte-identical to 22_ (checked 4f8f5336, 1.8462x).
- Hypothesis for the check: full d1 back to ~20.0 raw (~16 us median) if push is the cause (+~1.5%), sliding d1
  ~10.2-10.8 raw; all other shapes unchanged -> ~1.86-1.88x. If full d1 stays ~22 raw, the hoisted page-table loads
  are the cause (next revision: make the hoist conditional).
- Local (12:16 UTC): r4/final_check.sh ALL OK (harness --set all --graph, stress_route 11 nearby x 31, 9 routes x 121
  judge-like); /tmp/r4rev/jl.py cold-L2 fresh-input replays on the two changed routes 0/1,250 fail (full d1 ctx 66500,
  80000 x2, 101500, 103000; sliding d1 ctx 1640, 2041, 2048, 2049, 5000, 80000); capture-first 4 new routes PASS;
  /tmp/r4fix/invf_order.py (capture A, capture B, replay only B) PASS, invf keys after import [0.0, 500000.0];
  compute-sanitizer on the no-push routes (13 launches incl. sl_merge): racecheck 0 hazards, memcheck 0, synccheck 0.
- **Check R4-6: cand_r4_frozen_d.py (sha256 73dd480f...) launched 12:16 UTC: job 1c880d5cd9734ffe** (pinned
  h200/candidates/attention_decode/round4/24_r4_frozen_d.py).
  **RESULT 1.8639x [1.836, 1.892], 16/16 PASSED, content_hash MATCH (file + pinned 24_) -> NEW BEST FROZEN, SUBMIT
  CANDIDATE (replaces 22_ / 4f8f5336 1.8462x; diff vs 22_ = 2 lines: d1/full d1 table entries without push + invf(0) in
  _init).** Judge us (median, raw/paired): sliding d1 6.99 (11.18/2.936), full d1 17.46 (21.49/1.761), d16 10.03,
  d32 13.24, v1 9.71 (WV), v16 17.14, v32 25.66; full v1 21.48 (WV), d16 94.85, d32 185.78, v16 162.47, v32 298.52.
  - Push hypothesis REJECTED: without push, full d1 stays at 21.5 raw (push 22.1/21.7; R4-2/R4-3 source 19.9/20.3) and
    sliding d1 at 11.2 raw (push 10.8/11.0; R4-1/R4-2 10.2/10.3). Push is neutral on the judge; the d1 regression came
    with the SL source changes: R4-3 (grouped merge loop: sliding d1 10.27 -> 10.75 raw) and R4-4 (hoisted page-table
    loads and/or the push code compiled in: full d1 20.26 -> ~21.5-22.1 raw). The +0.018x vs 22_ is mostly WV v1 variance
    (same code) -> treat d as "= 22_ on score, better on nearby shapes (items 1, 2)".
  - Next revision (H200 A/B first): SL d1 configs on the R4-2 SL source (no grouped merge, no hoist), or make the
    hoist / grouped merge per-config template switches -> full d1 ~-1.5 us raw, sliding d1 ~-0.7 us raw (~+1.5% total).

## 2026-10-24 ROUND 4 (agent 08:21 UTC): B32 sliding waves + full-verify WGMMA (budget 5 checks until 14:00 UTC)
- Returned: **916f5b4ea1d14e69 (cand_r3_frozen.py, pre-barrier-fix) = 1.739x [1.713, 1.765], 16/16.** Judge sliding us:
  d1 6.28 (kernel 5.3), d16 10.32 (7.9), d32 16.04 (13.7), v1 12.54 (11.5), v16 21.73 (19.8), v32 29.70 (hyb). Full unchanged.
  The barrier-fixed twin cand_r3_frozen_sync.py = **50efcfa6798c4e3a = 1.747x [1.721, 1.773], 16/16** (returned 08:45):
  d1 6.66, d16 9.87, d32 16.44, v1 12.56, v16 21.83, v32 29.47 (hyb); full d1 19.12, v1 30.35. The barrier costs nothing.
- Work dir r4/ (copy of r3/ sources; build.py has the extended TUNE_SL config list + per-config [sl-occ] lines).

### Check R4-1: cand_r4_lab.py = r4/build.py --tune-sl --lab (SL v2 + barrier fix), launched 08:27 UTC: job b3dde664e8a7471f
**RESULT 1.7915x [1.765, 1.818], 16/16 (TUNE file; frozen sync 1.747x).** Judge us: d1 6.19, d16 9.40, d32 **13.46** (16.44),
v1 12.36, v16 **16.92** (21.83), v32 **26.45** (29.47 hyb); full unchanged. Winners (in-sweep us incl. ~4.8 empty):
d1 n16 9.86 | v1 n16/w16 15.68 (n16 16.00) | d16 n6 13.18 (n4 13.54) | v16 **n6/w16** 20.19 (n6 21.47, n4 25.06) |
d32 **n7** 17.31 (n6 17.41, n5 18.18, n8/m3 19.23, n8 19.84) | v32 **n7** 29.70 (n6 30.69, hyb 34.72, n8 37.28).
[sl-occ] co-resident clusters: n7 L1 82k: 32, n6 39, n5 47, n8/m3 45, n8 30 -> the B32 2-wave diagnosis holds; n7 (exactly
32 clusters, fewest tiles per CTA) beats m3 (80-reg spills) and n6. LAB phases (us from first CTA start, min/max over CTAs):
v1 n16/w16: kvland 2.6-3.1, tiles 5.6-6.9, cbar1 8.2, merge 10.0-10.2, exit 11.0-11.3 (merge+store ~3 us of 11);
d32 n7: kvissue 3.1-6.4 (!), tiles 7.7-10.8, exit 11.3-13.1; v32 n7: tiles 11.8-20.7, exit 19.2-25.6.
-> 13_ (d32 m3) and 14_ (v32 n6) are superseded by n7 for both B32 shapes.
- Hypothesis: B32 sliding runs in two waves (30 co-resident clusters of 8 < 32). The in-prepare A/B decides:
  d32: n8 vs n8/m3 (80 regs, 3 CTAs/SM) vs n6/n7/n5 (fewer, bigger CTAs) — expect m3 or n6 ~16 -> ~10-11 us judge;
  v32: hyb vs n6/n7/n5 (and n6/w16) — expect n6 or n7 < hyb (29.7). Also re-sweeps d1/v1/d16/v16 with the v2 merge
  (v2's one-round DSMEM merge may move v16 from n4 to n6/n8), + LAB phase profile (12 globaltimer stamps) of the
  winners: says where SL verify spends its time (q norm/RoPE, kv landing, tiles, DSMEM merge).
- Decides: the frozen R4 table (freeze with r4/freeze_r3.py from the log) -> one exact-file check.

### SL-full (r4/sl.cu): full-layer B1 on SL, key range split over ncl clusters + PDL merge kernel
- grid (NS, B*ncl): split sp = cl*NS + s of NS*ncl over the request's 32-key tiles (all tiles of a CTA in smem, as SL);
  in-cluster DSMEM merge as before, then each cluster writes its rows' partial (normalized o, log2-lse) to a workspace;
  sl_merge (PDL, griddepcontrol.wait before any workspace load: ld.global.cg asm volatile; SASS checked: only gate/v_scale
  loads precede ACQBULK) merges ncl partials per row (CTA per row, 256 threads: 32 partial groups x 8 dim chunks, all
  loads in flight at once, smem combine) and applies RMSNorm x sigmoid(gate). Full layers: window 1<<30, invf = zeros
  (rotation by 0 is exact). Config (ns, pad, warps, ncl), e.g. (4, 0, 8, 66) = 264 CTAs, 10 tiles each, 1 wave.
- Local: harness --set all --graph ALL OK (fB1 routed to sl/n4/c66); r4/stress_full.py: 8 configs x 15 shapes (B1 ctx
  1..100000, L 1-8, pages 1/16/64, kv scale 1/64, edges, B2-4, sliding with ncl>1) eager + graph replays all PASS, 100
  replays on the B1 80K / ctx 1 / ctx 10 shapes for 2 configs 0 bad; racecheck 0 hazards (n4/c8, n8/w16/c4, n8/m3/c6,
  n4/c40 incl. the new merge), memcheck 0 errors.

### WV (r4/wv.cu): WGMMA full-layer verify prototype (lab only so far)
- after the hybrid pre-kernel (q -> E4M3, new K/V -> cache): CTA per (split, request), 2 warpgroups = 2 kv heads,
  M = 64 rows (8 tokens x 8 heads) each, 64-key tiles in a 4-stage cp.async ring (128 B rows, 128B swizzle):
  S = QK^T wgmma m64n64k32 e4m3 SS (2/tile), online softmax (fp32), P f16 in registers, V tile -> f16 V^T smem per tile,
  O += PV wgmma m64n64k16 f16 RS (4/tile); partials -> ws -> wv_merge (PDL, same design as sl_merge).
  sm_90a: 112 regs, 0 spills, QGMMA x2 + HGMMA x4 per tile in SASS; 89 KB smem -> 2 CTAs/SM.
- WV_EMU build (local): identical smem layouts/data flow with mma.sync (m16n8k32 e4m3 via ldmatrix on the swizzled tiles,
  m16n8k16 f16 on V^T): r4/test_wv.py 9 shapes x splits (B1-16, ctx 1..120K, L 2-8, pages 1/16/64, kv 1/64, edges),
  eager + 3 graph replays each: ALL PASS (err 0.027-0.088 = the FP8-query level; vs fp8-q FP32 ref 0.0016);
  racecheck 0 hazards, memcheck 0 errors. Only the wgmma instructions/descriptors are unverified (H200 only).

### WV variants added after R4-2 launched (local emulation: r4/test_wv.py 27 shape x config cases ALL PASS, racecheck
0 hazards, memcheck 0 errors; sm_90a: 112-128 regs, 0 spills)
- /d (variant bit 0, DEFER): V^T double-buffered, PV of tile k stays in flight until tile k+1's single wgmma wait.
- /f (bit 1, FUSE): no pre-kernel: q RMSNorm(+RoPE) -> E4M3 straight into the Q tile; the CTA whose tile holds a new
  token norms/ropes/quantizes its K/V, stores them at cache_loc and patches the landed smem tile (fence.proxy.async +
  __syncthreads before the wgmma). New-token rows are zero-filled by cp.async (never read from global).
- sliding windows (any W <= 4096, RoPE): keys [token 0's window start, newest new token), per-row [lo_j, seq + j] masks.
- SL merge loop (r4/sl.cu): grouped by 4 ranks with predicates (4 independent smem loads in flight); SASS smaller.

### Check R4-2: cand_r4b_lab.py = r4/build.py --tune-sl --lab --wv, launched 09:07 UTC: job a653b762ad924f83
**RESULT 1.8142x [1.787, 1.841], 16/16 (TUNE file).** Judge: full d1 **15.86** (19.39, SL-full n2/c132), full v1 **27.65**
(30.23, SL-full n4/w16/c30); sliding d1 6.56, d16 10.03, d32 13.85 (n6), v1 12.15, v16 17.49, v32 26.77; full d16/d32/
v16/v32 unchanged. In-sweep (us incl. 4.8 empty): fB1L1 n2/c132 19.55, n8/c30 19.62, n16/c14 19.68 vs K1 22.78 (n4/c66
24.16!); fB1L8 n4/w16/c30 31.07, n8/c30 32.99 vs hyb 34.30. B1 sliding ncl>1 (n16/c2, n8/c4) lose to n16.
**WV (wgmma) is CORRECT on the H200** (self-check err 0.0019 vs the FP8-query FP32 reference on all shapes; 4 nearby
checks too). Synchronous WV (variant 0) timing: fB1 s132 **28.86** (hyb 33.38, SL-full 31.07), s192 29.44; fB16 s33
189, s16 193 (h128 163.8); fB32 s16 365, s8 372 (h128 298). 1 CTA/SM configs are ~1.5x slower than 2/SM (s8 at B16
285, s4 at B32 567) -> latency-bound (QK wait -> softmax -> PV wait per tile); needs overlap (DEFER/FUSE measured next).
LAB phases fB1 L1 n2/c132: kvissue 3.6-6.4 us (10 tiles of page-table loads + 80 KB cp.async per CTA), kvland 5.6-7.4,
tiles 8.5-11.3, exit 10.8-13.1.

### Check R4-4: cand_r4c_lab.py = r4/build.py --tune-sl --lab --wv (lab), launched 10:29 UTC: job 5e8f950e9e854692
**RESULT 1.7986x [1.772, 1.835], 16/16 (TUNE file).** In-sweep (us incl. 5.1 empty):
- SL decode push (/p) wins every decode shape: d1 n16/p 10.46 (n16 10.75), d16 n6/p 13.66 (n6 14.11), d32 n7/p 17.28
  (n7 17.63), full d1 n2/c132/p 19.71 (n2/c132 20.03). Judge per-shape gains not visible above noise (d1 6.62, d16 9.87,
  d32 13.50). LAB d1: cbar1 3.84-4.10 -> merge 4.35 with push (pull: 4.35 -> 4.61-4.86).
- WV (PT prefetch, DEFER, FUSE): fB1 s132/d 25.95-26.21 (sync 26.66, hyb 33.9, SL-full 30.94); fB16 best s33/d 175.3
  vs h128 162-164; fB32 s16/d 337.4 vs h128 298 -> WV still loses on FV16/FV32 (~2.2 us per 64-key iteration with 2
  CTAs/SM; suspect: the per-iteration fence.proxy.async (SASS: MEMBAR.ALL.CTA + FENCE.VIEW.ASYNC.S) waits for the
  thread's in-flight cp.async of later tiles, which would serialize the ring -> H200 session: ncu stall reasons, then
  cp.async.bulk (async proxy, mbarrier complete_tx, no proxy fence) or a producer warp that fences only its own stage).
- WV sliding: **sB1 s33/d/f 13.89 vs SL n8/c4 15.90-16.13** (WV wins, FP8 q like SGLang); sB16 30.8 vs SL 20.7, sB32
  45.2 vs SL 29.3 (WV loses: same per-iteration cost; 1 tile per CTA at B1 hides it).
- FUSE (no pre-kernel) ~neutral on full B1, -1.8 us on sliding B1.

### Check R4-5: cand_r4_frozen_b.py (FROZEN) = r4/freeze_r4.py over the R4-4 log, launched 11:04 UTC: job 4f8f533659094838
**RESULT 1.8462x [1.818, 1.874], 16/16 PASSED, content_hash MATCH -> NEW BEST FROZEN, SUBMIT CANDIDATE** (R4-3 1.8175x).
Judge us: sliding d1 7.23 (?), d16 9.64, d32 13.44, **v1 10.56** (WV s33/d/f; 12.76 in R4-3), v16 17.20, v32 25.54;
full d1 17.86 (?), **v1 22.17** (WV s132/d; 25.09), d16 95.3, d32 187.3, v16 161.4, v32 296.9.
Open question (judge vs in-sweep disagree): SL decode push. Judge d1 with n16/p 6.62 (R4-4), 7.23 (R4-5) vs n16 6.19,
6.56, 6.60; full d1 with n2/c132/p (+ hoisted page-table loads) 18.50 (R4-4), 17.86 (R4-5) vs n2/c132 15.86 (R4-2),
16.33 (R4-3) - while in-sweep push was 0.3 us faster on both. If real, reverting d1/full d1 to the non-push configs
is worth ~+0.5-1 % (cand_r4_frozen_c.py, UNCHECKED, pinned as 23_ for the next check / H200 A/B).

- Table: sliding d1 SL n16/p, v1 **WV s33/d/f**, d16 n6/p, v16 n6/w16, d32 n7/p, v32 n7; full d1 SL-full n2/c132/p,
  full v1 **WV s132/d**; full d16/d32 C1, v16/v32 h128. Sources = r4 current: SL (hoisted PT loads, grouped merge,
  push merge incl. the verify push path (unused by the table)), WV (+ prologue page-table loads batched; unmeasured,
  pure reordering of independent loads).
- Local: r4/final_check.sh: harness --set all --graph ALL OK; stress_route 11 nearby x 31 replays ALL OK; 9 scored/risky
  routes x 121 judge-like replays 0 bad; r4/test_wv.py (emulation, 35 cases) ALL OK; racecheck 0 hazards.
- Hypothesis: >= R4-3 (1.8175x) + sliding v1 (12.76 -> ~11) + push -> ~1.83-1.85x. Submit candidate if it beats R4-3.

- Hypotheses: (1) WV with page-table prefetch + DEFER (+FUSE: no pre-kernel) beats h128 on full v16/v32 (163.8/298
  in-sweep; target <= 130/250); (2) WV on sliding verify (FP8 q like SGLang) beats SL (v1 ~16, v16 ~21, v32 ~30
  in-sweep) by a lot (v1: 33 CTAs x 1 tile); (3) SL decode push merge (/p) cuts ~0.5 us off d1/d16/d32/full d1;
  (4) the hoisted SL page-table loads speed up n6/n7/c132 configs (kvissue phase).
- Decides the R4-5 frozen table (r4/freeze_r4.py over the R4-4 log).

### After R4-5 (no checks left): prepared for the H200 session (h200/candidates/attention_decode/round4/_r4d_h200_lab_nofence.py)
- WV variants: /b (bit 4, BATCH: STAGES tiles per batch, wait_group 0 + one fence, then compute with nothing in flight
  -> tests the hypothesis that the per-tile fence.proxy.async (MEMBAR.ALL.CTA) waits for the in-flight cp.async of later
  tiles, which would explain ~2.2 us per iteration = one DRAM latency), /t (bit 3, K/V rows by per-row TMA with
  SWIZZLE_128B + per-stage mbarrier: correct locally but ~3x slower in the local emulation, TMA-issue-bound),
  /nf (bit 2, skip both per-tile fences: diagnostic only). All pass r4/test_wv.py locally (emulation; 60+ cases).
- SL verify push merge (w16 configs untested locally: smem > 99 KB) in the lab sweep.
- 23_r4_frozen_c_unchecked.py = 22_ with sliding d1 n16 / full d1 n2/c132 (no push): A/B first on the H200.

### After R4-3 launched (local only so far; all in cand_r4c_lab.py = R4-4)
- WV: page-table entries loaded two tiles ahead of their cp.async (the per-tile DRAM round trip sat in every
  iteration's issue path; R4-2's synchronous WV took ~2.4 us per 64-key iteration at B16).
- SL: page-table loads of a warp's first 3 tiles issued before any cp.async (configs with 2 tiles per warp - n6 d16,
  n7 v32, n2/c132 full d1 - paid a second DRAM round trip in kvissue: R4-2 LAB kvissue 3.1-4.1 us vs 1.5-2.6 for n8).
- SL decode push merge (config 5th element = 1, "/p"): each CTA st.async's its merged rows straight into the owner CTA's
  dedicated staging (mbarrier complete_tx; owner waits on its own mbarrier) instead of cluster barrier + DSMEM pull;
  one cluster barrier phase (arrive at start, wait right before the pushes) guards the mbarrier init.
  Local: r4/stress_push.py 9 configs x 7 shapes (incl. ncl > 1) eager + 5 graph replays: ALL OK; racecheck 0 hazards,
  memcheck 0, synccheck 0.

### Check R4-3: cand_r4_frozen_a.py (FROZEN) = r4/freeze_r4.py over the R4-1 + R4-2 logs, launched 09:55 UTC: job bc0a28ca049a43f0
**RESULT 1.8175x [1.790, 1.845], 16/16 PASSED (frozen; returned 10:25) -> SUBMIT CANDIDATE.** Judge us: sliding d1 6.60,
d16 9.89, d32 13.63, v1 12.76, v16 17.16, v32 26.19; full d1 **16.33** (SL-full), v1 **25.09** (WV s132, was 30.2 hyb),
d16 94.9, d32 186.5, v16 160.3, v32 297.7.
- Table: sliding d1 n16, v1 n16/w16, d16 n6, v16 n6/w16, d32 n6, v32 n7; full d1 SL-full n2/c132; full v1 WV s132
  (variant 0, pre-kernel); full d16/d32 C1, v16/v32 h128 (r2a). SL source = r4/sl.cu (incl. grouped merge loop),
  WV source = r4/wv.cu (all 4 variants compiled; v0 used). Untuned sliding heuristics updated; SL verify up to batch 40.
- Local: harness --set all --graph ALL OK; r4/stress_route.py 11 nearby shapes x 31 replays + 4 B1-full shapes x 121
  replays (judge-like: capture once, fresh inputs, check every replay): 0 bad.
- Hypothesis: >= 1.82x (R4-2 1.814 + FV1 27.65 -> ~25). Submit candidate if it passes.

- Hypotheses: (1) SL-full beats K1 on full B1 decode (19.4 judge -> ~11-13) and hyb on full B1 verify (30.2 -> ~16-20);
  (2) B1 sliding with ncl > 1 (n16/c2, n8/c4) vs n16; (3) WV (wgmma) is correct on the H200 (self-check err ~0.002 vs
  the fp8-q reference) and beats h128 on FV16/FV32 (160/297 -> <=130/<=250 for a synchronous first version) and maybe FV1.
- Decides: the R4-3 frozen table (sliding winners of R4-1/R4-2, full B1 SL-full config, WV for full verify if it wins).

## 2026-10-24 ROUND 3 (agent 04:48 UTC): compact sliding kernel SL (budget 4 checks until 07:15 UTC)
SL = r3/sl.cu + r3/sl_host.cu, built into candidates by r3/build.py (cand_r2a_frozen.py + SL module + routing).
One launch per sliding call (decode and verify), tp8 only, any page size / kv scale / q_len <= 8:
- grid (NS, B), thread-block cluster of NS CTAs per request; the keys [window start of token 0, newest new token)
  are 32-token tiles, CTA s takes tiles [s*nt/NS, (s+1)*nt/NS). All of a CTA's K/V tiles are issued at once
  (cp.async, 128 B rows, 8 KB per tile), q rows staged by cp.async and normalized in place to f16.
- the L new tokens are the continuation of the key sequence: the CTA owning their tile norms/ropes/quantizes,
  stores to cache_loc and writes the same FP8 bytes into its smem tile (row zero-filled by cp.async first).
- 8 warps = (kv head, quarter). Verify: warp rows = tokens 2q, 2q+1 x 8 heads, all tiles (no FLOP waste).
  Decode: rows = token 0 x 8 heads, tiles q, q+4, ...; warps merged in smem. QK f16 mma.sync with q in f16
  (finer than E4M3; K e4m3->f16 exact), PV f16 mma.sync (C1's V permutation). Masks: per row [window start, own pos].
- split merge over DSMEM: partials (normalized o, lse) stay in smem; cluster barrier; CTA s merges rows
  [s*R/NS, (s+1)*R/NS) from all CTAs and writes RMSNorm(o*v_scale) x sigmoid(gate). No workspace, no atomics.
- RoPE: fp32 angle as the reference, reduced mod 2pi in fp64, MUFU sin/cos.
- SASS (sm_90a, nvcc 13.4): decode kernel 1960 instr (30.6 KB, main path to EXIT 26 KB), verify 2440 instr
  (38 KB, 33.5 KB to EXIT); 127 regs, 0 spills. C1 dec_kernel is 94-100 KB, ver_kernel 124 KB.
- Local (5070 Ti, no non-portable clusters, 99 KB smem): 16 tests + 12 scored + 11 nearby + edge shapes pass eager
  and graph replays on fresh inputs; SL error ~0.005 everywhere (bounds 0.10-0.15), new K/V bit-identical to the
  reference. Local timings meaningless (5070 Ti fits 1 CTA/SM -> clusters run in waves).

**Check R3-1 2e0dda1dd5fd4c01 = cand_r3a.py (SL v1, TUNE_SL) = 1.718x [1.692, 1.744], 16/16 — NEW BEST (r2a_frozen 1.562x).**
Judge per sliding shape (us, r2a_frozen 8eb3f803 -> R3-1): d1 10.15 -> 6.41 (sl/n16, kernel 5.8), d16 14.72 -> 9.90
(sl/n4, kernel 7.9), d32 17.88 -> 16.17 (sl/n8, kernel 14.2), v1 18.95 -> 14.44 (sl/n16, kernel 13.5), v16 24.38 -> 22.81
(sl/n4, kernel 21.3), v32 30.06 -> 29.98 (hyb kept: SL n8 40.7 vs hyb 34.5 in-sweep). Full shapes unchanged.
In-sweep (graph us incl. ~5.2 empty): d1 sl/n16 10.30, n8 10.59, n16/pad120k 10.62 vs K1 14.18; v1 n16 18.34 vs hyb 24.13;
d16 n4 13.89, n8 13.98 vs K1 18.18; v16 n4 26.43, n8 28.29 vs hyb 28.80; d32 n8 20.45 vs C1 21.28; v32 n8 40.74, n4 47.55.
[sl-occ] max co-resident clusters: L1/n16/34k 14, L1/n8/66k 30, L1/n4/130k 30, L8/n16/56k 14, L8/n8/88k 30, L8/n4/152k 30.
Reading: decode wins everywhere (latency chain + SASS); verify is compute/merge-bound in v1 (v1 kernel 13.5 us at B1 for
0.5 MB) -> v2's one-round-trip DSMEM merge and the 16-warp verify option target exactly this.

### Check R3-1: cand_r3a.py (TUNE_SL=True), launched 05:14 UTC: job 2e0dda1dd5fd4c01 (DONE, above)
- Hypothesis: SL beats the incumbent on the sliding shapes by removing the latency chain (C1/K1 global
  workspace + atomics merge, multi-launch FA3 hybrid on verify) and the big SASS. Expect d1 10.2 -> 5-7 us,
  v1 19 -> 7-10, v16 24 -> 9-13, v32 30 -> 12-17; d16/d32 uncertain (cluster placement, 2 CTAs/SM).
- At import (H200 only): for the 6 sliding scored shapes, the r2a_frozen choice vs SL cluster sizes {4, 8, 16}
  (+ a 120 KB smem pad = 1 CTA/SM at B1), self-checked, graph-timed with a cold L2, best 2 re-timed twice; the
  winners go into _TABLE. Prints [sl-occ] (max co-resident clusters per config) and the per-shape table.
  Untuned sliding shapes (the 16 tests) run SL with the heuristic cluster size, so the tests validate SL.
- Decides: which sliding shapes move to SL and with which cluster size (-> frozen cand_r3a_frozen.py).

### SL v2 (local, after R3-1 launched; r3/sl.cu now = v2, r3/sl_v1.cu = the checked v1)
- Merge: one DSMEM round trip per thread (task = row x rank x 16-byte chunk via mapa + ld.shared::cluster),
  staged in local smem, then merged locally; partial rows padded to 68 floats (conflict-free float4 reads).
  Local LAB (5070 Ti, relative only): verify merge 11.8 us (v1) -> 3.8 us; decode merge 1.3 -> ~1.0 us.
- e4m3 -> f16x2 of both halves without shifts (mov.b32 {lo, hi}): attention loop 814 -> 751 instr (verify).
- NS / page divisions -> shifts (page must be a power of two; else not routed to SL).
- SASS (sm_90a): decode 1944 instr, 25.7 KB to EXIT; verify 2488 instr, 34.2 KB to EXIT; <=127 regs, 0 spills.
- LAB option (build.py --lab): a second build with -DSL_PROF stamps %globaltimer at 12 phase points
  (start, seq, kvissue, newkv, qnorm, kvland, tiles, part, cbar1, merge, store, exit); prints min/max over CTAs.
- cand_r3b_lab.py = v2 + TUNE_SL + LAB. Local: tests + graph replays pass.
- 16-warp verify option (sl_kernel<true,16>, 512 threads, <=128 regs: each (kv head, token pair) split over two
  warps by tile parity, merged in smem): config (ns, pad, 16). Local 5070 Ti: no gain (its tile phase is HMMA-rate
  bound); on the H200 it only helps if the verify tile loop is latency-bound. In cand_r3b_lab's sweep, not frozen.

### Round-3 findings after R3-1 (06:35 UTC) and what is pinned for the H200 rental (h200/candidates/attention_decode/round3/)
- [sl-occ] explains d32 sliding (kernel 14.2 us for 16.8 MB) and v32 sliding (SL 40.7 vs hyb 34.5): at 2 CTAs/SM
  (127 regs) only 30 clusters of 8 are co-resident (GPC packing), B32 needs 32 -> two waves. Fix for decode: MINB=3
  (__launch_bounds__(256, 3): 80 regs, 32 B spill) -> 3 CTAs/SM at 66 KB smem, config (8, 0, 3) "sl/n8/m3".
  Verify n8 is smem-bound at 88 KB (2/SM), so v32 stays on hyb (a non-power-of-2 cluster size, e.g. 6, would fit).
- Any cluster size 1..16 now (rows/tiles split by division, DSMEM staging sized for R + NS - 1 pairs): a cluster of
  6 packs better (local 5070 Ti: 11 co-resident clusters of 6 vs 6 of 8). Tested locally with forced n3/n5/n6/n7
  (decode, verify, w16, m3; pages 1/16/64, kv scale 1/64, edges).
- Tournament files (h200/notes/attention_decode_round3.md has the table and decision rules):
  10_r3_v2_frozen.py (= cand_r3_frozen.py, check R3-2), 11_r3_v2w16_frozen.py (verify on the 16-warp kernel, v32 on
  SL n4/w16), 12_r3_v1_frozen.py (= cand_r3a_frozen_v1.py: checked v1 kernel + same table, fallback),
  13_r3_v2m3_frozen.py (= cand_r3_frozen_m3.py: 10_ with d32 = sl/n8/m3), 14_r3_v2n6_frozen.py
  (= cand_r3_frozen_n6.py: 13_ plus v32 = sl/n6 instead of hyb), _r3b_v2_tune_lab.py (= cand_r3b_lab.py: TUNE_SL with
  NS 4/6/7/8/16, w16, m3 + LAB phase profile + [sl-occ] + [sl-table]). All pass harness --set all --graph (78/78).
  10_/11_/12_ embed the pre-MINB power-of-two source (identical code for their configs); 13_/14_/lab = r3/sl.cu now.
- Next (H200 / next round): duel 13_ vs 10_ on d32 sliding (expect ~16 -> ~10 us if the 2-wave diagnosis holds);
  run the lab file for verify phase timings; then freeze with r3/freeze_r3.py from its log.

### Check R3-2: cand_r3_frozen.py (SL v2, FROZEN, check-1 table), launched 06:29 UTC: job 916f5b4ea1d14e69 (PENDING)
- Built: python r3/freeze_r3.py profiles/cand_r3a.2e0dda1dd5fd4c01.log cand_r3_frozen.py --sl-maxb "1:1 << 30,8:16"
  = r2a_frozen + SL v2; _TABLE sliding: d1 sl/n16, v1 sl/n16, d16 sl/n4, v16 sl/n4, d32 sl/n8, v32 hyb (old).
  Untuned sliding shapes: SL for decode (any batch) and verify batch <= 16 (heuristic cluster size), else r2a route.
  TUNE/TUNE_SL False, no LAB: nothing timed at import (C1 + SL modules built at import).
- Local: test_frozen routing OK (scored -> table), harness --set all --graph 78/78 PASS.
- Hypothesis: >= 1.718x (same choices as R3-1; v2 merge faster on verify). Submit candidate if it passes and is
  >= ~1.70x. If it fails or regresses: cand_r3a_frozen_v1.py (= checked v1 kernel + the same table + verify
  batch <= 16 guard) is the fallback (needs its own check).

**Orchestrator 02:53 UTC — returned check:** cand_r2d 6a246b9cfc5f4113 1.556× (passed).

**Orchestrator 02:23 UTC — returned check:** cand_r2a_frozen 8eb3f8034dbb426f **1.562×** (passed) — frozen submit lead (cand_r2c_lab 1.568× is TUNE/lab).

**23:52 UTC — attention_decode scored run 98d1f9661fc34e1d: 1.473× [1.451, 1.501], passed → KEEP; board rank 151 (overall board rank 439 with MoE/decode still pending).**

**Orchestrator 23:15 UTC — checks that returned after the agents were cut off by the session limit (~22:10 UTC):** cand_r2a b1c44eac8f354d78 **1.550×** · cand_r2b_lab bbe7e1bf2e994d0e **1.561×** · cand_r2c_lab ee9a0a2f45574865 **1.568×** (all passed). Still queued: cand_r2a_frozen 8eb3f8034dbb426f, cand_r2d 6a246b9cfc5f4113. Submitted cand_c1_frozen (1.473×) scored run 98d1f9661fc34e1d queued.

**ORCHESTRATOR 20:25 UTC — JUDGE THROUGHPUT (read before launching any check):** our whole team gets ONE judge slot every ~12 min (≈4.6 jobs/hour for all tracks together), strictly first-come-first-served by creation time, no cancel. ~26 of our jobs are queued now, so a check launched now starts around 02:00 UTC — after your stage deadlines — and every extra check also delays tomorrow's first results. From now on: launch a new check only if it is (a) the final verification of the exact frozen file you will propose for submission, or (b) one decisive experiment you cannot answer locally; at most ONE new check per track until the queue drains. Prefer folding experiments into checks you were going to run anyway. Record every pending job in NOTES.md so a later round can collect results; do not sit polling for hours — implement locally meanwhile, and return on time with pending job ids listed.**


**Orchestrator 19:50 UTC — Kimi's independent attention report is in: `../../dev/research/attention_kimi.md`. It agrees with Opus on the order: (1) FA3 hdim-128 two-KV-head view (your cand_r2a.py path; est. 1.65–1.70× overall, use only where it wins; it doubles nominal QK/PV MMA work); (2) custom verify kernel with two independent M=64 consumer warpgroups (one per KV head) + a producer WG sharing 128 B K/V gathers, native WGMMA, overlapped QK/softmax/PV — no doubled MMA work (est. ≈2.0×); (3) small-shape latency campaign on the 46×-weighted sliding layers and B1 full (fewer/cheaper split reductions, compact kernels — see Opus's SASS-size finding — fewer launches) for 2.3×+. Kimi: full decode (C1 ≈3.4 TB/s vs 3.75 gather ceiling) is NOT the main weakness; verify + small-shape latency are.**

**Orchestrator 19:30 UTC — submit candidate: `cand_c1_frozen.py` (== submission.py), check 9b50b8b9e0a14aef = 1.473× [1.451, 1.500], 16/16, content_hash verified (dev/okc_hash.py). Opus pre-submit review: clean (minors only). Kimi second-opinion review running → dev/research/kimi_review_attention_frozen.md.**

**Orchestrator 19:45 UTC — research (read before your next check):** `../../dev/research/attention_opus.md` (Kimi's attention_kimi.md arrives later). Only FA3 is callable for our exact case (flashinfer XQA needs page 16–128, flashinfer wrappers need host plan(), hpc = hdim 128/page 32–64/q_len≤4, FA4/trtllm-gen = SM100). Top items: (R1) FA3 'hyb128' for verify full (two KV heads viewed as one 128-dim head → 128 B rows; projected v16-full 197→110–130 µs, v32-full 382→215–260 µs, ≈+13–16% geo); (R2) sliding shapes dominate the remaining geo-mean (≈1% per µs on d1-sliding): our dec_kernel is 94–100 KB SASS and ver_kernel 124–125 KB — cold icache (+31 µs at 128 KB) is a prime suspect → SASS diet / specialised small kernels; (R3) native warp-specialised verify kernel (XQA SPEC_DEC: M=64 per KV head, FP8 QK wgmma, cp.async producer WG); (R4) DSMEM cluster combine for sliding/B=1.

Submit candidate: cand_c1_frozen.py (= submission.py), check 9b50b8b9e0a14aef = 1.473x [1.451, 1.500], 16/16 tests: VERIFIED frozen (19:33 UTC).
Checks used: 7 of 20 today (round 2: A b1c44eac, B bbe7e1bf, C ee9a0a2f, F1 8eb3f803). Best measured: check A b1c44eac8f354d78 = 1.550x [1.527, 1.573] (cand_r2a.py, TUNE=True); frozen version cand_r2a_frozen.py in check 8eb3f8034dbb426f (pending).

## 2026-10-23 ROUND 2 (agent restarted 18:46 UTC): plan and check log
Budget: 17 checks left at 18:46 UTC, minus 2 reserved for the fix stage = 15 for round 2 (9b50b8b9e0a14aef, the
freeze check, was already counted). Gap analysis on check 2 (load speedups d1 1.85, d16 2.01, d32 2.02, v1 1.19,
v16 1.08, v32 1.04): the verify loads are the loss. Full verify B16/B32 (16x weight, 197/382 us on FA3 at
1.7 TB/s) dominate the v16/v32 loads; sliding verify (46x weight, 19-30 us, 5 launches) dominates v1.
Ranked plan (expected geomean gain, which check tests it):
1. hyb128: FA3 with the two 64-dim kv heads viewed as ONE 128-dim kv head and a block-diagonal FP8 q
   ([q_h, 0] for group 0, [0, q_h] for group 1). FA3 then gathers each token's 128 B K and V rows once for
   all 16 heads x 8 tokens (M = 128 = its hdim-128 tile) instead of 64 B per head. Exact same math (zeros are
   exact in FP8). Expect full verify B16/B32 ~ 120/230 us -> +10-16% geomean. Check A (sweep vs current hyb).
2. C1-vf (cand_c3's f16 mma.sync verify kernel, never timed on H200) in the same sweep: sliding + full verify.
   0-8%. Check A.
3. Next verify kernel from check A's numbers (vf tuning or a wgmma kernel). Check B/C.
4. Sliding decode latency (K1 9 us kernel at B1 for 0.5 MB): in-kernel phase timing (globaltimer) as lab, then
   cut the chain. 3-7%. Check B/C.
5. Freeze the best verified table (TUNE=False) and give it its own check.

### Round-2 status and next-round ideas (written 21:00 UTC while B/C/F1/D queue; queue latency 75-95 min)
- Remaining gap by load (check A): d1 1.79, d16 2.02, d32 2.01, v1 1.21, v16 1.25, v32 1.27.
- Full verify B16/B32 (FA3-h128 at 2.2 TB/s, 161/296 us) is still the largest: a memory-bound kernel at 3.4 TB/s
  would be ~105/195 us (v16/v32 loads ~1.6-1.7x). mma.sync cannot do it (vf: issue-bound, 306/581 us). Needs a
  wgmma kernel (M=64 per kv head, 2 consumer warpgroups) fed by C1's 128 B cp.async gather ring; FP8 QK wgmma
  (K-major K tile as-is), PV either f16 wgmma with V converted in smem or FP8 with an smem transpose of V.
  Can only be tested on the H200 (sm_120 has no wgmma): build it as a lab experiment first.
- Sliding verify (46x weight, hyb 19.3/24.1/29.3 us): decv (check C) and K1/hyb split/RoPE variants (check D).
- Sliding decode: see check B's phase profile (merge, prologue, RoPE path).
- K1 with HPC=2 on verify is already the h128 formulation inside Triton (block-diagonal q [128, 128] x K^T, then
  P x V [N, 128] and the diagonal blocks). Cross-compiled for sm_90 (/tmp/ad_r2/k1_sass.py) it uses wgmma (static
  PTX: 13 wgmma, 60 e4m3 cvt, 64 bar.sync at BN 64 / 8 warps), yet check 1 measured K1 verify at 516 us (B32 full).
  So the Triton path is limited by its gather/convert pipeline, not by MMA. A wgmma kernel needs C1's gather ring.
- Judge queue at 21:27 UTC: 29 team jobs queued, about 1 finishing per 10 min; B/C/F1/D still queued.

### Check D (r2 #5): 6a246b9cfc5f4113 = cand_r2d.py, launched 20:24 UTC (PENDING)
- cand_r2d = cand_r2c (all B/C kernel changes, decv) with a sweep re-based on check A's winners (CHECKA):
  vf dropped (not competitive); h128 only for full verify B16/B32; FA3-64 hyb num_splits sweep on verify
  (sliding B1 0/2/4/8/16, B16 0/1/2/4, B32 0/1/2; full B1 0/32/64/128); K1 Triton verify configs on sliding verify
  (check 1 had K1 within 1.5% of hyb at sliding B1); decv; C1 decode chunk sweep; RoPE mode A/B on the top 4 per
  sliding shape. Prints the best per kernel kind.
- Purpose: the final per-shape table on the newest kernels (freeze candidate F2).

### Check F1 (r2 #4): 8eb3f8034dbb426f = cand_r2a_frozen.py, launched 20:21 UTC (PENDING): FROZEN check A table
- freeze2.py from check A's [table] (TUNE=False, no sweep runs). Plus untuned-verify routing: full layer, batch >= 8,
  hkv 2 -> h128 ns0 (A: ns0 within 0.5% of the best split count at B16/B32); else hyb ns0 as before.
- Local: test_frozen routing OK (scored -> table); harness all --graph OK; test_r2 mocked FA3 all 39 OK.
- Expect ~1.55x (= check A). Submit candidate if it passes.

### Check A (r2 #1): b1c44eac8f354d78 = cand_r2a.py = 1.550x [1.527, 1.573], 16/16 (TUNE=True), NEW BEST
- h128 wins full verify: B16 160.96 us judge (was 197.85, 1.27x vs SGLang), B32 295.98 (was 381.24, 1.31x).
  In-sweep: B16 h128 165.4 (ns16) / 166.0 (ns0) vs hyb 203.4; B32 299.9 (ns8) / 301.1 (ns0) vs hyb 386.9.
  Kernel profile: FA3 main 151.6 / 285.1 us (2.2 TB/s) + combine 6.6 + prepare 3.0-3.5 + pre/post ~1.8 each.
- h128 loses at batch 1 and on sliding: full B1 40.6 vs 35.0 (hyb), sliding B1 30.6 vs 24.3, B16 35.0 vs 28.8,
  B32 37.8 vs 34.6.
- vf (C1 f16 mma.sync verify) is NOT competitive: full B16 306, B32 581, sliding B1 43.7 us. Dropped.
- c3 dec_kernel vs c1: same (full B16 98.46 vs 99.04, B32 191.2 vs 191.5; sliding B32 c256 21.22 vs c512 21.63).
- Decode shapes unchanged within noise (sliding d1 11.15, full d1 19.24, d16 14.80/95.36, d32 17.36/186.13).
- Load speedups (from the judge table): d1 1.79, d16 2.02, d32 2.01, v1 1.21, v16 1.25, v32 1.27.

- cand_r2a = cand_c3 (C1 module with vf_kernel = f16 mma.sync verify, lazy-rescale dec_kernel) + h128 path +
  frozen-style routing (span check, untuned verify -> FA3 hyb). TUNE=True sweep: per scored shape the check-2
  winner, h128 at several num_splits (verify shapes + full decode), hyb ns0 (verify), C1 chunk sweep
  (dec_kernel for decode, vf for verify).
- Fixed a round-1 sweep bug before launch: vf keeps q in f16, but _self_check compared it against an FP8-q
  reference (err 0.073 > 0.03), which would have rejected vf AND cleared _C1_TRUST (no C1 anywhere). Now vf is
  checked against an f16-q reference (err 0.002).
- Local: test_r2.py --force h128:0 (mock FA3 asserting args, 128-dim/1-kv-head view) passes all 39 shapes;
  harness --set all --graph passes; default routing with FA3 mocked passes the 16 tests.
- Decides: h128 vs hyb per verify shape (expect full v16/v32 ~120/230 us vs 197/382), vf vs FA3 on sliding
  verify, c3 dec_kernel vs c1's on full decode (95.6/185.4 us in check 2).

### Check B (r2 #2): bbe7e1bf2e994d0e = cand_r2b_lab.py (= cand_r2b.py + lab_prof.py), launched 19:22 UTC (PENDING)
- cand_r2b = cand_r2a + latency fixes found with a local phase profile (lab_prof.py: thread 0 of each CTA writes
  %globaltimer/clock64 at phase boundaries of an instrumented C1 copy):
  1. merge_rows issued one L2 load per split serially (runtime-count loop, load -> fmax dependency): now U
     splits' (lse, o) loads go out together (U = 8 decode, 2 verify) with an online max. Locally the 16-split
     merge alone was ~3.6 us.
  2. dec/vf kernels: the first KV cp.async tiles are issued before the q-norm / new-token prologue (was after its
     __syncthreads), so KV latency overlaps it. inv_freq loads hoisted to kernel start; new_kv8 issues all its
     loads (qkv, cache_loc, inv_freq) up front.
  3. RoPE: fp32 sincosf/libdevice sin/cos use Payne-Hanek (global table -> cold-L2 DRAM trip; 32 B stack frame in
     SASS) for large angles (pos ~86K). Mode 2 reduces mod 2*pi in fp64 first (max err vs torch 1.2e-7 up to
     2^21). Applied to C1, K1 and the hybrid pre-kernel. The sweep A/Bs mode 1 (old) vs 2 per sliding shape
     (local GPU has 1/64-rate FP64, so only H200 can decide). Hypothesis: the hybrid _pre_kernel is 3.8 us on
     sliding vs 1.4 us on full in check 2 because of this.
- Lab: phase profile on H200 of C1 decode (sliding B1 c32/c64/c128, B16, B32, full B1) and vf verify.
- Local: all 39 shapes eager + graph pass; mocked-FA3 routing 16/16 tests; h128 forced 12/12 scored.

### Check C (r2 #3): ee9a0a2f45574865 = cand_r2c_lab.py (= cand_r2c.py + lab_prof.py), launched 19:32 UTC (PENDING)
- cand_r2c = cand_r2b + token-parallel verify ("decv", C1 kern 2): dec_kernel<VER> with grid.z = token j, so a
  verify block runs as L decode problems (16 rows = token j x 16 heads, both kv heads block-diagonal, 128 B rows);
  token j attends its own window [seq+j-2047, seq) plus new tokens 0..j from smem; split 0 of every token rebuilds
  the block's new K/V (all 4 warps), only token 0's CTA stores them; per-(request, token) merge + epilogue.
  Reuses the memory-bound decode kernel (no new MMA code); costs L x the KV reads from L2 (DRAM once).
  Sweep: decv chunks per verify shape (sliding B1 64/128/256, B16 256/512/1024, B32 512/1024/2048; full one each).
- Local: decv forced on every tp8 verify shape (tests, scored, nearby: edges, kv_scale, page 16/64, q_len 4,
  ctx 1, 1M) passes eager and graph replays; harness all --graph passes; mocked-FA3 routing 16/16.

## 2026-10-23: FREEZE cand_c1 -> cand_c1_frozen.py (check 9b50b8b9e0a14aef = 1.473x [1.451, 1.500], 16/16, PASSED)
- Result: per shape within noise of check 2 (sliding d1 10.46, full d1 18.74, sliding d16 14.60, full d16 96.33,
  sliding d32 17.25, full d32 185.94, verify 18.87 / 30.03 / 24.53 / 197.85 / 29.91 / 381.24 us). The FA3 routing
  of the untuned tp8/dp verify tests passed on the judge.
- Built with freeze.py from the [table] line of profiles/cand_c1.ae957740b3a744d3.log. The 12 scored shapes use
  check 2's winners exactly. TUNE, the sweep code and _sgl_replica are removed, so nothing is timed at import
  (C1 is still built at import). Kernels and runners are byte-identical to cand_c1.py.
- New heuristic for shapes outside the table (it does not touch the scored shapes):
  - Table entries apply only when the attended span is within 0.8-1.25x of the tuned one (sliding 2048, full
    83000). Before this, a full B16 decode at ctx 30K would get the 5120-token chunk and only 112 CTAs.
  - Untuned verify (L>1) with FA3 goes to hybrid ns0, which is FA3 as SGLang calls it plus our fused pre/post.
    Before, it went to C1's verify kernel, which is 1.7x slower than FA3 at B32 (644 vs 385 us), so nearby
    verify shapes would have run slower than SGLang.
  - Untuned tp8 decode goes to C1. Sliding: about 1 CTA per SM, which reproduces the C1 winners 128/256/512.
    Full: the fewest waves of 264 CTA slots with chunks of about 5K tokens, leaving room for each request's
    partial last split, sized from the page-table width.
  - dp heads decode still uses the K1 heuristic. Without FA3 (local), verify uses C1 as before.
- Local (5070 Ti): 16 tests, 12 scored, 11 nearby and 11 extra heuristic-branch shapes all pass, eager and graph
  replay. test_frozen.py confirms routing (scored shapes resolve to _TABLE). It also runs the H200 route (hybrid
  for untuned verify) through a mock FA3 that asserts FA3's argument types and shapes: all 39 pass.
- Backed up the starter as submission_starter.py; submission.py = cand_c1_frozen.py.
- Expect about 1.47x, same as check 2. Failure or a regression would mean the untuned-verify -> FA3 routing on
  the test shapes, or lazy first-call Triton compilation (no sweep warms it now).

## 2026-10-23: PLAN stage (no checks)
- Plan: PLAN.md. Fused single Triton kernel (W1 sliding, W2 full), hybrid FA3 fallback (W3), in-import sweep in each check.
- Local harness: harness_ad.py (`--set tests|scored|nearby|all|"<shape>"`, `--graph` replays fresh inputs, `--time` local CUPTI).
  The starter passes. Scored-shape bound is about 0.116 (the reference's own FP8-q error is about 0.040), so there is plenty of precision headroom.
- Local Triton 3.8 on sm_120: FP8 tl.dot at M=16/64 and FP8 PV are correct; acq_rel atomic last-CTA pattern compiles.
  Cross-compiling to sm_90 works (GPUTarget("cuda", 90, 32)): wgmma at M=64, mma.sync at M=16. Probe: /tmp/ad_probe.
- FA3 facts (sgl-attn f89bc230):
  - 64 B per-(token, head) cp.async gathers, kStages=2.
  - The dynamic split gives about 1 wave (114–128 CTAs) on full layers.
  - prepare + main + combine is 3 launches (2 on full-decode with metadata).
  - SGLang total is 9 launches per sliding call.

## 2026-10-23: IMPLEMENT stage
- cand_fused_v1.py = K1 (single fused Triton kernel; in-kernel norm/RoPE/FP8 store/new-token tile,
  split-KV with chunk mode, two-level tree combine with self-resetting counters, norm-gate epilogue) + hybrid
  (pre-kernel + FA3 + post-kernel) + import sweep (TUNE=True, H200 only).
- Local: 16 tests + 12 scored + 11 nearby pass (graph replays on fresh inputs too); every forced variant passes
  (test_variants.py). Sweep self-check error vs an FP8-q-matched torch ref is ~0.002 for every config.
- Locally (5070 Ti) K1 full B32 decode = 98% of the gather-only ceiling (842 vs 823 us).
- Check 1 submitted: cbdc008da7f841b5 (calibration + per-shape K1/hybrid sweep).

### Check 1: cbdc008da7f841b5 = 1.310x [1.290, 1.329], 16/16 tests (score 2875 us vs SGLang 3766)
Per shape, judge us (sglang -> ours), and what the sweep chose:
| shape | sglang | ours | x | choice |
|---|---|---|---|---|
| slide d1 | 20.56 | 10.25 | 2.01 | K1 h1/b32/c32/w8 (kernel 8.7 us GPU) |
| full d1 | 31.14 | 18.60 | 1.67 | K1 h2/b64/c320/w4/st3 |
| slide d16 | 26.75 | 14.84 | 1.80 | K1 h1/b64/c128/w4 |
| full d16 | 200.96 | 150.44 | 1.34 | K1 h2/b64/c5120/w4/st3 (2.17 TB/s) |
| slide d32 | 30.78 | 17.67 | 1.74 | K1 h1/b64/c256/w4 |
| full d32 | 384.21 | 292.12 | 1.32 | K1 h2/b64/c10240/w4/st3 (2.30 TB/s) |
| slide v1 | 22.90 | 19.19 | 1.19 | hybrid (K1 best 24.3 in-sweep) |
| full v1 | 36.42 | 30.14 | 1.21 | hybrid ns64 |
| slide v16 | 29.20 | 24.20 | 1.21 | hybrid (K1 42 in-sweep) |
| full v16 | 205.31 | 197.95 | 1.04 | hybrid ns4 (K1 268) |
| slide v32 | 34.29 | 29.52 | 1.16 | hybrid (K1 47) |
| full v32 | 390.58 | 382.59 | 1.02 | hybrid (K1 516) |
Load speedups: d1 1.88, d16 1.44, d32 1.38, v1 1.20, v16 1.08, v32 1.05.
Calibration (in-sweep, incl. ~4.8 us graph cost): gather ceiling on the d32-full pool is 128 B rows 3.69 TB/s (st3), 3.45 (st1);
64 B rows 2.29 TB/s. FA3 alone, full d32: 379 us (1.73 TB/s); SGLang total 393. So FA3 is bound by its 64 B gathers
plus its loop, and SGLang's 8 small kernels cost about 7-13 us per call.
Findings:
- K1 decode loop: 2.3 TB/s vs the 3.69 ceiling. Stages, BLOCK_N, warps and splits all landed within 1%, so the limit is
  structural. Suspects: cross-warp row reductions (M=16 puts warps along N), V fp8->fp16 through smem, and 3 CTAs/SM.
- K1 verify: compute/latency-bound (516 vs FA3 382 at B32) and uses 64 B gathers (HPC=1). Its in-kernel merge of
  M=64 partials (16 KB per split) is slow for sliding verify; nw=4 vs nw=8 differs by 16 us.
- K1 sliding decode: the latency chain (seq -> page table -> KV -> atomic -> merge -> atomic -> merge) is about 8.7 us of kernel.

## C1: CUDA kernels (load_inline) after check 1
Diagnosis from the check-1 PTX: K1's decode loop issues about 4,000 instructions per 64-token tile, about 62 per token
(320 ld.shared, 256 cvt.e4m3x2 and 7 bar.sync, from Triton's fp8 V -> fp16 B-operand path). At B=32 that is about
160 us of issue time, which explains the 2.3 TB/s plateau.
C1 (c1_dev/c1.cu, embedded in cand_c1.py) is tp8 only (Hq=16, Hkv=2), any page size and kv scale, L <= 8:
- One CTA per (split, request), both kv heads per CTA: 128-byte K/V rows via cp.async.cg into XOR-swizzled smem.
- QK: mma.sync m16n8k32 e4m3 (q E4M3 as FA3 does); K fragments via ldmatrix.x4.
- PV: mma.sync m16n8k16 f16. V fragments take 4 lds.32 + 4 prmt + 8 cvt per 16 tokens x 32 dims. A column
  permutation (n-tile j=4qq+r -> dim 32qq+4g+r) makes each thread's V bytes contiguous, and the C fragment then holds
  8 consecutive dims per thread.
- decode (L=1): 4 warps per CTA, each with its own token sub-range and online softmax (per-warp cp.async ring,
  __syncwarp only); block-diagonal q (rows 0-7 = kv head 0, rows 8-15 = kv head 1). About 12 instructions per token.
- verify (L<=8): 8 warps share each tile (one __syncthreads per tile); warp w = kv head w/4, tokens 2(w%4), +1.
  No FLOP waste.
- Split 0 handles the new tokens: norm/RoPE/quantize, store at cache_loc, and attend them from smem as an extra tile.
- Split merge: two-level tree (groups of GS) with self-resetting counters, then RMSNorm x sigmoid(gate) -> bf16.
- Bugs found and fixed before any check: a divergent full-mask shuffle in the new-token code (hung locally), and a
  verify smem overrun at ST=2.
- Local: all 39 shapes x 2 configs, eager and graph replay, pass (156/156). sm_90a ptxas: decode 162-164 regs, no
  spills; verify 128 regs, 8 B spill.
- Check 2 submitted: ae957740b3a744d3 (cand_c1.py, TUNE=True). Per shape it times C1 (chunk sweep plus stages/GS
  variants) against check 1's winner (K1 or hybrid) and picks the fastest. Untuned tp8 shapes get C1's default
  (about 2 CTAs/SM) only if no C1 config failed the sweep's self-check.

### Check 2: ae957740b3a744d3 = 1.469x [1.447, 1.491], 16/16 tests (score 2564 us)
- C1 decode, full layers: B16 95.6 us (2.10x vs SGLang 200.5), B32 185.4 us (2.07x vs 383.2). In-sweep 3.36/3.46 TB/s
  against the 3.75 TB/s gather-only ceiling: memory-bound, as the SASS count (26 instr/token) predicted.
- C1 sliding decode B32 20.6 us beat K1 (21.1); K1 still wins sliding B1/B16 (13.7/17.6 vs 17.6/18.0) and full B1
  (22.6 vs 25.4). Judge: sliding d1 10.57, d16 14.82, d32 17.26; full d1 18.82.
- C1 verify (ver_kernel) is slow: full B32 644 us vs FA3 385, so the hybrid kept all verify shapes (v1 1.19,
  v16 1.08, v32 1.04 load speedups). Cause from SASS: sm_90 has no native mma.sync e4m3, so ptxas converts both
  operands to f16 on every call. About 556 instr per warp per 32-token tile (139 per token per CTA), issue-bound.
- Load speedups: d1 1.85, d16 2.01, d32 2.02, v1 1.19, v16 1.08, v32 1.04.
Next: vf_kernel (c1_dev/c3.cu). It converts each fp8 tile to f16 once per CTA; warps read K via ldmatrix and V via
ldmatrix.trans; q stays f16 (finer than E4M3); all MMAs are native m16n8k16 f16. About 360 instr per warp-tile.
Local error on verify shapes is about 0.005 (vs about 0.08 with FP8 q).

**18:17 UTC — r7 lab check 4bb66d03a9734cba (problems/attention_decode/r7lab/cand_r7_wvlab.py = board cand_r4_frozen_d.py + import-time WGMMA full-verify fence lab, separate build; never submit).** Measures WV /d, /d/f, /d/b, /d/f/b, /d/t, /d/nf vs the board route (FA3 h128) on full verify B16/B32 (+B1), cold L2 graph replay, self-checked; also re-measures the board. Details/decision: h200/notes/attention_decode_lab_r7.md. Result: pending.
**18:25 UTC — r7 lab check 4bb66d03a9734cba RESULT: passed 16/16, 1.856x [1.829, 1.884] (= board re-measure; b33a05d0 1.852x, all shapes within +-0.5 us).** LAB (us incl. 4.7 graph): full v16 board h128 157.6 vs best WV s33/d/b 192.3 (+22%); full v32 h128 299.4 vs s16/d/b 379.1 (+27%); /nf (fences skipped) only -3% vs /d, /b = /nf, /t 2.1x slower; full v1 board WV s132/d 25.5 (lab build of the same variant 28.0). **Fence hypothesis refuted; WV does not replace FA3 at full v16/v32 -> board unchanged, WV full-verify B>1 parked until ncu on a rental (attention.nx.ncu.wv_force_v16).** Details: h200/notes/attention_decode_lab_r7.md.

## 2026-10-24 ROUND 8 (attention agent, 19:25 UTC-): WV full verify v16/v32 vs FA3 h128
Start: board cand_r4_frozen_d.py (1.852x). Budget 6 checks until 23:00 UTC. Sources: r8/wv8.cu (= board WV + template
VAR bits), dev/r8ad/mk_r8lab.py (board + appended import-time lab), r8/run_lab_local.py (local emulation dry run).
Analysis (sm_90a SASS of the board WV /d loop): ~477 dynamic instr per warp per 64-key tile (V^T conv ~114, softmax
~239, issue ~80), 34 MUFU + 32 F2FP (16 P pack + 16 V e4m3->f16) per warp-tile, no spills, no wgmma serialization.
r7 numbers -> 2376 cycles per CTA-tile per SM at fB16 (2 CTAs/SM) vs issue floor ~940 and XU (MUFU+F2FP at 16/clk/SM)
~1056; FA3 h128 1861 cycles per 64 keys per SM vs its XU ~768. Both ~42% of an XU bound; WV 1.4 us/tile with 1 CTA/SM
(fB1) says latency chain, not DRAM (3 tiles in flight = 7 us of slack).
**Check R8-1 (lab, cand_r8_lab1.py = board + lab, md5 ed90b9a5): hypothesis: WV is in-SM bound (XU + issue +
dependency chains), not load-bound.** Measures at fB16 s33 / fB32 s16 (cold-L2 graph replay, self-checked): /d,
/d/lazy (rescale o,l only when a row max grows > 6 log2 units: -34 FMUL, -2 MUFU per warp-tile), /d/intv (V
e4m3->f16 x 2^-8 by PRMT/SHF/LOP3/IADD: -16 F2FP, +47 ALU), /d/lazy/intv, and DIAGNOSTICS (wrong results by design):
LOADONLY (ring only), NOEXP (no MUFU), NOVT (no V^T conv), NOSOFT (P = S), NOVT/NOSOFT; plus PROF (clock64 phase sums
per tile of warp 0 / 4) for /d and /d/lazy/intv; the board route (FA3 h128) in the same run.
Decides: LOADONLY << /d -> compute-bound: the diag deltas rank the levers (MUFU vs V^T vs softmax ALU); LOADONLY ~ /d
-> the cp.async ring itself is the limit (then: producer warp / deeper ring). Any correct variant < board h128 at
v16 or v32 -> freeze it per shape (R8-2). Local emu: all correct variants err 0.00166 (= board), diag variants run.
**R8-1 RESULT 08cc367c8480413a (19:45-19:52 UTC): passed 16/16, 1.741x (board re-measure; noise), lab OK.** (us incl.
4.74 graph; log r8/profiles/cand_r8_lab1.08cc367c8480413a.log)
| fB16 s33 | board h128 164.5 (FINAL 165.1) | /d 180.4 (179.1) | /d/lazy 179.1 | /d/intv 186.3 | /d/lazy/intv 187.6 |
  diag: LOADONLY 122.3 | NOEXP 168.1 | NOVT 152.2 | NOSOFT 144.1 | NOVT/NOSOFT 128.3
| fB32 s16 | board h128 299.8 (298.6) | /d 341.1 (338.9) | /d/lazy 337.9 | /d/intv 355.2 | diag: LOADONLY 233.8 |
  NOEXP 320.2 | NOVT 286.1 | NOSOFT 280.1 | NOVT/NOSOFT 258.8
PROF (cycles/tile/WG, /d fB16): wait+sync 171 | issue 613 | QK issue + V^T + bar 838 | wgmma wait 51 | softmax 1162 |
PV issue 279 | sum 3115 (fB32 same within 2%).
Reading: the wv8 build is already closer than r7 measured (+8.5% / +13.5% vs h128, r7 +22/+27%). In-SM bound:
V^T conversion costs 28/55 us (B16/B32), softmax 36/61 (MUFU 12/21 of it), the ring alone 122/234. INTV (int unpack)
LOSES (+6/+14: ALU > F2FP); LAZY ~-1%. The cp.async issue phase is 20% of a tile (613 cycles for ~64 instr: LSU
throttle on 8-row x half-sector LDGSTS). Next (R8-2): FP8PV (no V conversion, byte transpose, PV k32 x2), FP8PV+LAZY,
+1 ring stage, poly-exp 25/50%, and a coalesced issue mapping (4 full rows per LDGSTS).
**Check R8-2 (lab, r8/cand_r8_lab2.py = board + lab, md5 5caa1432), launched ~20:05 UTC.** New wv8 bits: 512 FP8PV
(P -> E4M3 as FA3/SGLang, V^T stays fp8: per-WG in-smem byte transpose, 8 LDS.32 + 16 PRMT + 8 STS.32 per thread,
bank-conflict-free XOR-rotated rows, keys permuted to the wgmma A-fragment order; PV = 2 x m64n64k32 e4m3 RS; with
LAZY: TAU 3, POFF 5 so P <= 256), 1024 +1 ring stage (fits 2 CTAs/SM with FP8PV), 2048/4096 exp2 on the FMA pipe
for 25/50% of the scores (deg-3 poly, rel err 2e-4), 8192 COAL (each LDGSTS covers 4 whole 128-B rows; 2 keys/thread).
Local emu: every variant correct (f16 err 0.0017; fp8 0.0037-0.0098 vs the FP32 ref with E4M3 q; bound ~0.116).
Hypothesis: FP8PV recovers most of NOVT's 28/55 us (fB16/fB32) -> ~155/290 us, i.e. at or below h128 (165/299);
COAL cuts the 613-cycle issue phase; emu helps only if MUFU-bound (NOEXP was worth 12/21 us).
Plan: fB16 s33 + fB32 s16 x {1, 513, 517, 1541, 2565, 4613, 8193, 8705, 8709, 9733, 10757}; split sweeps (B16 16/24/48,
B32 8/12/24) for 517/8705/8709; PROF of 769 (fp8) and 8961 (fp8/coal). Decides: winner per shape (>3% under h128 in
FINAL re-timing) -> freeze into cand_r8_frozen_*.py with dev/r8ad/mk_r8freeze.py (R8-3).
**R8-2 RESULT 7f83279f18854b84 (19:56-20:04 UTC): passed, lab OK** (log r8/profiles/cand_r8_lab2.7f83279f18854b84.log).
fB16 s33: board h128 165.1 (FINAL 165.0) | /d 179.3 | fp8 179.4 | lazy/fp8 178.7 | lazy/fp8/st+1 181.6 | lazy/fp8/emu25
184.8 | emu50 189.2 | coal 180.6 | **fp8/coal 176.0 (FINAL 176.0)** | lazy/fp8/coal 182.6. Splits (other seed, board 164.0):
fp8/coal s16 177.1, s24 176.9, s48 175.9.
fB32 s16: board 301.2 (FINAL 300.0) | /d 340.5 | fp8 339.4 | lazy/fp8 338.5 | emu25 346.1 | emu50 355.8 | coal 341.1 |
**fp8/coal 331.6 (FINAL 331.1)**; splits (other seed; board h128 measured 455 there = outlier): fp8/coal s24 326.5,
s8 338.1, s12 343.5.
PROF fp8 (fB16): wait+sync 199 | issue 614 | QK+V^T+bar 907 | wgmma wait 47 | softmax 1183 | PV issue 137 (f16: 279).
Reading: **no WV8 variant beats FA3 h128 at full v16/v32 (best +6.7% / +9-10%)**. FP8PV gives nothing alone: the byte
transpose phase costs as much as the f16 conversion (907 vs 838 cycles) and the loop grew ~40 dyn. instr (address
rematerialization at the 128-register cap) while F2FP -16 and PV wgmma -2; COAL -1.5..2.5%; poly-exp LOSES (+3/+6%:
issue-bound, adding FMA-pipe work costs more than the MUFU it frees); LAZY ~0..1%. Diagnostics + PROF say the WG is
issue/latency bound across ~480 dyn. instr per warp-tile with 4 WGs per SM; a win at v16/v32 needs an FA3-style
rework (producer warp + mbarrier stages, Q in registers, 1 CTA/SM with 128-key tiles + intra-WG S double buffering),
not more variant bits. -> board keeps h128 at full v16/v32 (no freeze).
**Check R8-3 (lab, r8/cand_r8_lab3.py = board + lab), launched ~20:13 UTC: WV8 variants on the B1 verify shapes the
board already runs on its WV build** (full v1 = WV s132/d, judge 22.2 us; sliding v1 = WV s33/d/f, judge 10.6 us,
weight 46). With 1 CTA/SM (full) / 1 tile per CTA (sliding) these are latency-bound, so fp8 (shorter PV, no F2FP V),
coal (4 whole rows per LDGSTS) and lazy may cut the per-tile chain even though they did not help the throughput-bound
B16/B32. Plan: full B1 s132/s192 x {1, 5, 513, 517, 8193, 8197, 8705, 8709, 1025 (/d st+1), 9217, 1537, 9729};
sliding B1 s33/s17 x FUSE {3, 7, 515, 519, 8195, 8199, 8707, 8711}; repeats on a second seed; PROF of 257 / 8961.
Decides: a variant >= 3% under the board's own WV in FINAL on both seeds -> freeze it for that shape (R8-4/5 = frozen
file check); else WV8 is closed for this round.
**R8-3 RESULT 85d88615e8dc4e09 (20:11-20:19 UTC): passed, lab OK** (log r8/profiles/cand_r8_lab3.85d88615e8dc4e09.log).
full v1 (board WV s132/d FINAL 25.76 both seeds): wv8 fp8 25.18 / 25.09, fp8/coal 25.31 / 25.06, /d 25.79 / 25.44, lazy
and st+1 worse, s192 +3 us. sliding v1 (board WV s33/d/f 13.57 / 13.60): f/fp8 13.41 / 13.54, others >= board, s17 +2.5.
PROF fB1 /d: wait+sync 128 | issue 403 | QK+V^T+bar 624 | wgmma wait 31 | softmax 792 | PV 169 | sum 2146 cycles/tile.
-> fp8 gains 0.6 us (2.4%) at full v1 and 0.1 us at sliding v1: below the pre-registered 3% (+0.2% geo, inside the
judge's +-1.5%): no freeze. Softmax at B16 (1183 cycles, 4 warps/SMSP) ~= 4 x 34 MUFU x 8 cycles: the softmax phase is
MUFU-bound while the other phases leave MUFU idle; both WGs of a CTA run the same phase at the same time (CTA barrier).
**Check R8-4 (lab, r8/cand_r8_lab4.py, md5 below), launched ~20:30 UTC: XWG (16384) = WG1 runs its tile phases in a
different order (QK -> wait -> softmax -> load issue -> V^T -> PV) than WG0 (issue -> QK -> V^T -> wait -> softmax ->
PV), so one WG's MUFU-bound softmax overlaps the other's MIO-bound load issue / V^T.** Hypothesis: if the phases are
pipe-bound (MUFU vs MIO), XWG cuts the tile time toward max(phase sums) -> up to -15..25% at fB16/fB32. Plan: fB16 s33
x {1, 8705, 16385 xwg, 16897 fp8/xwg, 24577 coal/xwg, 25089 fp8/coal/xwg, 16389 lazy/xwg, 24581 lazy/coal/xwg}; fB32
s16/s24 x {1, 8705, 16385, 16897, 25089, 24581}; fB16 second seed s33/s24; full B1 s132 and sliding B1 s33 (FUSE) with
xwg; PROF 16641 / 25345. Decides: a variant >3% under h128 in FINAL on both seeds -> freeze per shape (R8-5), else
WV8 closed for this round.
6c849ee1c415c92275b5017cedbe89af  r8/cand_r8_lab4.py
**R8-4 RESULT 89a0f4a1e96c4a82 (20:23-20:30 UTC): passed, lab OK** (log r8/profiles/cand_r8_lab4.89a0f4a1e96c4a82.log).
fB16 s33 (board h128 164.0 / 164.2 FINAL): fp8/xwg 174.0 / 171.8 (best), fp8/coal/xwg 177.5 / 174.1, xwg 182.9, fp8/coal
178.9 / 174.3. fB32 (board 299.0): fp8/xwg s16 331.8, fp8/coal/xwg s24 334.8, fp8/coal s24 334.6. PROF xwg: softmax
1183 -> 989 cycles but PV issue 137 -> 566 (the reordered WG waits there); sum 3163 vs 3087 -> no per-tile gain.
full v1 (board WV 25.63 FINAL): **fp8/coal/xwg 24.67 (-0.96 us, -3.7%)**, fp8 25.12, /d 25.31. sliding v1 (board 13.60):
f/fp8 13.38, f 13.47 (same variant as the board, other build: build noise ~0.1 us).
**Conclusion: WV8 does not beat FA3 h128 at full v16/v32 (best +5% / +11%); closed for this round (needs an FA3-style
producer/consumer rework).** Full v1: fp8 variants beat the board's WV on every measured seed (fp8 -0.58/-0.67/-0.51
us, fp8/coal/xwg -0.96 us) -> freeze full v1 only.
**FREEZE cand_r8_frozen_a.py (md5 f465fa96)** = cand_r4_frozen_d.py byte-identical + a separate wv8 build compiled for
variant 25089 only (/d + FP8PV + COAL + XWG) + one table entry (False, 1, 8, 16, 2, 1) -> ('wv8', (132, 25089));
fallback to the board's WV if the wv8 build fails. Local: racecheck 0 hazards (emu: 25089, 8705, 16385, 16899),
25089 judge-like replays 121x on B16/B32 full verify (incl. kv_scale 1/64, edges, ctx 70K/95K) all PASS; PDL: wv8_merge
loads ws/wsl only after ACQBULK (gate rows before it are inputs). Expect full v1 ~ -0.9 us (judge 22.2 -> ~21.3), +0.3%
geo (inside the +-1.5% interval; judge per-shape time decides).
**Check R8-5 (frozen cand_r8_frozen_a.py, md5 f465fa96), launched 21:03 UTC.** Local r8/final_check.sh: [table] fB1L8:wv8/s132/v25089 (rest = board), harness all --graph ALL OK, stress 30 ALL OK, stress 120 all PASS (wv8 B1 coherent err 2.67e-2, ctx 100K edges 8.47e-2). Hypothesis: full v1 judge 22.2 -> ~21.3 us, every other shape = board within noise.
**R8-5 RESULT 4f2b53078a224cf9 (21:03-21:11 UTC): cand_r8_frozen_a.py = 1.8586x [1.831, 1.897], 16/16 PASSED, content_hash
MATCH (dev/okc_hash.py).** Judge us: full v1 **20.99** (board b33a05d0 22.00, 1c880d5c 22.17: -1.0..-1.2 us, as the lab
predicted); every other shape = board within noise (sliding d1 7.17, full d1 17.99, d16 9.36/94.33, d32 13.49/185.87,
sliding v1 10.02, v16 17.21/160.88, v32 25.85/296.44). Builds c1 45.0 / sl 38.3 / wv 37.3 / wv8 36.5 s.
-> cand_r8_frozen_a.py is the new best frozen file (+0.4% geo vs the board, inside the CI; per-shape gain confirmed).
**Check R8-6 (robustness lab, r8/cand_r8_rob.py = cand_r8_frozen_a.py byte-identical + import-time seed sweep),
launched ~21:15 UTC.** Motivation: R8-2 measured the board's FA3 h128 ns8 at **455 us** on one synthetic B32 seed (804;
FINAL 455.07 over 3x25 alternating replays, WV8 normal in the same entry) vs 299-301 on the other seeds -> a
held-out-data risk for full v32. Plan: full B32 x 8 seeds {board h128 ns8, h128 ns0/4/8/12/16/24, WV8 25089 s16/s24};
full B16 x 8 seeds {board ns16, h128 ns0/8/12/16/24/32, WV8 s33}. Decides: if h128 ns8 (or ns16 at B16) has slow
seeds that another ns (or WV8) does not, the next round freezes that route for full v32/v16 (no check left today).
**R8-6 RESULT b04798743e354161 (21:12-21:20 UTC): passed 16/16, 1.8647x [1.837, 1.899]** (= a 2nd judge sample of
cand_r8_frozen_a.py's kernel_fn: full v1 21.23 us vs board 22.00/22.17 -> the full v1 gain reproduces).
Seed sweep (log r8/profiles/cand_r8_rob.b04798743e354161.log; us incl. 4.8 graph; min/median/max over 8 seeds):
fB32: board h128 ns8 295.7/298.6/300.2 | ns0 296.4/298.8/301.2 | ns4..ns24 all 294-302 | WV8 25089 s24 323.1/331.0/332.3,
s16 330.0/333.6/335.4. fB16: board ns16 158.7/161.7/164.4 | ns0..ns32 158-166 | WV8 s33 171.0/172.6/175.0.
-> **no slow seed on 16 new seeds: the 455 us h128 sample in R8-2 does not reproduce; the h128 routes are robust and
FA3's split count is flat (+-1%). No change.** WV8 stays +7% (B16) / +11% (B32) behind h128 on every seed.
## ROUND 8 SUMMARY (21:25 UTC): 6/6 checks used, none pending. New best frozen file: **cand_r8_frozen_a.py**
(md5 f465fa96; checks 4f2b5307 1.8586x and b0479874 1.8647x, content_hash MATCH) = board + WV8 /d+fp8+coal+xwg on full
v1 only (judge 20.99 / 21.23 us vs 22.00 / 22.17). Full v16/v32 stay on FA3 h128: WV8 (fp8 PV, coal, lazy, poly-exp,
xwg, +stage) best +5..7% / +9..11%; next step there is an FA3-style producer/consumer WV rework (see
h200/candidates/attention_decode/round8/NOTE.md).

## 2026-10-24 22:15 UTC ROUND 9 DESIGN (prior-art angle, no checks): DESIGN_r9_prior-art.md
- WV9 = FA3 structure minus FA3's producer bottleneck: 1 CTA/SM, producer WG (page-table ring 2-4 tiles ahead +
  cp.async/mbarrier stages + FA3 LDSM.T/PRMT/STSM V transpose), 2 consumer WGs (one per KV head, M=64, QGMMA 64x128x32
  SS QK, FP8 RS PV, FA3 IntraWGOverlap), FlashMLA-style token-uniform split computed in-kernel, PDL merge (B>=2) /
  cluster DSMEM merge (B1), fused q/k norm/RoPE/new-K/V in producer warps. Predicted full v16/v32 110/210, sliding
  v16/v32 9/12, v1 8/13 -> 2.26 mid (2.09-2.39). Source reading: FA3 paged non-TMA loads the page table synchronously
  per tile with kStages=2 -> explains h128's 2.3 us/160-key tile (2.2 TB/s).
- Local sm_90a probe r9_prior_art/wv9_probe_sm90a.cu: consumer loop 417 SASS/warp/128-key tile (26 warp-instr/key vs
  WV8 ~60), 140 regs consumer / 38 producer, 0 spills, no C7514, QGMMA 64x128x32 + 64x64x32 RS.
- Riskiest: XU rate of MUFU + F2FP(e4m3 pack) (Table 5: float->16-bit 16 results/clk), 1-CTA/SM producer >= 3.4 TB/s,
  overlap efficiency at 2 consumer WGs/SM. First lab check (S0+S1) tests all three (microbench + LOADONLY + PROF).
- 22:12 UTC: Kimi CLEAN (dev/research/kimi_presubmit_attention_r8a.md) on cand_r8_frozen_a.py (check 1.859×). Held: not submitted (Berlin day over; +0.4% inside noise) — ask Yannic.

## 2026-10-24 ROUND 9 STAGE 1 (agent 22:25 UTC-, until 02:00 UTC): WV9 build + L1 lab
Base: cand_r8_frozen_a.py (md5 f465fa96, checks 4f2b5307 1.8586x / b0479874 1.8647x). Work dir r9/.
- r9/wv9.cu: WV9 kernel `wv9_kernel<BN, ST, NLD, MODE, VAR>`, 384 threads, 1 CTA/SM (setmaxnreg 56 producer / 224
  consumers; 168 at launch, balanced). WG0: loader warp 0 (+3 with NLD=2; all 4 with NLD=4 = LOADONLY only): page-table
  entries of tile k+2 loaded (coalesced LDG, 4/lane at BN128) while tile k issues; per row SHFL broadcast; cp.async 16 B,
  4 whole 128-B rows per warp-instruction, zero-fill past the end; Q tile before the ring (tracked by landed[0]);
  `cp.async.mbarrier.arrive.noinc landed[s]`. Warps 1-2: transposer (wv8's judge-proven FP8PV byte transpose,
  generalized to 16 units of 16 keys x 64 dims at BN128), fence.proxy.async, arrive full[s] (64 per-thread) + empty[s]
  (per warp). WG1/WG2: consumers (kv head each, M=64): QGMMA 64xBNx32 SS x2, softmax FP32, P E4M3 (x2^8), PV QGMMA
  64x64x32 RS x BN/32; MODE 0 SYNC / 1 OVL (FA3 IntraWGOverlap: QK(k)+PV(k-1) in flight, wait<1>, softmax, wait<0>,
  release k-1, rescale, pack). One barrier triple per stage; empty count 8 consumer warps + 2 transposer warps.
  Partials in wv8's ws/wsl layout + wv8's wv_merge (copied unchanged, PDL). VAR: 1 LOADONLY, 2 LOADVT (diagnostics),
  4 no consumer fence, 8 PROF (clock64 per role + globaltimer span).
- sm_90a ptxas (nvcc 13.4): 168 regs at launch, 0 spills in the loops (8 B spilled across setmaxnreg in the
  prologue), USETMAXREG DEALLOC 0x38 / TRY_ALLOC 0xe0, QGMMA 64x128x32 x2 + 64x64x32 RS x4 per tile (OVL),
  WARPGROUP.DEPBAR.LE 1 for OVL, ARRIVES.LDGSTSBAR in the loader. Fixes on the way: Q issue hoisted out of the loop
  (its addresses were spilled), loader addressing as base + immediates, transposer unit loop not unrolled (64
  hoisted store offsets spilled).
- r9/mk_r9lab.py -> r9/cand_r9_lab1.py (board byte-identical + appended lab), r9/test_wv9.py (emulation tests).

- Emulation (sm_120): the first emu list had BN128/ST1 with OVL -> deadlock by design (OVL holds stages k-1 and k):
  static_assert(MODE == 0 || ST >= 2) added; BN128 is emulation-tested in SYNC at ST1 only (2 stages = 105 KB > 99 KB
  on the 5070 Ti), OVL at BN64/ST3 (same OVL code, BN-generic).

### Check R9-1 (lab, r9/cand_r9_lab1.py = cand_r8_frozen_a.py byte-identical + import-time WV9 lab; never submit)
Hypotheses (pre-registered):
- H1 (R1, the main risk): ONE loader warp at 1 CTA/SM streams >= 3.3 TB/s (LOADONLY BN128/ST4 at fB16 s8 and fB32 s4,
  kernel alone, cold L2) vs the board's C1 decode on the same pool (~3.5 TB/s). If < 3.0: NLD=2/4 numbers decide the
  loader count; if all < 3.0, the ring (not the loader count) is the limit -> deeper stages / BN64 x 6.
- H2: the 2 transposer warps keep up: LOADVT within 5% of LOADONLY.
- H3: WV9 OVL BN128 s8 (fB16) / s4 (fB32) beats the board's FA3 h128 by >= 5% on both seeds (board ~157 / ~297 us incl.
  graph; prediction from DESIGN_r9 mid 112+4.7 / 215+4.7). SYNC slower than OVL by 10-30%.
- H4: sliding v16/v32 (BN64 OVL, s8/s4) beat the board's SL (~22 / ~30.6 incl. graph) by >= 3%; full v1 (s132) beats
  wv8 25089 (~25.7 incl. graph) by >= 3%.
- H5 (R2): XU microbench: e4m3x2 pack runs beside MUFU on sm_90 (mix time ~ max) or on it (~ sum).
- Decides: per-shape freeze (r9/mk_r9freeze.py) of every WV9 config that meets the rule in FINAL and FINAL2; PROF says
  which role binds (consumer wait vs loader wait vs transposer).
- Local before launch (r9/local_all.sh, one GPU lock): emulation test 82 config x shape cases OK (eager + 3 graph
  replays with fresh qkv each; incl. FUSE, L 1-8, pages 1/16/64, sliding, nt_=0 splits). Test artifacts: PROF variants
  "BAD" because the test passes ws as the prof buffer (PROF writes per-CTA counters there; the lab gives PROF its own
  buffer); FUSE kerr 4.2e-3 on one sliding shape (one E4M3 rounding flip from __sincosf vs torch cos; CACHE_TOL is
  8e-2, wv8's /f uses the same rope8 on the board). synccheck 0, memcheck 0. **racecheck: 570 errors (100 hazards
  shown, details cut by the script's tail) -> TO INVESTIGATE before any frozen file** (suspects: racecheck not modelling
  cp.async.mbarrier.arrive completion, or the per-warp elected empty arrive after __syncwarp). XU on sm_120: ex2 0.50
  warp-instr/clk/SM, e4m3x2 1.0, mix 0.74 (= separate pipes).
- **Check R9-1 launched 23:07 UTC: job 55158d1ec23e4c3e (r9/cand_r9_lab1.py md5 37b69267, lab1 source r9/wv9_lab1.cu;
  FUSE included, TU not).**
- After R9-1 launched (local): (1) TU (VAR 32) token-uniform split: grid = G CTAs, the requests' BN-tiles concatenated
  and cut into G equal ranges; a CTA may hold several requests (segment table computed by warp 0 from the fresh
  lengths; q ring of 2 slots with qempty barriers; consumers loop over segments; partial slots off_b + (c - cof(first
  tile of b)), off = prefix of per-request CTA counts, <= G + B slots; empty CTAs strictly inside a request's range
  write an empty partial). wv_merge v2 (p.tu_bn): recomputes n_b / off_b from the fresh lengths BEFORE
  griddepcontrol.wait (inputs only; SASS: only LDG.CONSTANT seq + the gate rows precede ACQBULK; ws/wsl
  LDG.STRONG.GPU after). B <= 32. Producer/consumer regs 64/216 for TU (loader segment cursors), 56/224 otherwise.
  (2) empty/qempty barriers now count PER-THREAD arrivals (256 consumers + 64 transposers; as CUTLASS PipelineAsync)
  instead of per-warp elected arrives. (3) geometry computed after setmaxnreg in each role (spills 0 in the non-FUSE
  loops; FUSE 32-40 B in WG0 only).
- r9/cand_r9_lab2.py (local, r9/local_all2.sh): emulation test 169 cases ALL OK (incl. TU with G=1..13 CTAs over 1-7
  requests -> up to 5 segments per CTA, PROF now with its own buffer, FUSE kerr < 0.02), lab dry run end to end
  (verify, FINAL, FINAL2, PROF), synccheck 0, memcheck 0. racecheck: every reported hazard is a cp.async (cp16) write
  vs a later LDS/ldmatrix read -> consistent with the sanitizer not following cp.async.mbarrier.arrive.noinc across
  threads (docs: async-copy race tracking covers commit/wait groups). Confirming with r9/local_race3.sh: a
  -DWV9_SYNC_LOAD emulation build (synchronous 16-B copies + plain mbarrier arrive) must give 0 hazards.
**R9-1 RESULT 55158d1ec23e4c3e (23:07-23:17 UTC): passed 16/16 (board re-measure), lab OK** (log
r9/profiles/cand_r9_lab1.55158d1ec23e4c3e.log). us incl. 4.70 graph:
- **full v16: WV9 s8 BN128 ST4 NLD2 OVL 134.43 / 136.45 (seed 2) vs board h128 162.11 / 163.49 = -17.1% / -16.5%;
  full v32: s4 NLD2 OVL 255.04 / 252.74 vs 300.22 / 296.96 = -15.1% / -14.9% -> both pass the 5% rule on both seeds
  -> FREEZE (F1).** err 0.0054-0.0078 (board 0.0065-0.0073). NLD1 variants ~250 / ~495 (loader-bound), s16/s8 ~+3.
- R1 (ring bandwidth, kernel alone, cold L2, fB16 s8 / fB32 s4; board C1 decode on the same pool 3.60 TB/s):
  LOADONLY BN128 ST4 NLD1 3.40 | NLD2 3.93 | NLD4 4.01 TB/s; ST3 NLD1 2.19; BN64 ST6 NLD1 2.77. LOADVT (+ the 2
  transposer warps) NLD1 **2.07** | NLD2 **3.87** -> one loader warp cannot issue fast enough once the transposer
  shares the MIO pipe (PROF NLD1: loader issue 4,648 cycles per 128-key tile); two loader warps reach C1's bandwidth.
- PROF fB16 NLD1 OVL (cycles/tile): consumers wait 2,928 | QK 375 | softmax+pack 1,767 | PV 33 (active 2,175);
  loader wait 73 | issue 4,648; transposer wait 3,792 | work 1,192. fB32 identical per tile.
- R2 (XU, H200): ex2 0.500 warp-instr/clk/SM (16 lanes/clk), e4m3x2 0.638, f16x2 1.45-1.78, mix (2 ex2 : 1 e4m3x2)
  0.744 -> the e4m3x2 pack runs BESIDE MUFU (mix time ~ max, not sum). XU floor per BN128 tile = 1,024 cycles.
- OCC: 1 CTA/SM; clusters of 2/4/8/16 co-resident: 66/30/15/7.
- sliding v16 / v32: WV9 (NLD1 only) 33.6 / 50.3 vs board SL 20.6 / 29.1 (+63% / +72%): loses; FUSE adds 2-6 us
  (warps 1-3 q prologue on the critical path). full v1: WV9 NLD1 s132 28.5 vs board wv8 24.7 (+15%).
- Reading: kernel time with NLD2 OVL ~124 us at fB16 vs ring-only (LOADVT NLD2) ~86 and consumer-active ~2,175
  cycles/tile (~86 us) -> loader and consumers do not overlap fully: in OVL the consumers hold stages k-1 (PV) and k
  (QK) so the ST4 ring has only ~2 tiles in flight. Next: decouple V^T from the K/Vraw stages (release K/Vraw after
  QK + transpose, V^T slots after PV) -> 5 K/V stages + 3 V^T slots in 216 KB; TU split (-~7% tail); NLD2 for sliding.
- Racecheck RESOLVED (r9/local_race3.sh on lab3 = lab2 + a -DWV9_SYNC_LOAD switch): the synchronous-copy emulation
  build (16-B ld/st + plain mbarrier arrive instead of cp.async + cp.async.mbarrier.arrive.noinc) gives **0 hazards on
  all 14 emulation configs x 2 shapes** (static/TU/FUSE/OVL/SYNC/NLD1/NLD2); the real cp.async build with
  --racecheck-memcpy-async no also gives 0. -> the protocol is race-free; the earlier reports are the sanitizer's
  async-copy tracking (cp.async completion signalled to another thread via mbarrier).
- **F1 FROZEN: cand_r9_frozen_a.py (md5 24a9dd62)** = r9/mk_r9freeze.py over the board cand_r8_frozen_a.py:
  full v16 -> wv9 s8 (BN128, ST4, NLD2, OVL), full v32 -> wv9 s4 (same config); one sm_90a instantiation
  (128, 4, 2, 1, 0); emulation equivalent (64, 3, 2, 1, 0) locally; fallback to the r8 board route per shape if the
  wv9 build fails or the shape is outside WV9's bounds. Expected judge: full v16 160.9 -> ~133, full v32 296.4 -> ~251
  (geo +4.7% -> ~1.94x). Local final checks (r9/final_check.sh) queued on the GPU lock.
### Check R9-2 (lab, r9/cand_r9_lab4.py = board + lab, plan r9/plan_lab4.py): two loader warps everywhere
Hypotheses: (1) TU (token-uniform, s132) beats the static split at full v16/v32 by ~5-8% (tail of the +-7.5%
agentic lengths); (2) SYNC NLD2 vs OVL NLD2 and BN64 NLD2 rank the consumer modes once the loader is fixed; NOFC
(no consumer fence) shows the fence cost; (3) NLD2 brings full v1 (s132) under the board's wv8 (24.7) and moves sliding
v16/v32 closer to SL (still expected to lose: few tiles per CTA, latency-bound); (4) PROF NLD2 says whether the
consumers or the ring now bind. Decides: F2 table (TU or static per shape; full v1 if >= 3% under the board).
**Check R9-2 launched 23:19 UTC: job c2081d82fb984d7f (r9/cand_r9_lab4.py md5 3f7b8dc3).**
- F1 local (r9/final_check.sh cand_r9_frozen_a.py, emulation-equivalent route (64, 3, 2, 1, 0) on sm_120):
  harness --set all --graph ALL OK; stress_route 30 (11 nearby shapes) ALL OK; stress 120 (12 WV9/neighbour shapes)
  running. sm_90a: (128, 4, 2, 1, 0) 0 spills, 12 QGMMA, USETMAXREG 56/224, ARRIVES.LDGSTSBAR; wv_merge: only the
  seq/gate input loads precede ACQBULK, ws/wsl (LDG.STRONG.GPU) after.
- After R9-2 launched: VTR (VAR 64): V^T in its own ring of 3 slots (vtfull/vtempty barriers), K/V-raw stages
  released after QK(k) + the transposer (consumers no longer hold two stages in OVL); BN128 ST5 + 3 V^T slots = 216
  KB (TU: 226 KB). Lab file r9/cand_r9_lab6.py (plan r9/plan_lab6.py; source r9/wv9_lab6.cu); local validation
  r9/local_vtr.sh on the identical-source lab5 queued. Also (stage 2, not in any lab yet): FUSE q prologue moved to
  the 256 consumer threads (named barrier 2) so FUSE works with NLD=2.
**R9-2 RESULT c2081d82fb984d7f (23:20-23:28 UTC): passed 16/16 (board re-measure 1.862x), lab OK** (log
r9/profiles/cand_r9_lab4.c2081d82fb984d7f.log; content_hash MATCH). us incl. 4.70 graph, FINAL / FINAL2 (2nd seed):
- full v16: SYNC NLD2 s8 132.32 / 134.18 vs board 163.36 / 163.74 (-19.0% / -18.1%); OVL/nofc 132.90 / 134.66; TU OVL
  s132 133.47; OVL 134.27 (screen); BN64 OVL 146.1. full v32: SYNC s4 248.93 / 247.23 vs 300.74 / 298.94 (-17.2%);
  TU OVL 249.66 / 244.67 (-18.2% on seed 2); OVL 253.4 (screen); BN64 277.5. -> with 2 loader warps SYNC ~= OVL ~= TU
  ~= no-fence (within 1-2%); SYNC is 1-2% ahead of OVL on both labs at full v32.
- **full v1: BN64 ST6 NLD2 OVL s132 21.82 / 21.54 vs board wv8 24.83 / 24.80 (-12.1% / -13.2%) -> FREEZE**; BN128 OVL
  22.30 / 21.98, SYNC 22.59; s66 27.5.
- sliding v16 / v32 / v1 still lose: best BN64 NLD2 OVL 29.9 / 43.0 / 16.5 vs SL 20.6 / 29.3 / WV-/f 13.5 (+45% /
  +46% / +20%). PROF sB16: 2.1 tiles per CTA, consumers wait 3,794 cycles per tile (latency-bound), kernel span 9.7 us
  of ~30 us raw -> the rest is the pre-kernel + merge nodes and launch chain; WV9 needs FUSE + an in-kernel (cluster)
  merge to compete there (L2). full d1 (L=1): 20.77 / 20.67 vs SL-full 19.55 / 19.42 (+6%) -> board kept.
- PROF NLD2 (cycles per 128-key tile): fB16 SYNC... (OVL prof) consumers wait 364 | QK 437 | softmax+pack 1,733 | PV 13
  (total 2,567) | loader issue 1,832 | transposer work 1,804; fB32 TU: wait 317 | softmax 1,781 (total 2,607); max CTA
  span 126.7 us at fB16 -> ~1.6 GHz under load. The consumers now bind (softmax ~1.7x the XU floor of 1,024): next
  levers are FA3-style inter-WG ping-pong (WG1 softmax while WG2's wgmma run) and poly-exp offload, not the ring.
- **frozen_b (cand_r9_frozen_b.py, md5 4a8212c5)** = board + wv9 (measured lab3/lab4 source r9/wv9_lab3.cu, built
  with R9_SRC=wv9_lab3.cu): full v16 -> s8 (128, 4, 2, 0, 0) SYNC, full v32 -> s4 SYNC, full v1 -> s132 (64, 6, 2, 1, 0)
  BN64 OVL. Fallback per shape = the r8 board route. Local final checks queued (/tmp/r9lab/final_b.log).
  Expected judge: full v16 ~131, full v32 ~247, full v1 ~18 -> ~1.97x (+6%).
- F1 local (r9/final_check.sh cand_r9_frozen_a.py): harness --set all --graph ALL OK; stress 30 ALL OK; stress 120:
  every route 0/121 bad (WV9 rows at fB16/fB32 incl. kv_scale 1/64, ctx 70K/95K edges/normal; err 0.029-0.090 vs the
  bf16-query reference, as wv8's 0.034-0.095).
### Check F1 (frozen cand_r9_frozen_a.py, md5 24a9dd62): full v16/v32 on WV9 OVL NLD2 (s8/s4)
Hypothesis: full v16 judge 160.9 -> ~133, full v32 296.4 -> ~252, every other shape = board within noise -> ~1.94x.
**Check F1 launched 23:30 UTC: job bfec3e8ce5f444aa (cand_r9_frozen_a.py md5 24a9dd62).**
- After F1 launched: consumer-side levers in r9/wv9.cu (source snapshot r9/wv9_lab7.cu): PP (VAR 256) FA3-style
  inter-WG ping-pong (named barriers 3/4: a WG issues its QK (+PV) only after the other WG issued; WG kv-head-1
  pre-arrives so WG0 goes first), PEXP (VAR 128) exp2 of 25% of the scores on the FMA pipe (wv8's ex2_poly, rel err
  2e-4), FUSE q prologue on the 256 consumer threads (named barrier 2; FUSE now works with NLD=2). sm_90a: all
  PP/PEXP/VTR/FUSE-NLD2 configs 0 spills. Lab r9/cand_r9_lab7.py (md5 44bfc8c2, plan r9/plan_lab7.py): full v16/v32 x
  {SYNC, OVL, PP-OVL, PP-SYNC, PEXP, PP+PEXP OVL/SYNC, VTR ST5, VTR+PP}, full v1 x {BN64 OVL, +PP, +FUSE, +PP+FUSE},
  PROF PP / PP+PEXP. Local validation r9/local_all7.sh queued (/tmp/r9lab/all7.log); frozen_b checks queued
  (/tmp/r9lab/final_b.log).
- CLM (VAR 512, stage-2 lever for sliding verify / B1): the request's splits form a thread-block cluster (grid
  (nsplit, B), cluster (nsplit, 1, 1)); after the last tile both consumer WGs sync (named barrier 5), write the
  partial (o [128][64] fp32 + lse) to the start of the ring, cluster barrier, CTA rank r merges rows r, r + ns, ...
  over DSMEM (mapa + ld.shared::cluster), RMSNorm(o v_scale) x sigmoid(gate) -> bf16 out, second cluster barrier; the
  producer warps join both cluster barriers. With FUSE (528) a sliding verify call is ONE node (the board's SL is one
  node; WV9 sliding was 3: pre-kernel + kernel + merge, ~15 us of the 30 us raw at sB16). Cluster sizes must
  co-reside at 1 CTA/SM: sB16 s4 (30 clusters of 4), sB32 s2 (66 of 2), sB1 s8/s16. Added to lab7 (regenerated
  before its local test started: r9/cand_r9_lab7.py md5 2ff83126).
**F1 RESULT bfec3e8ce5f444aa (23:31-23:39 UTC): cand_r9_frozen_a.py = 1.9431x [1.914, 1.972], 16/16 PASSED,
content_hash MATCH -> NEW BEST FROZEN (board 1.852, r8 1.859).** Judge us: **full v16 135.76 (board 160.88, -15.6%),
full v32 256.09 (296.44, -13.6%)**; every other shape = board within noise (sliding d1 6.97, full d1 17.99, d16
9.61/94.88, d32 13.45/185.93, sliding v1 9.65, full v1 21.31, sliding v16 17.10, v32 25.80). Profile fB16: wv9_kernel
121.2 us, _pre_kernel 1.9, GPU busy 135.6 (merge overlapped via PDL); fB32: wv9_kernel 232.7, busy 256.7.
Pinned h200/candidates/attention_decode/round9/40_r9_frozen_a.py.
### Check F2 (frozen cand_r9_frozen_b.py, md5 4a8212c5): + full v1 on WV9, SYNC at full v16/v32
Hypothesis: vs F1 (bfec3e8c): full v16 135.8 -> ~134 (SYNC ~1% faster in R9-2), full v32 256.1 -> ~251 (SYNC ~2%),
full v1 21.3 -> ~18.2 (BN64 OVL NLD2, -12/-13% in R9-2); every other shape = board -> ~1.97x (+1.5% over F1).
Local (r9/final_check.sh cand_r9_frozen_b.py): harness --set all --graph ALL OK; stress 30 ALL OK; stress 120 every
route 0/121 bad (WV9 SYNC fB16/fB32 incl. kv 1/64, ctx 70K/95K; WV9 BN64 OVL full v1 ctx 80K/100K-edges); sm_90a
build of the frozen source: 0 spills for (128,4,2,0,0) and (64,6,2,1,0).
**Check F2 launched 23:43 UTC: job c94d30f8ae544244 (cand_r9_frozen_b.py md5 4a8212c5).**

## ROUND 9 STAGE 1 HANDOFF (updated as results arrive; stage 1 ends 02:00 UTC 2026-10-25)
State
- WV9 (r9/wv9.cu; 384 threads, 1 CTA/SM: loader warps with a page-table ring + cp.async/mbarrier stages, 2 V
  byte-transposer warps, 2 consumer WGs with FP8 wgmma QK SS / PV RS) is correct on the H200 and beats the board at
  full verify B16/B32 (vs FA3 h128) and full verify B1 (vs wv8).
- Previous: cand_r9_frozen_a.py (F1) = check bfec3e8ce5f444aa 1.9431x [1.914, 1.972], 16/16, content_hash MATCH
  (full v16 135.76, full v32 256.09 us; all else = board). Pinned h200/candidates/attention_decode/round9/40_.
- **Best: cand_r9_frozen_b.py (F2: + full v1 on WV9 BN64, SYNC at full v16/v32) = check c94d30f8ae544244 1.9850x
  [1.955, 2.025], 16/16, hash MATCH** (full v16 133.62, v32 249.67, v1 18.10 us). Pinned round9/41_. Both frozen files:
  one wv9 build of the measured source r9/wv9_lab3.cu, fallback = the r8 route per shape.
- Not submitted (Yannic approves submits). Pre-submit review still needed for whichever is proposed (lessons 1-7:
  no wider weights; PDL merge loads only after ACQBULK (checked); racecheck via the sync-load build (0 hazards);
  span guards = board's 0.8-1.25; fallbacks to the board route; frozen, no lab code).
- Lab7 local (r9/local_all7.sh): emulation test ALL OK (every emulation config incl. FMASK, PP, PEXP, VTR, CLM (cluster
  <= 8), FUSE-NLD2 x 12 shapes, eager + graph replays), lab dry run end to end (FINAL/FINAL2/PROF; CLM sliding runs).
  Then only the row labels gained the new VAR tags (diff = the tags line) -> r9/cand_r9_lab7.py md5 below.
### Check R9-3 (lab, r9/cand_r9_lab7.py md5 5c0bee00, plan r9/plan_lab7.py, source r9/wv9_lab7.cu)
Hypotheses: (1) FMASK (mask-free interior softmax) cuts consumer time per tile by ~15-30% -> full v16/v32 -5..-10% vs
SYNC NLD2; (2) PP (ping-pong) staggers the two WGs' MUFU phases -> further -3..-8%; PEXP helps only if XU-bound;
(3) VTR ~0 now that consumers bind; (4) FUSE (consumer q prologue) takes ~1.5 us off full v1; (5) CLM + FUSE makes
sliding verify one node: sB16 s4 / sB32 s2 / sB1 s8 near or under SL / WV /f. Decides: F3 table (any config >= 3%
under frozen_b's route on both seeds).
  Lab7 sanitizers: sync-load racecheck 0 hazards (all emulation configs incl. PP, CLM clusters, FMASK, VTR, FUSE-NLD2), memcheck 0, synccheck 0.
  Then plan-only additions (sliding d16/d1/d32 with CLM+FUSE, full d1 with FUSE; diff = the _R9_PLAN line): r9/cand_r9_lab7.py md5 f6374def.
Knowledge (measured on the judge H200)
- One loader warp cannot feed WV9 once the transposer shares the MIO pipe (LOADVT 2.07 TB/s); two loader warps reach
  3.87-3.93 TB/s (C1 decode 3.60 on the same pool). With 2 loader warps the consumers bind (softmax ~1.7x the XU floor).
- XU: ex2 16 lanes/clk/SM; the e4m3x2 pack runs beside MUFU (mix time ~ max).
- SYNC ~= OVL ~= TU ~= no consumer fence at full v16/v32 (1-2%); SYNC slightly ahead at v32.
- SASS: the causal/window mask was if-converted into every tile (~230 of ~650 instructions per warp-tile); FMASK
  (VAR 1024) splits the softmax into a mask-free interior path (in R9-3).
- Sliding verify on WV9 = 3 nodes (pre + kernel + merge), kernel only ~10 us of 30 raw at sB16 -> CLM + FUSE (one node,
  cluster DSMEM merge) in R9-3.
- compute-sanitizer racecheck does not follow cp.async.mbarrier.arrive completion across threads; the -DWV9_SYNC_LOAD
  emulation build (plain mbarrier arrives) is the protocol check (0 hazards on every config so far).
Next steps (stage 2)
1. Collect F2 (c94d30f8) and R9-3 (lab7, to launch at 00:00 UTC on 10-25's quota) -> record per-shape winners.
2. F3 = mk_r9freeze.py (R9_SRC=wv9_lab7.cu) with every config that beats frozen_b's route by >= 3% on both seeds
   (FMASK/PP at full v16/v32, FUSE at full v1, CLM+FUSE at sliding verify/decode if they win); r9/final_check.sh
   (add sliding CLM shapes to the stress-120 list); exact-file check; pin round9/42_.
3. If CLM sliding loses: PROF the CLM kernel (span vs SL's), try BN64 + 2 CTAs/SM (needs <= 84 regs avg: likely not),
   or SL-style compact tiles; if FMASK/PP do not move full v16/v32, read ncu on the rental (consumer stall reasons).
4. Robustness/nearby lab (design L3): WV9 vs board on full verify B 8/24/40, ctx 40K/120K, page 16/64, kv 1/64, 8 seeds;
   if WV9 wins there too, route all full verify B >= 8 to WV9 (upstream value; reviewers rerun nearby shapes).
- SASS (sm_90a, consumer main loop per warp-tile): SYNC (128,4,2,0,0) 654 instr (MUFU 66, ISETP 131, FSEL 66 = the
  if-converted mask); FMASK (1024) loop holds both paths (938; MUFU 132) -> an interior tile runs ~400 instead of 654
  (-39%); OVL 663 / OVL+FMASK 947; PP adds 2 BAR; PP+PEXP+FMASK 1177 (MUFU 100: 25% of exp2 on FMA); BN64 OVL 391 ->
  FMASK 545 (both paths).
  + SYNC+FMASK+FUSE (128,4,2,0,1040) at full v16/v32 (diff = one cfg-list line + the plan line; sm_90a 0 spills in the consumer): r9/cand_r9_lab7.py md5 3865569f.
**F2 RESULT c94d30f8ae544244 (23:43-23:52 UTC): cand_r9_frozen_b.py = 1.9850x [1.955, 2.025], 16/16 PASSED,
content_hash MATCH -> NEW BEST FROZEN.** Judge us: **full v16 133.62 (board 160.88, -16.9%), full v32 249.67 (296.44,
-15.8%), full v1 18.10 (20.99, -13.8%)**; every other shape = board within noise (sliding d1 6.66, full d1 17.34,
d16 9.66/94.68, d32 13.72/183.04, sliding v1 10.12, v16 17.01, v32 25.99). Profile full v1: wv9_kernel<64,6,2,1,0>
12.3 us, wv_merge 5.2 (PDL-overlapped), _pre_kernel 1.2.
- Speculative F3 (r9/_spec_frozen_c.py, source r9/wv9_lab7.cu: full v16/v32 SYNC+FMASK, full v1 BN64 OVL+FUSE+FMASK, sliding v16 s4 / v32 s2 / v1 s8 CLM+FUSE+FMASK BN128 OVL) local final checks queued 23:53 (/tmp/r9lab/final_cspec.log) so F3's local gate is ready when R9-3 picks the configs.
**Check R9-3 launched 00:00 UTC 2026-10-25 (10-25 quota #1): job 2acd2b3032bc43ca (r9/cand_r9_lab7.py md5 3865569f).**

## 2026-10-25 ROUND 10 STAGE A (agent 03:15 UTC-, until 10:30 UTC): nearby robustness of WV9, prepare time, merge tail
Base: cand_r9_frozen_b.py (md5 4a8212c5, check c94d30f8 1.9850x). Work dir r10/. Budget 8 checks (both stages).
- Profile reading (c94d30f8 .txt): full v16 GPU busy 134.7 = pre 1.7 + wv9_kernel 120.3 + ~12.7 us after it; full v32
  250.1 = 1.9 + 226.0 + ~22 us; full v1 16.4 = 1.2 + 12.3 + 2.9. The tail scales with B, not with the ws bytes (~4.2 MB
  at all three): wv_merge runs one 256-thread CTA per ROW (grid B*L*16 = 2,048 at B16, 4,096 at B32) and WV9 holds the
  whole register file (168 x 384 = 64.5K regs), so no merge CTA can wait on a busy SM: after the main kernel the merge
  runs 2-4 waves of mostly idle 256-thread CTAs (only 8 x ncl threads load).
- r10/merge_t.cu (new kernel, namespace wv9t): same math and PDL contract, ONE WARP per row (8 rows per CTA, grid
  B*L*2 = 256 / 512 CTAs = one wave), lane = 2 dims, all <= 16 split loads in flight (ld.global.cg asm volatile after
  griddepcontrol.wait; only the gate row and v_scale before it), RMSNorm sum by 5 xor-shuffles. Used by a wv9 route
  whose config carries "t" (static split, ns <= 16, M2 built); else wv_merge.
- r10/mk_r10.py: frozen_b + (a) prepare: 5 load_inline builds -> 2 (M1 = C1 + SL + WV, M2 = WV8 + WV9 + merge_t;
  sources concatenated unchanged; C1 for sm_90a as decode o9i; separate builds as fallback), (b) merge_t in _run_wv9
  ("t"), (c) --routes-t puts "t" on fB16L8 / fB32L8. r10/mk_r10lab.py appends the nearby lab.
- Hypotheses for check R10-1 (lab, r10/cand_r10_lab1.py; scored routes = frozen_b's, old merge):
  H1 (merge): WV9 + merge_t beats WV9 + wv_merge by ~9-10 us at full v16 and ~17-19 us at full v32 (paired ratio
  >= 1.06 at both; geo +1.5-1.9% -> ~2.02x); also at B8 / B24 / B40 forced WV9.
  H2 (nearby): the file's WV9 routes are correct (0 bad replays) and >= 0.97x of the no-WV9 route at every guard edge
  (ctx 64K / 96K at B16/B32, 67K / 103K at B1), kv 1/64, fixed spread and mixed spreads (ctx 16.6K / 25.9K / 20K: many
  short requests) -- else tighten the guard for that class.
  H3 (widen): forced WV9 beats h128 / hyb at B8 / B24 / B40 / B2 / B4, ctx 50K / 100K, q_len 4 / 5 / 7, pages 16 / 64 by
  >= 5% -> widen the route to that class (upstream value; no scored change).
  H4 (prepare): "[m1] ... one module" + "[m2] ... one module" lines, build total ~80-90 s (was 195 s).
- Local before launch: sm_90a SASS of all 24 existing kernels IDENTICAL separate vs combined (r10/build_cmp.py,
  /tmp/r10_sass; C1 sm_90 == sm_90a too); local combined builds M1 24.2 s + M2 18.6 s vs 96.4 s for the five separate
  builds. merge_t SASS: only the gate LDG.E + v_scale LDG.E.CONSTANT before ACQBULK, ws/wsl LDG.E.STRONG.GPU after;
  first version (predicated loads, ptxas held 32 regs for full occupancy) serialized the partial loads behind the
  exponentials -> unconditional loads (index clamped, weight 0 past nsplit), templates MAXP 4/8/16 and
  __launch_bounds__(256, 2): all 2 x MAXP loads back to back (28/48/80 regs). harness --set scored --graph on
  r10/cand_r10_t.py (merge_t routes, emulation) ALL OK. CPU smoke of the lab's input generator OK (all 30 shapes).
  The lab's GPU dry run (r10/local_all.sh) was still queued on the local GPU lock at launch.
- **Check R10-1 launched 03:34 UTC: job 9f39922078d24989 (r10/cand_r10_lab1.py md5 2f5cde22; base cand_r10_base.py
  md5 ec6234f0 = frozen_b routes + M1/M2 + merge_t unused by routes).**
- **R10-1 RESULT 9f39922078d24989 (03:37-03:44 UTC): passed 16/16, 1.9656x [1.936, 2.003] (routes = frozen_b; noise vs
  c94d30f8 1.985: full v16 133.71, v32 250.10, v1 18.43, every shape within +-3%). Combined builds WORK on the judge:
  "[m1] C1 + SL + WV ... 40.4s", "[m2] WV8 + WV9 + merge_t ... 31.6s" = 72 s of builds (was 195 s: c1 45.3 + sl 38.7 +
  wv 37.1 + wv8 36.6 + wv9 37.0). LAB: every shape failed at its first reference check -- MY BUG: the lab's synthetic
  qkv was 2560 wide instead of 2304 (q 1024 | k 128 | v 128 | gate 1024), so the gate slice did not reshape. All
  captures (board / WV9 / merge_t / diag / no-WV9 routes, 30 shapes) had succeeded before that. Lesson: the CPU smoke
  test checked the generator's shapes but not the qkv width; a CPU mock of the whole loop (r10/mock_lab_cpu.py:
  graphs/events faked, routes replaced by a torch reference that stores the new rows) now runs before a lab launch.**
- Also found while reading: the base file's _self_check ignores k_scale / v_scale (fine for its own labs at scale 1,
  wrong for kv_scale 1/64 shapes) -> the r10 lab uses _lab10_check (scales applied).
- New lever (R9-2 re-read): WV9 sliding verify lost to SL (29.9 / 43.0 vs 20.6 / 29.3 in-sweep at B16 / B32) with
  wv_merge, whose tail at B*L*16 one-row CTAs (80 regs + 11 KB smem: 3 per SM -> 5 / 10 waves) is ~11 / ~20 us there:
  with merge_t WV9 BN64 OVL might reach ~21 / ~23 in-sweep -> sliding v32 -20% (geo +1%), v16 ~tie.
- Check R10-2 (lab-3, r10/cand_r10_lab3.py md5 6919ad54; base r10/cand_r10_t.py md5 13b97b95 = frozen_b + M1/M2 +
  merge_t ON at fB16L8 / fB32L8). Same hypotheses H1-H4 as R10-1 plus H5: sliding verify on WV9 + merge_t (BN64 OVL /
  BN128 SYNC, s8/s4 at B16, s4/s2 at B32, s16/s8 at B1) vs SL n6/w16, n7 and wv /d/f; >= 5% under SL on 2 seeds ->
  route. Scored part = the merge_t routes (expect full v16 ~124, v32 ~232 us). Mock run (CPU) of the full loop OK.
  **Launched 03:46 UTC: job 41c942ba86d041fe.**
- 03:52 UTC (orchestrator): Kimi CLEAN on cand_r9_frozen_b.py (dev/research/kimi_presubmit_attention_r9b.md).
- **R10-2 RESULT 41c942ba86d041fe (03:48-03:58 UTC): passed 16/16, 2.0055x [1.975, 2.040] = NEW BEST CHECK (scored part =
  cand_r10_t.py: frozen_b + M1/M2 + merge_t at full v16/v32). Judge: full v16 123.39 (c94d30f8 133.62), full v32 230.78
  (249.67); all else = frozen_b within noise. Builds [m1] 49.1 s + [m2] 38.0 s = 87 s (slow node). Lab 207 s, 0 bad
  replays in total (every replay of every variant reference-checked, 24-100 fresh-input replays per shape).**
  (paired ratio = route / variant; us incl. ~4.5 graph overhead; log r10/profiles/cand_r10_lab3.41c942ba86d041fe.log)
  - H1 CONFIRMED: merge_t vs wv_merge paired x1.081 / x1.088 at full v16 / v32 (124.6 vs 134.9, 230.1 vs 250.2); the
    main kernel alone (diag, no merge) is only 2.3% / 1.1% under merge_t -> the merge tail is now ~3 us. Same at every
    nearby B16/B32 shape (x1.07-1.11), B8 s16 (x1.04), B24 s5 (x1.08), B40 s3 (x1.13).
  - H2 guard edges / kv 1/64 / fixed spread: WV9 routes 1.30-1.32x faster than h128 (fB16 c64/c96, fB32 c64/c96, kv),
    B1 1.11-1.18x faster than wv8 (c67/c80/c103). **MIXED spread (many short requests): WV9 static split LOSES to h128:
    fB16 ctx 16.6K 83.8 vs 68.6 us (h128 x1.20 faster), ctx 25.9K 125.0 vs 96.0 (x1.30), fB32 ctx 20K 207.5 vs 149.6
    (x1.37)**: the longest request (up to 4 x ctx) sets the time of its ns CTAs while the other SMs idle; FA3's grid
    (more CTAs than SMs) rebalances. Estimated vs SGLang (FA3 64-dim ~1.26-1.30x slower than h128): 0.94-1.03x.
    B1 mixed: tie with wv8 (15.9 vs 15.5). The span guard cannot tell mixed from agentic (same shapes) -> fix = TU
    (token-uniform split, VAR 32: G CTAs share the batch's tiles evenly) with a TU-aware merge_t.
  - H3 widen (all agentic / fixed, all 0 bad): forced WV9 beats the file's route everywhere it is not used: B2 hyb
    x1.47, B4 hyb x1.47, B8 h128 x1.38 (mt), B24 x1.30, B40 ctx 50K x1.30, B16 ctx 100K x1.30 / 50K x1.34, B32 ctx 100K
    x1.30, q_len 4/7/5 x1.29-1.31, page 16 x1.25, page 64 + kv 1/64 x1.19, B1 ctx 50K / 120K vs hyb x1.55 / x1.58.
    -> widen only together with TU (the mixed-spread loss would widen too).
  - H5 sliding verify on WV9 + merge_t: **B32 BN64 OVL s4 x1.221 vs SL n7 (24.6 vs 30.0)**, B24 s5 x1.287, B40 s3 x1.78,
    B32 mixed x1.21; B16 s8 x0.987 (tie: keep SL), B8 x0.96 (keep SL), B1 x0.80 (keep wv /d/f). Without merge_t WV9
    sliding is 0.69-0.70x (the old diagnosis "sliding verify loses on WV9" was the merge tail).
- **F-c = cand_r10_frozen_c.py** (r10/mk_r10.py --routes-t --sliding-wv9 over frozen_b): M1/M2 combined builds (separate
  builds as fallback), merge_t on full v16/v32 (s8 / s4 BN128 SYNC), sliding verify B32 -> WV9 BN64 OVL s4 + merge_t
  (table entry), untuned sliding verify 24 <= B <= 40 -> WV9 BN64 OVL s(128 // B) + merge_t; every sliding WV9 route
  needs merge_t (_mt_ok(): M2 built and serving WV9), else the r8 SL route (lesson 6). No lab code.
  Hypothesis: full v16 ~123.4, full v32 ~230.8 (R10-2), sliding v32 25.97 -> ~20.5 us (lab x1.22); every other shape =
  frozen_b -> ~2.02-2.04x. Local gate (r10/final_check.sh: harness all --graph, stress x60 incl. sliding B24/B28/B32/B40
  WV9 routes, fallback-without-M2 test, sanitizer on merge_t) queued on the local GPU lock at launch.
- **F-c RESULT c1916cebcba54bb8 (04:03-04:09 UTC): cand_r10_frozen_c.py (md5 e0f8a48c) = 2.0150x [1.985, 2.045], 16/16
  PASSED, content_hash MATCH (file + pin h200/candidates/attention_decode/round10/50_r10_frozen_c.py) -> NEW BEST FROZEN
  (frozen_b c94d30f8 1.9850).** Judge us: full v16 123.61 (133.62), full v32 230.47 (249.67), **sliding v32 20.74
  (25.99, -20%)**; all else = frozen_b within noise (sliding d1 7.27, full d1 17.96, d16 9.54/95.08, d32 13.71/186.1,
  sliding v1 9.95, full v1 18.03, sliding v16 17.19). Builds [m1] 39.7 s + [m2] 31.3 s; whole run 367 s (frozen_b 498 s).
  Profile full v16: wv9_kernel 118.8, merge_t<8> overlapped, GPU busy 123.3 (was 134.7); full v32 busy 234.1 (250.1).
  Local gate (r10/final_check.sh) still queued on the local GPU lock.
- TU fix for the mixed-spread loss: r10/merge_t.cu += merge_tu<8> (warp per row; recomputes request b's TU slot range
  (off_b, n_b) from the step's lengths exactly as wv9::tu_scan, inputs only before griddepcontrol.wait; merges n_b
  partials in chunks of 8 with all chunk loads in flight and a running max; sm_90a 64 regs, loads after ACQBULK);
  wv9m_launch(..., seq, window, tu_bn). mk_r10.py --tu-cfgs adds X(128,4,2,0,32) / X(128,4,2,1,32) (TU SYNC / OVL,
  both judge-run in R9-2 with wv_merge) to WV9_CFGS (emulation twins (128,1,2,0,32) / (64,3,2,1,32)); sm_90a: 168
  regs, no stack; the existing kernels' SASS unchanged. --tu-routes would put fB16L8 / fB32L8 on TU s132 + merge_tu.
- Check R10-3 (lab-4, r10/cand_r10_lab4.py md5 0c69b985; base r10/cand_r10_tu.py md5 6e032e90 = F-c routes + TU
  configs compiled). Hypotheses: H6 TU SYNC/OVL s132 + merge_tu within +-1.5% of static s8/s4 + merge_t at the scored
  fB16/fB32 (agentic); H7 at mixed spreads TU >= 1.2x faster than static and faster than h128 (fB16 ctx 16.6K/25.9K,
  fB32 ctx 20K/30K, B8/B24/B4 ctx 20K mixed); H8 TU (or static) beats h128 / hyb on the widening classes (B2/4/8/24,
  q_len 4, page 64 + kv, ctx 50K / 100K). Decides: F-d routes (TU at B16/B32 if H6+H7; widen full verify B2..32 to TU if
  H8 on agentic AND mixed). CPU mock of the loop OK. **Launched 04:10 UTC: job 287858ae68a64c40.**
- **R10-3 RESULT 287858ae68a64c40 (04:11-04:18 UTC): passed 16/16, 2.0384x [2.008, 2.075] (scored part = F-c's routes:
  a second sample of F-c: full v16 122.91, v32 229.73, sliding v32 20.38, sliding v1 9.74). LAB: every shape failed
  (UnboundLocalError) -- MY BUG: the TU branch of _run_wv9's new merge condition read `batch` before it was assigned
  (static configs short-circuit past it, so F-c is unaffected: F-c's line has no TU branch). The CPU mock replaced
  _lab10_run, so it never ran _run_wv9. Fixed (data["config"]["batch"]); new mock r10/mock_lab_cpu2.py runs the
  file's own _choice / _run_wv9 / _wv9_ok with fake CUDA modules that assert their argument lists and write the torch
  reference (it exercises the merge_t / merge_tu launch plumbing). Two lab bugs in a row: both were Python-level and a
  deeper mock would have caught them; the local GPU queue (15 jobs) is why the labs ran without a GPU dry run.**
- **Check R10-4 (= R10-3 relaunched with the fix: r10/cand_r10_lab4.py md5 a138907e, base r10/cand_r10_tu.py md5
  3a45ee2b), hypotheses H6-H8 as above. Launched 04:20 UTC: job 67d1cefb8e754528.** Checks used on 10-25: 5 of 8.
- **R10-4 RESULT 67d1cefb8e754528 (04:21-04:29 UTC): passed 16/16, 2.0270x [1.997, 2.057] (scored part = F-c routes, a
  3rd sample: full v16 123.18, v32 230.68, sliding v32 20.16). Lab 100 s, 0 bad replays.**
  - H6: TU + merge_tu vs static + merge_t at the scored shapes: **TU OVL x1.021 (fB16, 121.5 vs 124.3) and x1.046
    (fB32, 220.0 vs 230.0)**; TU SYNC x1.006 / x1.030. Edges (TU SYNC): c64 x1.004, B32 c96 x1.034, B32 kv x1.029, B16
    fixed spread x0.977 (equal lengths: static is already balanced).
  - H7 mixed spreads: TU is **1.87-2.77x faster than static** (fB16 ctx 16.6K 42.6 vs 82.7 us, 25.9K 53.6 vs 122.3,
    fB32 20K 67.2 vs 208.1) and 2.6-4.1x faster than h128 (this draw: 109 / 160 / 275 us); fB32 ctx 30K (outside the
    guard, board h128 395 us) TU 95.9 (x3.87).
  - H8 widening: TU vs h128 B8 x1.35 (mixed x1.74), B24 x1.40 (mixed x3.59), B16 q_len 4 x1.33, page 64 + kv x1.19,
    ctx 50K x1.32, B32 ctx 100K x1.35. At B <= 4 static is better than TU (merge_tu walks ~33-66 partials per request
    in chunks): B4 static s32 x1.50 / TU x1.37 (mixed x1.29 / x1.07), B2 static s64 x1.49 / TU x1.11.
- **F-d = cand_r10_frozen_d.py** (r10/mk_r10.py --sliding-wv9 --tu-ovl-cfg --tu-ovl-routes --widen over frozen_b):
  F-c + full v16/v32 on TU OVL s132 + merge_tu (WV9 configs compiled: the 2 frozen + TU OVL (128,4,2,1,32));
  full-layer verify outside the table on WV9 (tp8, q_len 2-8, pow2 pages, any span): B1 BN64 OVL s132 + wv_merge,
  B2-4 BN128 SYNC s(128 // B) + wv_merge, B5-32 TU OVL + merge_tu (needs M2, else h128 / hyb as before); B > 32 and
  dp heads unchanged (h128 / hyb). Sliding as F-c. sm_90a: M2 kernels SASS-identical to the R10-4 lab build; frozen_b
  kernels unchanged. CPU route mock (r10/mock_routes_cpu.py, fake CUDA modules) on 14 verify shapes incl. every widened
  class: ALL OK. The judge's 16 tests now hit WV9 at "batch 2, ctx 100000, full, q_len 8, page 1" (s64 static),
  "batch 4, ctx 6000, full, q_len 8, edges" (page 64, s32 static), "batch 1, ctx 1048576, full, q_len 8" (BN64 s132).
  Hypothesis: full v16 ~121.5, full v32 ~220 (lab), all else = F-c -> ~2.03-2.05x (F-c samples 2.015 / 2.038 / 2.027).
- **F-d RESULT 4a2709e25cba491b (04:36-04:42 UTC): cand_r10_frozen_d.py (md5 614f41d1) = 2.0338x [2.003, 2.064], 16/16
  PASSED (incl. the widened WV9 routes at tests B2 ctx 100K, B4 page 64 edges, B1 ctx 1M), content_hash MATCH (file +
  pin h200/candidates/attention_decode/round10/51_r10_frozen_d.py) -> NEW BEST FROZEN.** Judge us: **full v16 121.13
  (F-c 123.61), full v32 222.32 (230.47)**, sliding v32 20.38; all else within noise (sliding d1 7.36, full d1 17.58,
  d16 9.83/95.07, d32 13.67/186.89, sliding v1 9.95, full v1 18.19, sliding v16 17.16). Profile: full v16 wv9_kernel
  <128,4,2,1,32> 116.8 + merge_tu 11.5 (overlapped), busy 123.4; full v32 217.3, busy 222.5. Builds 48.8 + 38.3 s
  (slow node); whole run 389 s. Checks used on 10-25: 6 of 8 (stage B keeps 2).
- Local gate F-c (r10/final_check.sh, log r10/profiles/local_final_c.log, 04:48 UTC): harness --set all --graph ALL OK;
  stress default nearby x30 ALL OK; stress x60 (judge-like: capture once, fresh inputs + reference check every replay)
  on 19 shapes incl. every F-c WV9 route (full v16/v32 static + merge_t incl. kv 1/64, edges, mixed; B1; sliding B24 /
  B28 page 16 / B32 / B32 page 64 + kv / B32 mixed q_len 5 / B40) ALL OK 0/61 bad; fallback with M2 removed: sliding B32
  -> sl/n7, B24 -> sl/n6, full B16 -> wv9 + wv_merge, all PASS; sanitizer on merge_t memcheck 0, synccheck 0,
  racecheck 0.
- **Local gate F-d (log r10/profiles/local_final_d.log, 04:55 UTC): the TU OVL + merge_tu routes FAIL in local graph
  replays (bad 1/31 .. 40/61 on every full B16/B32 shape, harness nearby B24 ctx 60K), everything else ALL OK (B1,
  sliding WV9 routes, SL, fallback without M2, sanitizer 0). Cause (by reading): _run_wv9 passes merge_tu the
  LOGICAL BN (c[0] = 128) while the local emulation build runs the remapped config (_cid9: BN128 OVL -> BN64 ST3), so
  merge_tu recomputes the TU slot ranges with the wrong tile size (off-by-one CTA ranges, worse with mixed lengths).
  On sm_90a _cid9 is the identity (BN 128 in both): the judge path is consistent, which matches 0 bad in ~400 checked
  TU + merge_tu replays (R10-4) and the F-d exact check. Fix (r10/mk_r10.py): tu_bn = _cid9(c) & 255 (identical value on
  sm_90a). Test copy r10/cand_r10_d_fix.py (md5 7d84808a, = F-d + the fix) queued locally (/tmp/r10_dfix.log: stress x40
  on the 8 failing shapes, harness all --graph, sanitizer incl. TU cases). F-d stays the best CHECKED file; the next
  freeze must include the fix (its only effect is on non-sm_90 builds).**
- Stage-B lab prepared (NOT launched; 2 checks left for stage B): **r10/cand_r10_lab5.py** = r10/mk_r10lab5.py over
  r10/cand_r10_e_prer.py (= F-d + the tu_bn fix + r10/pre_r.py: `_pre_kernel_r` used by every WV9 route). _pre_kernel_r
  = the same math as _pre_kernel (bit-identical by construction: same expressions, same order) with every scalar input
  (cache row, scales, position, inverse frequencies) loaded first together with the q/k/v rows, and the RoPE partner
  from a reshape/split of the loaded rows instead of a second, permuted load (sm_90 PTX: 24 global loads instead of 70,
  no scalar 16-bit loads, half the trig code). Lab: per shape the route with _pre_r vs the same route with _pre
  ("wv9pre0") vs the pre-kernels alone (diagpre / diagprer), sliding B32/B16/B24/B8/B1 + q_len 4 / page 16 + kv /
  ctx 3K and full B16/B32/B1. Hypothesis: sliding pre 4.8 -> ~1.5-2 us (sliding v32 20.4 -> ~17.5 us, and WV9 then
  beats SL at sliding v16), full pre 1.8 -> ~1.2. CPU mocks OK. Gate before launching: /tmp/r10_pre_r.log must say
  ALL IDENTICAL.
- r10/test_pre_r.py (local, 05:16 UTC): _pre_kernel_r vs _pre_kernel ALL IDENTICAL (q8 bytes + the whole K/V caches)
  on 6 shapes (sliding B32 / B1 / B16 page 16 kv 1/64 q_len 4 / B3 page 64 mixed q_len 7; full B32; full B2 page 64 kv).
- **Check R10-5 (lab-5, r10/cand_r10_lab5.py md5 068ed944; base r10/cand_r10_e_prer.py md5 9e72a75e = F-d + tu_bn fix
  + _pre_kernel_r on every WV9 route) launched 05:17 UTC: job ff0698abd61f4c26 (7th check of 10-25; 1 left for stage B).** Hypotheses as in
  the lab-5 entry above; decides F-e = mk_r10.py --sliding-wv9 --tu-ovl-cfg --tu-ovl-routes --widen --pre-r
  [--sliding16-wv9 if WV9 s8 + _pre_r beats SL n6/w16 at sB16 by >= 5% (and at sB16 q_len 4 / page 16 / ctx 3K)].
- **R10-5 RESULT ff0698abd61f4c26 (05:18-05:24 UTC): passed 16/16, 2.0351x [2.005, 2.066] (scored part = F-d + tu_bn
  fix + _pre_kernel_r: sliding v32 18.78 us (F-d 20.38); full shapes unchanged: v16 122.33, v32 223.30). Lab 17 s,
  0 bad replays.** Pre-kernel alone (us incl. ~4.5 graph): sliding (RoPE) 9.63 -> 7.84 (-1.8 us) at B32, 9.31 -> 7.68
  at B16, 8.70 -> 7.39 at B1; full (no RoPE) 6.24 / 6.46 / 5.98 -> 6.37 / 6.43 / 6.18 (= noise). Profile sliding v32:
  _pre_kernel_r 3.1 us (was 4.8). In the routes: sB32 x1.079, sB24 x1.081 vs the same route with _pre_kernel; full
  B16/B32/B1 x1.00. **Sliding B16: WV9 s8 + merge_t + _pre_r vs SL n6/w16 x1.072 (20.10 vs 21.47); q_len 4 x1.074,
  page 16 + kv 1/64 x1.052, ctx 3K x1.079** (>= 5% everywhere); B8 x1.025 (keep SL); B1 WV9 still loses (x0.85-0.90).
- **F-e = cand_r10_frozen_e.py (md5 a744eec3, UNCHECKED, pin round10/52_r10_frozen_e_UNCHECKED.py)** = mk_r10.py
  --sliding-wv9 --tu-ovl-cfg --tu-ovl-routes --widen --pre-r --sliding16-wv9 = F-d + tu_bn fix + _pre_kernel_r on every
  WV9 route + sliding verify B16 (table) and 16..40 (untuned) on WV9. Expected vs F-d: sliding v32 20.4 -> ~18.8,
  sliding v16 17.2 -> ~16.0 (lab x1.072) -> ~+0.6% -> ~2.04-2.05x. Everything in it was judge-run in R10-5's scored part
  except the B16 sliding routes (judge-run as lab variants: 0 bad in 180 checked replays). Local gate queued
  (/tmp/r10_final_e.log). Its exact-file check is the LAST check of 10-25: left to stage B (after the local gate and
  the review).
- **Orchestrator 05:25 (late-build-failure prepare rule) -> r10/sim_prepare.py** (CPU: fake clock, fake load_inline that
  charges each build its judge slow-node time x factor (m1 49.1, m2 38.4, c1 45.3, sl 38.7, wv 37.1, wv8 36.6, wv9 40.0 s
  + 5 s of import) and then succeeds or raises late). Worst case over factors 1.0 / 1.12 / 1.15 / 1.30 x {no failure,
  M1, M2, both, both + every separate build}: **frozen_b 262 s (5 separate builds, x1.30; 232 s at x1.15) -- under 300;
  F-c / F-d 333 s at x1.15 and 376 s at x1.30 when BOTH combined builds fail late (normal path 106 / 119 s)** -- over
  300 in that double-failure case (attention has no prepare() hook and the judge reports no prepare_s for it, but the
  rule is kept). Fix in F-e: `--admit` (r10/admit_patch.py): `_IMPORT_T0` at the top, `_admit(name, slot)`: a build
  starts only if elapsed + 1.35 x its slow-node estimate <= 270 s; mandatory first (M1 -> C1 / SL / WV if M1 failed ->
  M2 -> WV8 / WV9 if M2 failed); a skipped build sets its slot's err (routes fall back as for a failed build; no lazy
  build later). Simulated F-e worst case **250 s** (x1.30, M1 fails late -> M2 / WV8 / WV9 skipped -> h128 / r4 WV / SL
  routes); normal 106-119 s.
- **F-e re-frozen: cand_r10_frozen_e.py md5 ebc0f6f2** (= the a744eec3 version + --admit; pin round10/52_..._UNCHECKED.py).
  All CUDA source strings byte-identical to F-d's (checked by AST: same SASS as the judge-checked F-d build); Python
  diff vs F-d: _IMPORT_T0, sliding B16 table entry + rule 16..40, tu_bn fix, _pre_r in _run_wv9, the pre_r and admit
  blocks, _init build order with admission. Local gate (final_check.sh) and the F-d fix test still queued.
- **tu_bn fix CONFIRMED locally (r10/profiles/local_dfix.log, 05:35 UTC; r10/cand_r10_d_fix.py = F-d + fix):** stress x40
  on the 8 shapes that failed (full B16/B32 agentic / kv / edges / mixed, B24 ctx 60K, B8 page 16 mixed q_len 5) ALL OK
  0/41 bad; harness --set all --graph ALL OK; compute-sanitizer with TU + merge_tu cases (B5 / B3 page 16 / B12 /
  B1 page 64 / B32 ctx 150): memcheck 0 errors, racecheck (merge kernels) 0 hazards.
- **Local gate F-e (md5 ebc0f6f2; r10/profiles/local_final_e.log, 06:05 UTC): ALL OK** -- harness --set all --graph
  (tests + scored + nearby, eager + graph replays); stress default nearby x30; stress x60 judge-like on 19 shapes incl.
  every F-e WV9 route: full v16/v32 TU OVL + merge_tu (agentic, kv 1/64, edges, mixed ctx 20K/25K) 0/61 bad, B1 s132,
  sliding B16 WV9 s8 + _pre_r (page 1 and page 64 + kv 1/64 edges: the new route), sliding B24/B28 page 16/B32/B32
  page 64 + kv/B32 mixed q_len 5/B40; fallback with M2 removed PASS (sliding -> SL, full B16 -> TU + wv_merge);
  compute-sanitizer memcheck 0 / synccheck 0 / racecheck 0 (merge kernels). Forced build-failure test queued
  (/tmp/r10_inject.log).
- **Check F-e (exact file cand_r10_frozen_e.py md5 ebc0f6f2), 8th and last check of 10-25 (stage B: none left today;
  F-e is the file any review should read).** Hypothesis: full v16 ~121-122, full v32 ~222-223, sliding v32 ~18.8,
  sliding v16 17.2 -> ~15.8-16.0 (lab x1.072), all else = F-d -> ~2.04-2.05x (F-d 2.0338, R10-5 base 2.0351); the
  "[m1] / [m2] built as one module" lines, no "[prep] ... skipped" line.
- **Forced build failures on F-e (r10/fail_inject.py, log r10/profiles/local_inject_e.log, local GPU):** M2 fails ->
  WV8 / WV9 built separately, 14 shapes (12 scored + B8 mixed full verify + B24 sliding) PASS eager + graph; M1 and M2
  both fail -> five separate builds, 14/14 PASS. Deadline 0 (every build skipped) -> Triton K1 routes: sliding /
  full d1 PASS, then the K1 verify path failed under graph capture locally ("operation not permitted when stream is
  capturing"): pre-existing board fallback code, reachable only with no CUDA build AND no FA3 (on the judge FA3 takes
  verify: hyb), and the admission always admits M1 first (t ~ 5 s) -> not a practical path; noted, not changed.
- **F-e RESULT 5ac71a4903ea4d8e (06:07-06:13 UTC): cand_r10_frozen_e.py (md5 ebc0f6f2) = 2.1023x [2.071, 2.149], 16/16
  PASSED, content_hash MATCH (file + pin round10/52_r10_frozen_e.py) -> NEW BEST FROZEN.** Judge us: sliding v16 15.68
  (F-d 17.16; lab predicted ~16.0), sliding v32 19.10 (20.38), full v16 119.68, full v32 220.05, sliding d1 7.18, full d1
  17.34, d16 9.62/91.45, d32 13.52/179.79, sliding v1 10.13, full v1 18.38. The decode-full C1 shapes are code-identical
  to every earlier check and drew ~4% fast here, so the clean gain over F-d is ~+0.7% (paired) and ~1.3% of this
  sample is draw. [table] sB16L8:wv9/s8/bn64/st6/ld2/ovl/mt as intended; no "[prep] ... skipped" line.
- Stage A closed 06:20 UTC (all 8 of this round's checks used; nothing pending). Ideas for the B1 latency shapes, none
  built (each needs one lab check; profile numbers from 5ac71a49 / c94d30f8):
  * full v1 (18.4 us = pre 1.1 + WV9 s132 BN64 12.2 + wv_merge tail ~2.9 + node costs): a B1 merge with 4 warps per row
    (33 partials per warp, all loads in flight, 4-way smem combine instead of wv_merge's 32-step serial reduce by 8
    threads) ~-0.5-1 us; WV9 PDL-launched after the pre-kernel (loader does griddepcontrol.wait before the Q tile and
    the tile holding the new rows; page-table + old K/V tiles may stream earlier) ~-0.5-1.5 us; together ~+0.3-0.6% geo.
  * full d1 (17.3 us vs GPU busy 13.4: sl_kernel 10.9 + sl_merge 2.5, no overlap shown): find where launch_dependents
    sits in sl_kernel and whether sl_merge (16 CTAs, 132 partials each, serial reduce) starts late; nsys on the rental.
  * sliding v1 (10.1 us = wv /d/f s33 6.1 + wv_merge 2.6; WV9 variants lose 0.85-0.90x even with _pre_r): a one-node
    design remains the only big lever (+5.8% at the floor); the CLM attempt (WV9 + cluster merge) was 1.9x slower, so
    start from the r4 WV /d/f kernel (2 CTAs/SM, FUSE) + a 33-CTA-cluster-free merge, not from WV9.
- 08:37 UTC (orchestrator): Opus + Kimi CLEAN -> cand_r10_frozen_e.py SUBMITTED 89cbcc512f12446b (check 2.102x, board 1.852).
- 08:45 UTC: scored 89cbcc512f12446b cand_r10_frozen_e.py 2.089x [2.058, 2.121] passed -> KEEP; attention rank 95.
- 15:35 UTC (orchestrator): Opus + Kimi CLEAN, Yannic approved -> cand_r10_frozen_fp.py SUBMITTED d5d5790440d34a73; if it scores < 2.0893, withdraw old row 89cbcc512f12446b.
- 15:43 UTC: scored d5d5790440d34a73 cand_r10_frozen_fp.py 2.049x [2.018, 2.079]; withdrew old row 89cbcc512f12446b (2.089) as approved -> hardened file is the row (rank 116).
