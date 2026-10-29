# bf16 config mini-batch

2026-10-29. KernelLab GO (29x). Flushed at 09:23Z as `0592-nw-grok-bf16-aa`, `0593-nw-grok-bf16-r128`, `0594-nw-grok-bf16-un32`. The box copies are the md5s in the table below. Do not submit any of these files. `cand_aa.py` is lab-only and is not a judge baseline.

Local `cand_r128.py` was edited after that sync. Job 0593 ran the flushed file `0571f4a7f731745efaf22798918bcfa8` (the log prints that md5). The re-run file is `9e4f7200d9c5427d85e58eb37b340568`: `_pick` compares id 1 to id 0 on random bf16 x (CPU seed `20261029 + arm`, relative L2 ≤ 1e-4, row ≤ 5e-4), and `orig_prepare` is `globals()["rw__prepare"]`. That file ran as `0606-nw-grok-bf16-r128b` (`job_r128b.sh`, one module per process). Result below. No okc check.

## Box results (0592–0594, rc 0)

Scored with `ours_net_ns / baseline_ns`. All 30 checks passed on every json. No okc check.

**0594 un32, counted 0.** The screen verified all five points on both repeats and kept the incumbent `R=64 WK=4 split=1` (128 CTAs). Every alternative was slower in both orders. Best alternative was `R=64 WK=2 split=2` at combined medians 1.0601 and 1.0592. Box unpooler m=32 stayed the same kernel: 15.808 / 15.696 µs (ratio 1.0071) and 15.520 / 15.536 µs (ratio 0.9990). Same-run unchanged medians were 1.0023 and 1.0052 (30 shapes). That shape does not clear the unchanged median by 3%.

Prepare against the 260 s file deadline: no `prepare deadline` line and no `skip v18`. Candidate `[hyb-sum]` was `ours_s=3 v18_s=5 prep=13` then `ours_s=3 v18_s=1 prep=10`. Judge `prepare_s` was 13.3 s and 9.8 s. Baseline prepares were 2 s. The slowest full prepare is 13 s, about 247 s under the deadline, and r12 never approached the 220 s v18-skip.

**0593 r128, not a measurement of S.** Both repeats printed `[hyb] v18 arm failed (UnboundLocalError: cannot access local variable 'rw__prepare' ...)`. Adopt was 0/30, so the candidate was r12 and the baseline was v18. Router m=128 net was 7.792 / 6.544 µs (1.1907) and 7.632 / 6.208 µs (1.2294). Router m=256 was 9.488 / 8.384 µs (1.1317) and 9.616 / 8.528 µs (1.1276). Same-run unchanged median, the three r12 shapes only, was 0.9908 and 1.0027. Counted 0. Do not cite these ratios as the S=16 / S=8 result.

**0592 A/A is not a same-kernel control on the v18 shapes.** The renamed candidate adopted 27/30 (`prep=90` then `prep=10`, both under 260 s). The frozen baseline in the same process then failed `router small launch failed: 912` (`CUDA_ERROR_INVALID_CLUSTER_SIZE`) and adopted 0/30, on both repeats. The three shapes that stayed r12 on both sides have unchanged medians 0.9973 and 0.9933. The all-shape median 0.8956 is v18 versus r12. `summarize.py --aa` now takes the same-kernel lean (min of the two repeats), which on these jsons is 0.9933.

## Box results (0606 r128b, rc 0)

`0606-nw-grok-bf16-r128b`, 2026-10-29T10:16:29Z–10:21:11Z (282 s). Log md5s: `cand_r128.py` `9e4f7200d9c5427d85e58eb37b340568`, `cand_aa.py` `273b861d`, frozen `ff4ddc0f`, `split_ab.py` `575bbcbe`. Both arms adopted the frozen 27 shapes on every prepare and every timing process. No `v18 arm failed`, no 912, no `UnboundLocalError`. All 30 checks passed. Score jsons: `dev/bf16_cfg/results/aa2_r1.json`, `aa2_r2.json`, `r128b_r1.json`, `r128b_r2.json`. No okc check.

**A/A is a same-kernel control.** All 30 kernel names match on both repeats. Same-kernel medians are 0.9845 and 1.0054. The lean used below is the min, 0.9845.

**The screen kept launch id 0.** Id 1 (m128 `rwdl_128_launch_t<64,16,...>`, m256 `rwdl_256_launch_t<64,8,...>`) matched id 0 on random x every time: m128 rel 1.384e-06 row 1.564e-06, m256 rel 1.328e-06 row 1.503e-06. Occupancy was 7 and 15. The adopt rule is both order-medians ≤ 1 and the combined median ≤ 0.95. Timing-process screens, which chose the kernel that was timed:

| repeat | arm | even | odd | combined | pick |
|---|---|---|---|---|---|
| r1 | 128 | 1.4447 | 1.4570 | 1.4447 | 0 |
| r1 | 256 | 1.3485 | 1.2834 | 1.3165 | 0 |
| r2 | 128 | 1.4993 | 1.5277 | 1.5096 | 0 |
| r2 | 256 | 1.2582 | 1.3150 | 1.2645 | 0 |

Prepare-only screens agreed (m128 combined 1.5138 / 1.4968, m256 1.3316 / 1.2823). Id 1 was slower in both orders on every process. Slowest r128 prepare was 15.9 s, then 9.1 s, against the 260 s deadline.

**Judge ratios are the incumbent kernels.** Timed names match on both arms: `rwdl_128_kernel<64, 8, 8, 1, 2, 1>` and `rwdl_256_kernel<64, 4, 8, 0, 2, 3, 1, 0>`. Same-run unchanged medians (30 shapes) are 0.9894 and 0.9965. Bar per repeat is min(that median, 0.9845) = 0.9845. The 1% readout bar is 0.99 × 0.9845 = 0.9746. `summarize.py` has no 1% margin; this margin is applied by hand.

| shape | r1 µs | r1 ratio | r2 µs | r2 ratio | ≤ 0.9746 both | kernels |
|---|---|---|---|---|---|---|
| router m=128 | 6.784 / 6.432 | 1.0547 | 6.800 / 6.832 | 0.9953 | no | same |
| router m=256 | 8.352 / 8.480 | 0.9849 | 8.448 / 8.480 | 0.9962 | no | same |

Counted 0. A same-kernel row does not count, and neither shape is 1% under the bar on both repeats. Do not retry these two launch ids.

## 912 is a harness artifact

The frozen board file is fine on the judge. The judge loads one module in the candidate process. 912 showed up only in `judge_replica --vs`, which prepares the candidate and the incumbent in one process.

v18's small-router host is `rr_small_t` inside a `_zsrc` payload (one occurrence). It does:

```
static bool configured=false;
if(!configured){
  cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
  cudaFuncSetAttribute(fn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  configured=true;
}
```

The return value is ignored, and `configured` is set either way. The same one-shot pattern is in the other cluster launchers. The A/A copy only renames the `load_inline` extension (`aa0_`). The CUDA symbol `rr_small_kernel<MT,S,WK>` stays the same, so both modules register that name in one process. In 0592 the first module (the A/A copy) adopted 27/30, including router m=16, and the second module (the frozen file) then failed `router small launch failed: 912` on both repeats.

The re-run does not patch this guard and does not edit the frozen blob. `dev/bf16_cfg/split_ab.py` runs each arm in its own process. Before any timing process starts, both prepares must print the same adopt set as `HYBRID_ADOPT` (27 shapes). A mismatch, a `v18 arm failed` line, or n=0 aborts the job and writes no score json. Timing is a fresh process per arm so only one module is resident. `--order cand-first` and `--order base-first` are the two repeats. Do not read a `--vs` json from this lane as like-for-like unless both `[hyb-sum]` lines show the same n=27 adopt list.

Base is `dev/r13_hybrid/cand_r13_hybrid_frozen.py`, md5 `ff4ddc0f19ab57cd4e536f549a01ca25`. The v18 blob literal is unchanged. Sha pin `_HYB_V18_SHA = 111630ff363e5988ca57f28434a2e1a7e9c1d524079c64727b52c6aa287dcb44` is checked before the patch. First line of each candidate is `# okc: problem=muse_bf16_proj`. MIT notice for Nathen Fernandes v18 stays.

| file | md5 | what it changes |
|---|---|---|
| `dev/bf16_cfg/cand_r128.py` | `0571f4a7f731745efaf22798918bcfa8` | router launch id 1 only |
| `dev/bf16_cfg/cand_un32.py` | `2a7cf8f0cd22af370b17c3e507694be2` | unpooler d32 m32w sweep |
| `dev/bf16_cfg/cand_aa.py` | `273b861d4f89ae3662d2a0a85e018f19` | `aa0_` on every `load_inline` name |

## Router: 192 KiB in flight per SM

Do not use the desk check's "127 GB/s per active SM". That figure is one m256 CTA's traffic (524288 B hi+lo + 262144 B x = 786432 B) divided by ~6.2 µs. It is the CTA's average rate, not a per-SM feed ceiling.

Weights alone, the way KernelLab recomputed it: 8.39 MB / 6.1 µs / 64 SMs = **21.5 GB/s per SM**, **1.38 TB/s** total (22.6 GB/s per SM at 5.8 µs). That is well under HBM.

Bytes in flight, from the launch template. Both kernels issue a stage of `SB = 24576` B (16 KiB hi+lo + 8 KiB x). The prologue issues `min(ST, k-steps)` of those before the first consumer wait, and `ST = 8`, so that is **8 × 24576 = 196608 B = 192 KiB per CTA**. Dynamic smem is about 208 KiB, so one CTA is resident per SM. Today 64 CTAs put **192 KiB in flight per SM** and **12 MiB** in flight in total. The new cases keep the same ring:

- m128 case 1 is `rwdl_128_launch_t<64,16,8,1,2,1,64,64>` (S=16). Grid `256/64*16 × 2 = 128` CTAs. Still 8 stages in the prologue (`128/S = 8`). **192 KiB per SM, 24 MiB total.**
- m256 case 1 is `rwdl_256_launch_t<64,8,8,0,2,3,1,0,64,64>` (S=8). Grid `256/64*8 × 4 = 128` CTAs. Same **192 KiB per SM, 24 MiB total.**

Case 0 is unchanged (`S=8` at m128, `S=4` at m256). The kernel body is not edited. S only changes the FP32 order of the hi+lo partials. `--check ends` is the max-rel check against the problem reference.

At the weight-only rate and the desk check's 0.9 µs latency, Little's law says about 1.24 MB is outstanding, **19 KiB per active SM**, under the desk check's ~27 KiB target. The ring can hold 192 KiB; the measured weight stream keeps about 19 KiB of it busy. Raising the CTA count adds independent rings (12 MiB → 24 MiB). It does not raise the per-SM ring, because occupancy stays one CTA. The reduction after the MMA is a serial unroll over S DSMEM `float4` adds, so a larger cluster can spend the latency win. Expected effect if the reduction stays cheap is about 18% on m128 (1.1 µs × 0.251 = 0.28%, plus m256 1.73 µs × 0.203 = 0.35%).

## Prepare screen

Live `_hyb_screen` does not time. `HYBRID_LAB` is False, so after the numerics and poison checks it adopts the preset `HYBRID_ADOPT` and returns (`cand_r13_hybrid_frozen.py` around the `if not lab` branch). The `ratio <= 0.97` path and `_hyb_paired` run only when `HYBRID_LAB` is true. `_hyb_paired` already alternates `(fn_a, fn_b)` / `(fn_b, fn_a)` per rep. The frozen file never calls it. A route cannot win the live hybrid screen on order.

`judge_replica --vs` is different. `time_shape` captures the candidate graph first and the incumbent graph second. Replay then alternates `("o","b")` on even reps and `("b","o")` on odd reps, and the printed `speedup` is that paired ratio. Capture order is not alternated. On job 0571 the ratio of net medians (`ours_net_ns / baseline_ns`, which is the 0.961 / 0.965 / 0.968 / 0.966 set) is not the same number as `1/speedup`. Recomputed on all 28 unchanged shapes in `dev/bf16_m32w/results/ab.json`, that median ratio is **0.9995**. The four ≤ 0.97 rows are the left tail. Three unchanged shapes sit on the other side (1.039, 1.043, 1.072). The old one-run ≤ 0.97 bar counted the left tail. These jobs score against the median of the unchanged shapes in the same run, and against the A/A median, not against 1.00 and not against 0.97.

The new inner screens alternate for the same reason. A point is adopted only when both the even-rep median and the odd-rep median are ≤ 1, so one order cannot flip it.

- Router: also require the combined median ≤ 0.95 (past a 3.5% lean; the expected effect is ~18%). Occupancy (`query==1`) ≤ 0 or a failed launch keeps id 0. If the new translation unit fails to compile, the original source is restored and id 0 is built again. A later id-1 launch failure retries id 0 instead of escaping `prepare`.
- Unpooler: the five points below are built in one extension. A point has to one-hot verify at m=32 and m=33, with no local memory, and its combined median must be ≤ 0.97 versus the incumbent inside this prepare. Otherwise the incumbent stays. The box bar is stricter than this screen (see scoring).

Unpooler points, all `m32w_gemm<BN=32, R, WK, PF=2, Q=2, C12, CAP=1>`. CTAs = `(8192/R)*split`.

| point | R | WK | split | CTAs |
|---|---|---|---|---|
| incumbent | 64 | 4 | 1 | 128 |
| report R=32 | 32 | 4 | 1 | 256 |
| report split=2 | 64 | 4 | 2 | 256 |
| neighbor | 32 | 2 | 1 | 256 |
| neighbor | 64 | 2 | 2 | 256 |

qkv and pooler are not retuned. Lead 2 (d32 qkv/pooler on the existing WK=1 split-8 plans) stays a NO-GO.

## A/A and scoring

`cand_aa.py` copies the board file and prefixes every `load_inline` name with `aa0_` (34 call sites). CUDA text is unchanged, so the kernels are the same and the extension cache key is not. Lab only. Never a judge baseline.

Each job is two `judge_replica --vs dev/r13_hybrid/cand_r13_hybrid_frozen.py` runs, `--reps 16` (forced even, so AB/BA), `--no-tests --check ends --kernels`, no `--cold-cache`. Ratio for the bar is `ours_net_ns / baseline_ns`. `speedup` is printed beside it and is not the bar.

- Unchanged = profiled kernel names match the baseline.
- Lean = median of those ratios in that repeat.
- Router m=128 and m=256 count only when both repeats have a different kernel name, status pass, and ratio ≤ the same-run lean. When the A/A jsons are passed, the lean used is the minimum of that median and the A/A median.
- Unpooler m=32 counts only when both repeats clear that baseline by ≥ 3% (`ratio ≤ 0.97 × lean`), same A/A minimum when present.
- A fallback (names match) does not count. The A/A arm counts nothing.

After all three jobs:

```
python3 dev/bf16_cfg/summarize.py aa dev/bf16_cfg/results/aa_r1.json dev/bf16_cfg/results/aa_r2.json
python3 dev/bf16_cfg/summarize.py router dev/bf16_cfg/results/r128_r1.json dev/bf16_cfg/results/r128_r2.json --aa dev/bf16_cfg/results/aa_r1.json dev/bf16_cfg/results/aa_r2.json
python3 dev/bf16_cfg/summarize.py unpooler dev/bf16_cfg/results/un32_r1.json dev/bf16_cfg/results/un32_r2.json --aa dev/bf16_cfg/results/aa_r1.json dev/bf16_cfg/results/aa_r2.json
```

Central value if every estimate lands: 0.28 + 0.35 + 0.24 = **~0.85%**, under the 1% band on its own. It needs a stack to promote. Zero shapes counting is a valid result. No okc check.

## Prepare headroom

The judge cap is 300 s. This file's own deadline is `_HYB_DEADLINE = 260` s, and v18 is skipped if the r12 prepare has already passed 220 s. The judged prepare of the frozen file was 176 s (r12 104 s, v18 66 s), so the headroom is about 84 s to the deadline and about 124 s to the cap. The router change adds two template instances to the existing `routerwide_` unit. The unpooler sweep is one new `m32w_` unit with 10 instances (5 points × c12 true/false). The A/A misses the extension cache, so its prepare is a cold build on the order of that 176 s. The 12.5 s vs 8.7 s figure in the steer is the decode O1 prepare, not this file.

## Local checks

2026-10-29, before the lines were handed over. Not a box result.

- `python3 dev/bf16_cfg/check_patch.py` exited 0. Frozen md5 and blob sha match. Router case 0 is kept; case 1 is S=16 at m128 and S=8 at m256. All three patched sources compile.
- Preflight (`OKC_NOLOCK=1 OKC_MEM=12G`, each candidate vs the frozen file) is PASS in 0.67–0.69 s. `identical_device_code` is true and `builds` is empty. The new CUDA lives inside the exec'd blob, so the import-time cubin compare cannot see it. The box prepare compiles it.
- Local gate (`OKC_MEM=8G dev/gpurun bash dev/bf16_cfg/gate_local.sh`, each candidate) is gate ALL OK, replay ALL OK, stress fails 0, fastmath fails 0. Every log prints `[hyb] skip v18 (OKC_HYB_SKIP)`. sm_120 with that skip never ran `rwdl` or `m32w`. This only checks the r12 fallback. Box `--check ends` is the correctness check for the new S and the sweep.

## Lines

Not appended. Queue file at review time ends on `#HOLD opus-rw-san` (the Opus hold block: o1b-san, o1c, k12probe, rw). No uncommented pending line. These would go after that block. Timeouts are past the 20 min comment because each job prepares v18 twice and replays 16×2, and the A/A rebuilds every extension under a new name.

Job scripts: `job_aa.sh` `5b3f8ea864c895cc731af15d2a1f563d`, `job_r128.sh` `ed3d42a63fc9d6252e38c3e3452b3d3b`, `job_un32.sh` `bcac4d6f70e85e2ed50b1aa9b0c47a11`. Summarizer `summarize.py` `a29fb520700a92523598776550831722`.

```
grok-bf16-aa|40m|x|dev/bf16_cfg dev/r13_hybrid/cand_r13_hybrid_frozen.py h200/judge_replica.py h200/replica_core.py|bash dev/bf16_cfg/job_aa.sh
grok-bf16-r128|30m|x|dev/bf16_cfg dev/r13_hybrid/cand_r13_hybrid_frozen.py h200/judge_replica.py h200/replica_core.py|bash dev/bf16_cfg/job_r128.sh
grok-bf16-un32|30m|x|dev/bf16_cfg dev/r13_hybrid/cand_r13_hybrid_frozen.py h200/judge_replica.py h200/replica_core.py|bash dev/bf16_cfg/job_un32.sh
```

Labels stay within 24 characters after the flush prefix `nw-` (`nw-grok-bf16-aa` 15, `nw-grok-bf16-r128` 17, `nw-grok-bf16-un32` 17). Commands contain no colon and no pipe.
