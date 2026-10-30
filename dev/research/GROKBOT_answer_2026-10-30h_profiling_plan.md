# GROKBOT 30h: are we using NVIDIA's profiling tools well? Audit, where they help, and a draft box batch

Written 2026-10-30 (CET) by Grok Bot for Yannic. Status: a **DRAFT proposal**. Nothing has been queued. Nothing was sent to T3. No box time was used. Nothing was committed.
Evidence labels: MEASURED = I read the file or ran the command. CLAIMED = from notes or the KB, not re-checked.

## 0. Correcting the earlier answer
I told you earlier that we use ncu "only now and then, not as a habit". **That was wrong.** We have a full profiling toolchain on the box and have used it on every problem (MEASURED, by counting files in the repo):
- **100 `.ncu-rep` and 24 `.nsys-rep` reports**, from Oct 24 to Oct 30.
  - rental_mirror/20261027_083818/exp/*
  - h200/results/dev_20261027/*
  - h200/results/dev_roof/ncu: 36 roofline reports for attention and MoE
  - h200/results/*/s8d_ncu and s8d_nsys: decode stack8d, with launch-gap tables in summary_desk.txt
  - round2b_opus1, round2c_opus1 and round3_opus: ncu3_*.ncu-rep and ncu3_summary.json
- **Wrappers:**
  - h200/ncu.sh: fast/full sets, graph-node mode, stall breakdown, SASS CSV
  - h200/nsys.sh: `--cuda-graph-trace=node`, cudaProfilerApi capture range
  - h200/profile_one.py, ncu_summary.py, dev_roof/batch_ncu.sh, roof_table.py
  - Documented in h200/RUNBOOK.md:159-188 and h200/PROVIDER_NOTES.md:19-44. RunPod and Lambda were rejected *because* they block ncu.
- **compute-sanitizer gates:** racecheck/synccheck/memcheck/initcheck logs in dev/r7, r9, r10, cz7.
- **SASS checks:** sass_check.py, check_maxnreg.py, sass90.py, fp_sass.py.
- **CUPTI and in-kernel globaltimer stamps** for cross-CTA timing (rounds 2b, 2c and 3).
- **KB decisions driven by ncu:**
  - moe_w4a16.md: M-I1 and M-I3 rejected (:92-93), R-FEED at 3.54–3.65 TB/s (:281), round 2b/2c falsifiers (:391, :393)
  - attention_decode.md: A-LP-CEIL at 4.074 TB/s (:200)
  - decode_layer.md: D-RF-ROOF (:315)
  - bf16_proj.md: B-19 refuted by the O5b ncu

So the tools aren't the gap. The gaps are **which questions we haven't asked them yet**, and **you can't see the results yourself** (section 4).

## 1. Would ncu have saved the recent failed ideas? Mostly no
- **IDEA1 (NW=16, M-R3-RESULT, +8.8 µs at bs16).**
  - The baseline c1b ncu (round3_opus/ncu3_summary.json, MEASURED): 153 regs, 288 threads, 210 KB smem, issue-active 0.525, 2.25 warps/SMSP. Stalls per issue: wait 0.65, barrier 0.55, math_pipe_throttle 0.48, long_scoreboard 0.36.
  - Low issue-active with few warps *argues for* more warps. So one ncu up front would have *encouraged* IDEA1, not killed it.
  - Only the A/B could decide it, and we ran ncu next to the A/B anyway.
- **RELDIET and IDEA2.** These were about cross-CTA arrival and handoff latency. ncu averages over the whole kernel and serializes kernels, so it can't see this. In-kernel stamps were the right tool, and we used them.
- **C1 (L2 prefetch).** Closed by its cheap gate before any timing arm (moe_w4a16.md:385). That was efficient.
- **The vjeux ~1% hardening question (attention).** This is an A/B timing question. ncu adds nothing here, so don't spend box time on it.

**Where ncu would have helped and we skipped it:**
- **bf16 E0** (bf16_proj.md:108-112, 167): stall attribution of the small-m lzk/lsk kernels. It was cancelled as job 0092 on Oct 27 (NOTES.md:694) and never re-queued.
  - bf16 is the problem furthest behind the leaders.
  - The KB itself says not to compress further without profiling evidence.
- **V1z** (the L1 carveout 28→92 KB, −0.56 to −0.86 µs). We know it wins, not *why*.
  - The l1tex hit rate and L2 sector counts would tell us whether it carries over to decode (stack10), and whether giving L1 even more room would help.

## 2. Where each tool helps, per problem
**What each tool answers:**
- **ncu** answers "inside this one kernel: what limits it?" That covers DRAM/L2/L1 bytes and hit rates, stall reasons, occupancy and register/smem limits, tensor-pipe use, and source-line hot spots.
- **nsys** answers "on the timeline: what runs, in what order, with what gaps?" That covers launch gaps, PDL overlap (negative gaps), graph-node order, CPU-side delays and NCCL.
- **Sanitizers** answer "is it correct?" (races, out-of-bounds reads and writes, uninitialized reads).
- **A/B timing** answers "is it faster?". Only A/B decides keep or drop.

**Per problem:**
- **bf16_proj (furthest behind):**
  - ncu E0 on the small-m kernels: are we stalled on long_scoreboard (memory latency, so fix the prefetch depth) or on barrier/wait (sync, so fix the pipeline structure)? This is the main open item. See plan P1.
- **moe_w4a16:**
  - The roofline is already ncu'd.
  - The open question is ncu on V1z vs c1b (plan P2). Further stall-driven ideas are only worth it if P2 shows L1 hits moved.
- **decode_layer:**
  - nsys gap tables already exist (s8d).
  - stack10 = stack9 + V1z. An nsys run only pays off if the stack10 A/B result is surprising (plan P4, optional).
- **attention_decode:**
  - Already at 4.07 TB/s by ncu, which is about the HBM ceiling.
  - Nothing to profile. The remaining work is A/B hardening.
- **prefill_layer:** paused. P4, the ncu of the 16K grouped GEMM, stays parked.
- **serving (where the prize money is):** this is the **biggest real gap**.
  - The torch.profiler step in the shard62 rehearsal produced **0 trace files** for every arm (h200/results/serving_rehearsal/shard62/{stock,ourswgs}/result.json: "profile ..._c1: 0 trace files (want 1)", MEASURED).
  - The det runs had no traces either.
  - So our serving step split (MoE share, verify-schedule rebuild, launch overhead) is **not measured at all**. The 12–15% headroom estimates are CLAIMED from reading code.
  - nsys around the server doesn't depend on SGLang's profiler output dir, and it also shows CPU scheduling gaps. See plan P3.

**Tool limits to keep in mind:**
- ncu replays each kernel in isolation. That hides PDL overlap and cross-kernel L2 reuse, and `--cache-control all` makes every kernel start cold.
- Our ncu cycles/duration ratio shows 1.75–1.80 GHz, against judge clocks locked at 1980 MHz (dev/kb/infra.md:367, unresolved). Use ncu for *ratios and reasons*, not absolute µs.
- nsys adds roughly 1 µs of overhead per launch in eager mode. Use graph mode with `--cuda-graph-trace=node`.
- Before ncu, stop DCGM on the box, run as root in a privileged container, and lock clocks the same way as the judge.

## 3. Draft box batch (ranked, ~45–55 box minutes plus warm-up, roughly $4–5 at about $5.5/h)
All commands run from the repo root on the box container.

**P1. bf16 E0: small-m stall attribution (~12 min). Decides the next bf16 kernel direction before the Nov 4 deadline.**
Use the current board file from h200/BOARD.json (now h200/candidates/bf16_proj/board1027b/r12a_cand_r12_a.py, judge 1.3763; T3 should confirm it is still the lead).
```
C=h200/candidates/bf16_proj/board1027b/r12a_cand_r12_a.py
for s in 'm 16, layer pooler' 'm 32, layer pooler' 'm 1, layer qkv_gate' 'm 16, layer o'; do
  n=$(echo "$s" | tr -dc 'a-z0-9')
  bash h200/ncu.sh --cand $C --problem bf16 --shape "$s" --kernel 'lzk|lsk' --set full --count 1 --full-count 1 --out results/e0 --name e0_full_$n
  bash h200/ncu.sh --cand $C --problem bf16 --shape "$s" --kernel 'lzk|lsk' --set fast --count 3 --out results/e0 --name e0_fast_$n
done
```
- Before queueing, check the layer name `o` against TASK.md. dev/r12/NOTES.md:585 has the original E0 command.
- Read: stall shares (long_scoreboard vs barrier/wait), DRAM %, issue-active, and the `--import-source` hot lines.
- **Decision rule:**
  - If long_scoreboard dominates and DRAM is under 70%, deepen the prefetch or cp.async pipeline.
  - If barrier/wait dominates, restructure the sync or split K.
  - If DRAM is at least 85%, bytes are the limit, so only fewer bytes helps (and compression was already judged at most 6%).

**P2. V1z mechanism (~10 min). Decides whether to push L1 further and how much of the gain carries into stack10.**
Same harness as round3 jobs_r3.sh, plus cache metrics, at index 1 (bs16) and index 3 (bs8). V1z = `OKC_SKSM=1` on c1b (round3/README.md:29).
```
MET="gpu__time_duration.sum,smsp__issue_active.avg,l1tex__t_sector_hit_rate.pct,l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum,lts__t_sector_hit_rate.pct,lts__t_sectors_srcunit_tex_op_read.sum,dram__bytes_read.sum,launch__shared_mem_config_size,launch__shared_mem_per_block_dynamic,smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio,smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio,smsp__average_warps_issue_stalled_wait_per_issue_active.ratio"
for arm in c1b:0 v1z:1; do lab=${arm%%:*}; for ix in 1 3; do
  OKC_SKSM=${arm#*:} ncu --profile-from-start off --target-processes all --clock-control none --cache-control none \
    --kernel-name-base demangled --kernel-name regex:moe_fused --launch-count 3 --metrics "$MET" -f -o results/v1z/ncu_${lab}_idx$ix \
    python3 h200/profile_one.py problems/moe_w4a16/unitready/cand_push_c1b.py --mode eager --index $ix --iters 3
done; done
```
- Check that `OKC_SKSM` is read at build time for cand_push_c1b.py the same way as in r3. If not, use the round3 V1z module.
- **Decision rule:**
  - If the l1tex hit rate rises and L2/DRAM read sectors fall, the gain is from caching. Then try the same carveout on other smem-heavy builds, e.g. decode MID/TINY2, already in stack10, or bf16.
  - If the counters don't change, the gain is from occupancy or scheduling. Then don't chase more L1.

**P3. Serving step timeline with nsys (~25–30 min, mostly server start). Turns the serving headroom estimate from CLAIMED into MEASURED.**
Use the rehearsal model on 1 GPU, ourswgs arm and stock arm, with the server command taken verbatim from serving/rehearsal_2026-10-30/rehearse.py.
```
nsys launch --session-new=srv -t cuda,nvtx,osrt --cuda-graph-trace=node --trace-fork-before-exec=true <SERVER_CMD from rehearse.py> &
# wait for /health, run one warm-up rung, then:
nsys start --session=srv -o results/srv/nsys_ourswgs_c16 --force-overwrite=true
<rehearse.py load at c=1 for ~10 s, then c=16 for ~10 s>
nsys stop --session=srv
nsys stats -r cuda_gpu_kern_sum,cuda_api_sum,nvtx_sum results/srv/nsys_ourswgs_c16.nsys-rep > results/srv/stats_ourswgs.txt
```
- **Dry-run the session flags on the image before box time.** In particular, check that `--trace-fork-before-exec` catches the scheduler subprocess.
- **Also fix the torch.profiler 0-trace bug.** Probably output_dir or permissions inside the container; check server.log. That is a code fix, not box time.
- Read:
  - kernels per decode step and per verify step (is the verify-schedule rebuild real, with about 62 extra kernels?)
  - MoE share of GPU time
  - CPU gaps between steps
  - the three attention-prep launches
- **Decision rule:** only fund a serving-side change whose measured share × achievable gain is at least 2% of a step.

**P4, optional (~6 min). nsys of stack10 vs stack9 decode at T8/T16.** Only if their A/B shows something unexplained.
```
bash h200/nsys.sh --cand problems/decode_layer/stack/stack10/cand_stack10.py --problem decode --index <T8 index> --out results/s10 --name s10_T8
```
(Same for stack9 and T16. Then run the s8d summary_desk gap table.)

**P5, optional (~5 min). The ncu clock-ratio check.** Profile one MoE kernel with `--clock-control base` and again with `--clock-control none` (clocks locked to 1980 via nvidia-smi -lgc). Compare `sm__cycles_elapsed.avg.per_second` to see whether the 1.75–1.80 GHz reading is ncu itself or real down-clocking.

**Not worth box time:** attention (already at the ceiling), prefill (paused), more round3 MoE stall profiles (the A/B already decided them).

## 4. Pushback: what you can do cheaper yourself (zero box time)
1. **Open the reports we already have.** Your PC's ncu 2026.3.1 reads the box reports (MEASURED: `ncu -i ... --page raw` worked), and ncu-ui and nsys-ui are installed.
   - `ncu-ui h200/results/round3_opus/ncu3_c1b_idx3.ncu-rep`, then *Add Baseline* and open ncu3_nw16_idx3. That shows side by side why NW=16 lost.
   - `nsys-ui` on an s8d_nsys T8 report. Look at the CUDA HW row: overlapping kernels are PDL working.
   - These reports cost about $50 of box time already. Reading them costs nothing.
2. **Local ncu is blocked.** RmProfilingAdminOnly=1 gives ERR_NVGPUCTRPERM (MEASURED with a tiny smoke run through dev/gpurun). The fixes change your system, so they're your call:
   - (a) `echo 'options nvidia NVreg_RestrictProfilingToAdminUsers=0' | sudo tee /etc/modprobe.d/nvidia-prof.conf`, then `sudo update-initramfs -u` and a reboot.
   - (b) Run ncu under sudo. This conflicts with dev/gpurun's user systemd-run, so (a) is cleaner.
   - It's only useful for *learning* the tool. The 5070 Ti (CC 12.0) can't run our sm_90a kernels, so it won't give contest numbers.
3. **Local nsys already works without root** (MEASURED: smoke run at /tmp/okc_nsys_smoke/s.nsys-rep).
   - Learning exercise: `dev/gpurun nsys profile -t cuda --cuda-graph-trace=node -o /tmp/ref python3 <a problem reference.py driver>`, then open it in nsys-ui.
4. **Keep the serving traces.** The rehearsal throws away its profile output (prof/ dirs are empty). When P3 runs, pull the `.nsys-rep` back, and gzip it if it's large.
