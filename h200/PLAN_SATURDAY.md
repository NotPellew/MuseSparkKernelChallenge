# Saturday 2026-10-24: H200 block plan (one Nebius H200 SXM, ~65 min)

> **SUPERSEDED (2026-10-24 ~14:20 UTC) by `h200/PLAN_NEXT.md`** (plan `next`, the default of go.sh / rental_start.sh / prep_rental.sh). This Saturday block never ran; its leads (attention r3, MoE r8, decode f1b, prefill F1) are no longer on the board. Kept for reference: section 4 (failures) is still valid; `--day saturday` still runs this plan.

Prepared 2026-10-24 00:50 UTC by the Integrate stage, revised 01:15 UTC by the Fix stage, refreshed ~05:00 UTC (every
round-2 check returned). **Round-3 integration ~08:00 UTC** (this version): the round-3 drop zones
(`candidates/<track>/round3/`, notes `notes/<track>_round3.md`) and the runnable leader-hypothesis tests
(`dev/research/hypotheses_*.md`, "top 5 tests") are in the manifests and in `order_saturday.txt`, re-ordered by value
per minute: (1) the two NEW submit leads (attention SL, MoE r8), (2) the H200-only unknowns that unblock the most,
(1b) nearby robustness of the judged submit files, (3) profiles, then round-3 refinements and labs. `preflight.sh` OK,
dry-run below. The buggy MoE hybrids (K3 PDL bug) are demoted to `candidates/moe_w4a16/buggy_k3pdl/`.

**Before the VM exists (local, ~3 min):**

```bash
cd ~/Documents/Repos/MuseSparkKernelChallenge
bash h200/ssh_setup.sh                                              # ~/.ssh/okc_h200 + the public key to paste
bash h200/prep_rental.sh --day saturday --minutes 65 --reserve 3    # okc status (read-only), branches, preflight, plan
```

**Create the VM** (Nebius console, details in `PROVIDER_NOTES.md`): `gpu-h200-sxm` / `1gpu-16vcpu-200gb`, image
`ubuntu24.04-cuda13.0`, **boot disk >= 250 GiB network SSD** (the preset's "200gb" is RAM), public IPv4, **user name
`okc`** + the public key from `ssh_setup.sh`. Nebius refuses `root` logins. Once it shows "Running":

```bash
bash h200/ssh_setup.sh --host <public-ip>                           # ~/.ssh/config alias okc-h200, login + sudo test
bash h200/rental_start.sh okc-h200 --day saturday --minutes 65      # THE start command (unchanged by round 3)
```

`rental_start.sh` runs the VM checks first and starts the image pull only if every hard check passes (H200 SXM,
passwordless sudo, docker, rsync, >= 100 GB free). Then it rsyncs, starts go.sh detached on the VM
(`--privileged --stop-agents`), and mirrors the results locally (Ctrl-C ends only the mirror). Add `--prep` only if
prep was not run beforehand: it then runs while the image downloads.

**End:** when `progress.log` says `run_all finished`, or at T+65 at the latest: **stop the VM in the Nebius console**
(Compute -> Virtual machines -> the VM -> Stop, then wait for "Stopped"). Powering off from inside does not end
billing. Stopping (rather than deleting) keeps the image, compile caches and results for Sunday.

**Time and cost:** about 70 min of billed VM time (2-5 min boot + 65 min + the stop), $5.40/h -> ~$6.30, ~$7.50 with
19% VAT. The stopped 250 GiB disk adds ~$0.58/day until it is deleted after Sunday. A 30-minute test block instead:
`--minutes 56` (~60 min billed, ~$6.40 with VAT; run_all then gets ~44 min and ends at the 40-minute cut).

Rules for the day: no `okc check` / `okc submit` from the rental or by the orchestrator. Every "submit" outcome below is
a proposal to Yannic, who decides. Track directories are not edited. The numbers come from the judge replica
(`h200/judge_replica.py`), not from okc.

Check state at the round-3 integration (07:45 UTC; `okc status` read-only):
- **New submit leads (round 3), their checks still queued:**
  - attention `round3/10_r3_v2_frozen.py` = `cand_r3_frozen.py`, check **916f5b4e queued** (okc_hash MATCH). SL = a
    one-launch cluster/DSMEM sliding kernel; full layers keep r2a_frozen's code. Its TUNE twin (SL v1, check 2e0dda1d)
    scored **1.718x** vs r2a_frozen 1.562x (judge us d1 s 10.15 -> 6.41, d16 s 14.72 -> 9.90, v1 s 18.95 -> 14.44).
  - MoE `round3/10_r8_f1cpa.py` (= cand_r8_f1cpa + a `# h200:` line 2), check **22f682fd queued**; the lab check that
    times exactly its table (a4e2cc35) scored **1.642x** with `fused path ok` (incumbent 1.578x). r8 = the K3 PDL-load
    fix: y read with `asm volatile ld.global.cg` after `griddepcontrol.wait` (the r5-r7 bug: an invariant y load
    hoisted above the wait on sm_90 -> self-test failure at bs=40 -> Marlin fallback).
- **Judged submit candidates (round 2):** bf16 G `bf16_proj/10_r2g.py` 90e57196 **1.270x**; prefill F1 `10_f1.py`
  e15271ba **1.197x**; decode `cand_f1b_bf16nw.py` **3b1b9218 passed 1.498x**, now pinned byte-identical as
  `decode_layer/22_cand_f1b_bf16nw.py` (okc_hash MATCH) and used as the decode LEAD_NW (the older
  `21_cand_f1b_nw.py` was never checked and still declares an FP32 norm weight in its unused mega path).
- **Round-3 challengers:** bf16 `bf16_r3/round3/10_r3f1_tmap.py` (G + PDL-overlapped router TMA entries; the twin
  check with the same entries scored 1.289x); decode `round3/10_cand_r3_frozen_v.py` (R3-1 TUNE 1.505x; its lab check
  R3-2 **61dea5d6 queued**) and the cluster-boundary guesses 20_/21_; attention 11_/12_/13_/14_; MoE 20_/30_/40_/50_.
- MoE: the old pinned hybrids `10_hyb_r6_c6big.py` / `20_hyb_r7_c6big.py` carry the K3 bug -> **demoted** to
  `candidates/moe_w4a16/buggy_k3pdl/` (no tournament reads them; only the tail confirmation `moe.lab.sat_selftest_diag`).

## 1. Sequence with times

T = the moment the VM answers on SSH. "r" = minutes after run_all starts (what the dry-run prints). These assume a
9-minute pull. A faster pull moves everything earlier; a slower pull cuts from the bottom.

| T+ (min) | r | step | budget |
|---|---|---|---|
| 0 - 0.3 | | VM checks (GPU, sudo, docker, rsync, disk, counters, agents); **pull starts** only if they pass | probes |
| 0.3 - 1.5 | | rsync the repo (~20 MB, `--delete`) | probes |
| 1.5 | | `go.sh 63 --reserve 3 --day saturday --privileged --stop-agents` (deadline ~T+61.5) | |
| 1.5 - 2 | | host probes: clock lock 1980 MHz, counters, DCGM pause + stop of libdcgm users | probes |
| 2 - ~9 | | waiting for the pull (go.sh logs every 20 s) | probes |
| ~9 - 10 | | container: library versions vs the judge's, nsys and ncu smoke (background install if missing) | probes |
| 10 - 12 | 0 - 2.1 | **P0**: stats self-test, GPU microbenchmarks vs the judge, Triton smoke, MoE/humming import probe | probes |
| 12 - 14 | 2.1 - 4.2 | **calibration**: bf16 board file 130 s (replica vs judge + SGLang cache) | calibration |
| 14 - 25.4 | 4.2 - 15.4 | **(1) the new submit leads**: attention SL nearby; MoE r8 duel + image-nvcc SASS audit + nearby (items 1-4) | test block |
| 25.4 - 35.7 | 15.4 - 25.7 | **(2) H200-only unknowns**: attention 13_/14_, MoE bulk ring, bf16 T5 + lsk bytes, prefill quack + port probe (5-10) | test block |
| 35.7 - 45.5 | 25.7 - 35.5 | **(1b) judged submit files off the scored shapes**: prefill F1, decode f1b_bf16nw, bf16 G (11-13) | test block |
| 45.5 | 35.5 | `@cut` "30-minute" block (calibration + ~31 min) | |
| 45.5 - 53 | 35.5 - 43.0 | **(3) profiles**: ncu smoke, bf16 multi, attention SL kernel, MoE r8 bs32 (14-17) | test block |
| 53 | 43.0 | `@cut` 40-minute block = where a `--minutes 56` rental ends (44-min budget: 43.3 min planned) | |
| 53 - 61.5 | 43.0 - 51.7 | prefill ncu, nsys smoke, decode nsys + ncu d1s, MoE sweepA duel, bf16 die probe (18-23); then the deadline: the runner stops, `collect.sh` writes the tarball | test block |
| 62 - 64 | | last mirror sync / scp, then **STOP THE VM** in the console | reserve |

Dry-run check (2026-10-24 ~08:05 UTC, `run_all --dry-run --order h200/order_saturday.txt --plan-name saturday`, all
caps): **52-minute budget = 51.7 min planned** (P0 2.1, P1 2.2, P2 32.9, P3 14.5; through item 23); 44-minute budget
(`--minutes 56`) = **43.3 min**, ending at the 40-minute cut; 53-minute budget (`prep_rental.sh` / `go.sh 56
--dry-run` view) = 52.6 min. All selected Saturday experiments together: 137 min, so the order decides.
The 30-minute cut sits at r = 35.5: both new submit leads, every H200-only unknown and all three judged files' nearby
runs are in front of it.

The order is fixed in `h200/order_saturday.txt`. P0 first, then the file top to bottom. An item that no longer fits
is skipped and the next, smaller one is tried. Watch actual vs estimate after each item: nothing on this VM has run
before (first-run estimates include cold builds: C1 + SL, MoE r8 + incumbent, Triton, quack's CuTe-DSL JIT).

### Calibration (~2.2 min)

| # | experiment | est | what it gives |
|---|---|---|---|
| C1 | bf16.sat.calib.submission | 130 s | replica vs judge per shape on the board file (judge 1.192x; Triton + cuBLAS); SGLang cache |

Moved behind the cuts as reading aids (every decision in front of the cuts is paired within the session, so a bias
does not change it): `bf16.sat.calib.r2g` (110 s), `moe.calib.sat_bf16nw` (210 s), `attention.calib.r2a_frozen`
(180 s), `decode.sat.calib_lead` (150 s), `attention.calib.c1_frozen` (180 s).

### Top 10 (what the block is for, in run order, with minutes)

1. `attention.sat_nearby_r3_frozen` (3.8 min): the SL lead on the 8 nearby shapes + 5 SL-specific sliding shapes.
2. `moe.sat_r8_vs_inc` (3.8 min): r8 vs the board file, paired, tests; `fused path ok` is the first thing to read.
3. `moe.sat_sass_k3_r8` (1.0 min): r8's K3 y loads vs `griddepcontrol.wait` in the image nvcc's sm_90 SASS.
4. `moe.nearby.sat_r8_vs_inc` (2.5 min): r8 on the nearby sizes + bs 40 + bs 1024, every rep checked.
5. `attention.sat_r3n6_vs_r3v2` (2.5 min): 13_ (d32 one wave) and 14_ (v32 cluster of 6) in ONE paired duel.
6. `moe.lab.sat_bulkring` (1.25 min): MoE S1, bulk weight ring vs register ring under a dequant-like consumer.
7. `bf16.sat.t5_bw_ceiling` + `compress.sat.lsk_bytes` (1.25 + 1.25 min): bf16 bandwidth ceiling per load mode
   (H5) and lsk's byte scaling (the compressed-lsk upper bound, H1).
8. `prefill.sat.quack_w4_probe` + `prefill.sat.moe_port_probe` (2.5 + 1.5 min): prefill T=753 MoE, H1 (quack NVFP4
   W4A16 RS-wgmma) and D (our MoE kernel) go / no-go.
9. `prefill.sat.f1_nearby_tsweep` (3.8 min): F1 on the nearby shapes + T 1536 / 7000 / 7168.
10. `decode.sat.nearby_lead_nw` + `bf16.sat.nearby.r2g` (3.3 + 2.7 min): the judged decode and bf16 files off the
    scored shapes.

### Test block, ordered by value per minute (52-minute budget)

| # | experiment | est | r end | why here |
|---|---|---|---|---|
| 1 | attention.sat_nearby_r3_frozen | 230 s | 8.1 | next attention submission (SL); the final review reruns nearby shapes; SL's routing guards (L <= 8, verify B <= 16, tp8, any page / scale) only meet off-scored shapes here |
| 2 | moe.sat_r8_vs_inc | 230 s | 11.9 | next MoE submission; first H200 run of the K3 fix; the judge check 22f682fd is still queued |
| 3 | moe.sat_sass_k3_r8 | 60 s | 12.9 | the hoisting bug depends on the compiler: audit the SASS the judge's nvcc produces (compile only) |
| 4 | moe.nearby.sat_r8_vs_inc | 150 s | 15.4 | r8 runs new entries at 96-1024 (cp.async ring); bs 40 = where every r5-r7 file failed |
| 5 | attention.sat_r3n6_vs_r3v2 | 150 s | 17.9 | H200-only: co-residency of 32 clusters (m3) and cluster-of-6 packing; one duel covers 13_ and 14_ |
| 6 | moe.lab.sat_bulkring | 75 s | 19.2 | MoE's next kernel direction (S1 bulk ring vs S2 dequant-once); research Test 1 (existing probe) |
| 7 | bf16.sat.t5_bw_ceiling | 75 s | 20.4 | research T5 (existing probe code, `tools/t5_fit.py` fits it): is >= 4.4 TB/s marginal reachable without compression? |
| 8 | compress.sat.lsk_bytes | 75 s | 21.7 | lsk time vs bytes: the compressed-lsk upper bound (research H1/T1's premise) |
| 9 | prefill.sat.quack_w4_probe | 150 s | 24.2 | research T1 (new probe script, no kernel): quack NVFP4 W4A16 per expert -> H1 go / no-go |
| 10 | prefill.sat.moe_port_probe | 90 s | 25.7 | prefill D go / no-go: our MoE kernel at bs 753 / 3012 vs Marlin |
| 11 | prefill.sat.f1_nearby_tsweep | 230 s | 29.5 | F1's deq path was tuned at T 3012 / 16384 only: nearby + bucket edges, every rep checked |
| 12 | decode.sat.nearby_lead_nw | 200 s | 32.8 | the checked decode file (22_) on the 6 nearby shapes, 10 reps, cold C1 + MoE builds |
| 13 | bf16.sat.nearby.r2g | 160 s | 35.5 | G on 40 nearby shapes (20 of 60 reps; Sunday runs the full 60) |
| | **@cut 30-minute block** | | 35.5 | |
| 14 | env.ncu_smoke | ~5 s (60 s planned) | 36.5 | counters readable; otherwise every ncu item below is skipped |
| 15 | bf16.sat.ncu.r2g_multi | 150 s | 39.0 | H2's premise (cuBLAS m>=128 tensor / DRAM), icache, qkv m32 split-K |
| 16 | attention.ncu.sat_r3_sv1_sl | 150 s | 41.5 | the SL verify kernel's limiter -> the next SL change (f16 tile once / st.async merge / SASS) |
| 17 | moe.ncu.sat_r8_bs32 | 90 s | 43.0 | the weakest MoE shape's stall mix on the r8 lead (S1 vs S2 vs icache) |
| | **@cut 40-minute block** | | 43.0 | |
| 18 | prefill.sat.ncu_f1_moe16k | 110 s | 44.8 | F1's deq MoE GEMMs at T=16384: prototype C vs D/B |
| 19-21 | env.nsys_smoke, decode.sat.nsys_lead_nw_d1s, decode.sat.ncu_lead_nw_d1s | 20 + 75 + 170 s | 49.2 | decode chain share (the existing proxy for research T2's chain-tax microbenchmark, which needs code) |
| 22 | moe.sat_r8sweepA_vs_r8 | 100 s | 50.9 | 50_ vs 10_ at bs1/8/16 |
| 23 | bf16.sat.battery_topo | 45 s | 51.7 | filler: cluster capacity of this die vs the judge's |
| 24+ | bf16.sat.duel_r3f1_vs_r2g, moe.sat_r8x_vs_r8, attention.sat_r3w16_vs_r3v2, decode.sat.duel_r3v_vs_lead_nw, moe.sat_r8hyb_vs_r8, decode cbnd guess duels, attention.lab.sat_r3b_tune, calibrations, nearby r2a, labs (r9b, r3bc), selftest_diag, obsolete r2c items | | | only with a fast pull or on resume (each is a paired duel / lab; rules in section 3) |

Considered and rejected: a full 12-shape tournament of all five attention round-3 files (~15 min; 10_ vs 12_ is the
same table, 13_/14_/11_ change 1-3 shapes each, so targeted paired duels answer the same questions in ~4.5 min);
a MoE round-3 tournament (~9 min; replaced by three duels on the changed buckets); running the decode round-3 duels
before the profiles (R3-2 on the judge measures the same file and the cluster-boundary A/B, so the rental adds less
there than on the profiles).

## 2. Commands

### 2a. Before the VM exists (local, ~3 min)

```bash
cd ~/Documents/Repos/MuseSparkKernelChallenge
bash h200/ssh_setup.sh                                              # key + public key for the VM form
bash h200/prep_rental.sh --day saturday --minutes 65 --reserve 3    # exits 1 if preflight fails
# round 3: three checks still queued at 07:45 UTC (attention 916f5b4e, MoE 22f682fd, decode R3-2 61dea5d6);
#   prep_rental.sh shows their state, no manifest branch depends on them (the rules in section 3 do)
# no optional builds are needed; prep_rental.sh --no-fetch skips the okc status calls
```

### 2b. Orchestrator over SSH (the same steps `rental_start.sh` runs)

```bash
H=okc-h200; cd ~/Documents/Repos/MuseSparkKernelChallenge     # alias from ssh_setup.sh --host <ip> (user okc, key okc_h200)
# T+0: checks + pull. Expect NVIDIA H200, 580.x, Disabled, 143771 MiB; sudo-ok; docker-ok; >= 100 GB free.
# Do NOT start the pull if any of these fails (wrong GPU: release the VM; small disk: recreate with 250 GiB).
ssh $H 'nvidia-smi --query-gpu=name,driver_version,mig.mode.current,memory.total --format=csv,noheader;
        df -h /var/lib/docker / | tail -2; grep RmProfilingAdminOnly /proc/driver/nvidia/params; sudo -n true && echo sudo-ok;
        command -v rsync; D=docker; docker info >/dev/null 2>&1 || D="sudo -n docker"; $D info >/dev/null && echo "docker-ok ($D)";
        systemctl list-units --type=service --state=running --no-legend | grep -iE "dcgm|observ|monitor|nebius"'
ssh $H 'D=docker; docker info >/dev/null 2>&1 || D="sudo -n docker";
        setsid nohup $D pull lmsysorg/sglang:dev-muse-spark-open > ~/okc_pull.log 2>&1 < /dev/null &'
# T+0.5: repo (--delete removes files deleted locally; the VM's results / caches are excluded, never deleted)
rsync -az --delete --exclude .venv --exclude .venv-judge --exclude __pycache__ --exclude 'h200/results/*' ./ $H:MuseSparkKernelChallenge/
# T+1.5: the run (detached on the VM; `timeout` only ends the log tail). Minutes = 65 - minutes already used.
ssh $H 'cd ~/MuseSparkKernelChallenge && timeout 25 bash h200/go.sh 63 --reserve 3 --day saturday --privileged --stop-agents'
#   variants: append  -- --skip 'decode.sat.duel_r3b_*'  (e.g. once R3-2 is back)  |  a 30-min test block: go.sh 54 instead of 63
# background, local: results mirror every 60 s
bash h200/pull_loop.sh $H &
```

What `go.sh 63 --reserve 3 --day saturday` runs inside the container: `python3 h200/run_all.py --stamp <UTC stamp>
--deadline <T+61.5 epoch> --py python3 --order h200/order_saturday.txt --plan-name saturday`, followed by
`bash h200/collect.sh --stamp <stamp>`. Environment: `OKC_DAY=saturday`, `TMPDIR=/okc_cache/tmp` and the Triton /
torch-extension caches on the host disk (builds survive a resume and Sunday), host nsys / ncu mounted.

Watching, steering and stopping:

```bash
ssh $H 'tail -n 30 MuseSparkKernelChallenge/h200/results/$(cat MuseSparkKernelChallenge/h200/results/.go.info)/progress.log'
ssh $H 'cd MuseSparkKernelChallenge && python3 h200/peek.py --list'                 # all results so far
ssh $H 'cd MuseSparkKernelChallenge && python3 h200/peek.py prefill.sat.f1_nearby_tsweep'  # per-shape table of one item
ssh $H 'grep -E "fused path|self-test|K3 hoisted" MuseSparkKernelChallenge/h200/results/$(cat MuseSparkKernelChallenge/h200/results/.go.info)/logs/moe.sat_*r8*.log'
ssh $H 'cd MuseSparkKernelChallenge && python3 h200/peek.py attention.sat_nearby_r3_frozen'   # SL lead, per nearby shape
python3 h200/peek.py --list --results h200/results/rental_mirror                     # the same on the local mirror
python3 h200/analyze.py h200/results/rental_mirror/<stamp> --out /tmp/REPORT.md      # full report mid-run (local)
ssh $H 'cd MuseSparkKernelChallenge && bash h200/stop.sh'        # stop after the current item (--now: kill it)
ssh $H 'cd MuseSparkKernelChallenge && timeout 25 bash h200/go.sh <min left> --resume --day saturday --privileged --stop-agents [-- --skip X]'
```

End of the block:

```bash
ssh $H 'cd MuseSparkKernelChallenge && bash h200/collect.sh'      # re-creates the tarball (go.sh already did)
scp $H:MuseSparkKernelChallenge/h200/results/okc_h200_<stamp>.tar.gz h200/results/
# ---> STOP THE VM in the Nebius console now (not from inside) <---
python3 h200/analyze.py h200/results/okc_h200_<stamp>.tar.gz      # -> h200/results/rental/<stamp>/REPORT.md
```

### 2c. Yannic's single command

`bash h200/rental_start.sh okc-h200 --day saturday --minutes 65` (after `ssh_setup.sh --host <ip>`; without the
alias: `okc@<ip>`, the key `~/.ssh/okc_h200` is picked up automatically). Then watch with
`python3 h200/peek.py --list --results h200/results/rental_mirror`, and stop the VM in the console when the run ends
(the script prints the time).

## 3. What to look at, and the decision rules

`progress.log` prints one line per item with its key metrics. `peek.py <item>` gives the per-shape table.
`REPORT.md` has everything after the block. Paired `--vs` numbers: speedup = other file's time / this file's time,
so a value above 1 means the first file is faster.

**Duel CI (review finding 1):** `speedup_ci` is the judge-style CI with its +-1.5% floor; it can never confirm a gain
below ~1.5%. Every "CI low > 1.000" rule below reads the **unfloored** bootstrap CI instead: `ci_raw_lo` in
progress.log, `ci_raw` in `peek.py`, `speedup_ci_raw` in replica.json; REPORT.md's "confirmed" uses it too. It
measures within-session paired noise only; the point-estimate thresholds stay, and every adoption still goes through
an okc check of the exact file.

**P0 (r 0-2):** `env.probe_gpu`, judge values in brackets: `overhead_us_gate` [4.06 us], flush [126 us],
copy [4.33 TB/s], SM clock under load [1980 MHz].
- More than 5% off: read absolute numbers as relative only, and check `env.json` for `clock_lock`.
- `triton_ok=1` is required. If it fails, stop and inspect the image.
- `moe.lab.sat_imports` (the humming import probe of prefill T2 / MoE Test 5): `humming=1` or `k3_trtllm=1` means
  the corresponding Sunday A/B is worth coding tonight (needs code, see `PLAN_SUNDAY_DRAFT.md`).
- `results/<stamp>/stopped_agents.txt` / `dcgm_users.txt`: which DCGM users were stopped (none is fine).

**Calibration** (`judge_speedup`, `speedup`, `ours_time_median_dpct`, `sglang_time_median_dpct`):
- bf16 board file: median |ours d%| <= 3% and replica speedup within +-2% of 1.192 -> later absolute bf16 numbers are
  judge-equivalent after the per-shape offset. Above 5%: offsets only, no absolute claims, and `bf16.sun.flushgate`
  goes first on Sunday. Paired duels and nearby ratios vs SGLang are unaffected either way.
- The other calibrations only run on a fast pull (reading aids): moe any shape |d| > 5% -> MoE absolute numbers
  relative only; attention / decode median |d| > 3% -> absolute numbers relative only; bf16 calib.r2g: a kernel
  family offset > 3% beyond the board file's -> compare Sunday bf16 candidates only within one session.

**(1) The new submit leads** (numbers = the test-block table in section 1):

1. **attention SL nearby** (`peek.py attention.sat_nearby_r3_frozen`; 8 nearby + adhoc 0-4 = q_len 4 B4, decode B48,
   verify B24, page 64 + kv_scale 1/64, heads dp; all sliding):
   - a failed check -> no r3 submit until fixed; the failing shape names the SL gate (L, batch, page, scale, heads);
   - any shape < 1.00x SGLang -> tighten SL's routing guard for that class to the r2a route before the submit (one
     local gate + one okc check of the changed file);
   - every shape >= 1.00x and check 916f5b4e >= ~1.70x -> `10_r3_v2_frozen.py` is submit-safe off the scored shapes
     (Yannic submits). The full-layer nearby shapes run r2a_frozen's code, so they also cover the fallback file.
   - judge_replica runs the adhoc shapes BEFORE the nearby list: a sticky CUDA error on an adhoc SL shape ends the run
     (that alone means no r3 submit). If time is left, re-run the nearby part by hand: `bash h200/gpu.sh sudo -n docker
     exec okc_h200_<stamp> python3 h200/judge_replica.py h200/candidates/attention_decode/round3/10_r3_v2_frozen.py
     --problem attention --nearby-only --no-tests --max-reps 20 --out /tmp/r3nb`.
2. **MoE r8 duel** (`moe.sat_r8_vs_inc`; METRIC `fused`, `selftest_fail`, `speedup`, `ci_raw_lo`, `tests`):
   - `fused` must read `fused path ok`. `using SGLang Marlin fallback` (with `selftest_fail`) = the fix did not hold
     on this H200: no r8 submit; hand the `[prepare]` lines + item 3 to the MoE track.
   - tests 5/5, every rep passing, paired speedup vs the incumbent >= 1.03 with `ci_raw_lo` > 1.000 and every shape's
     `paired_ratio` >= 1.00 -> r8 is the MoE submission once 22f682fd passes >= 1.62 with `fused path ok` in its log;
     1.00-1.03 -> the judge check's number decides alone; a shape < 0.98 -> refreeze that bucket with the incumbent's
     entry first (`freeze_r8.py --override`), then one okc check.
3. **MoE SASS audit** (`moe.sat_sass_k3_r8`; METRIC `k3_hoisted`, `nvcc`, `build_ok`): `k3_hoisted=0` -> the r8 fix
   holds under the image's compiler (the judge compiles with it); `k3_hoisted > 0` -> r8 reads K2's output before it is
   complete on the judge: **no r8 submit** whatever item 2 says (a race can pass a few hundred replays); build or
   `cuobjdump` failure -> read the log, then rely on item 2 + the judge log.
4. **MoE r8 nearby** (`moe.nearby.sat_r8_vs_inc`, paired vs the incumbent, adhoc 0 = bs 40, 1 = bs 1024): no failed
   check and every shape's `paired_ratio` >= 0.97 -> submit-safe off the scored sizes; a bucket with a shape < 0.97 ->
   refreeze that bucket with the incumbent's entry before the final, then one okc check.

**(2) H200-only unknowns:**

5. **attention 13_ / 14_ vs 10_** (`attention.sat_r3n6_vs_r3v2`; shapes 4 = d32 sliding, 10 = v32 sliding; 14_'s 16
   tests first): tests 16/16 and every rep passing; shape 4 `paired_ratio` >= 1.02 -> 13_ replaces 10_ as the next
   attention check; shapes 4 AND 10 >= 1.02 -> 14_ instead; any shape < 0.98 or a failed test -> stay on 10_. Every
   replacement needs one okc check of the exact file (after 916f5b4e, never instead of it).
6. **MoE bulk ring** (`verdict`): S1_GO -> Sunday K1 bulk weight ring (then K2, then W2 before the wait); S1_WEAK ->
   W2 prefetch + deeper CPA stages only; S1_NO_GO -> S2 dequant-once for bs >= 32 and table work. Round-3 caveat:
   compact cp.async rings already lost 5-10% to the register ring at bs <= 32 on the judge, so read S1_GO as a bs256
   (K1) direction; research Test 1's exact-consumer variant (L11 dequant + mma.sync) needs code (Sunday list).
7. **bf16 T5** (`t5_verdict`, `t5_*_marg_tbs`, per-mode `T5 ...` lines): H5_CONFIRM (some mode >= 4.40 TB/s marginal
   between 36 and 64 MiB, intercept <= 2.0 us) -> an lsk variant fed by a bulk-copy ring is the bf16 day-2 item;
   H5_REFUTE (every mode <= 4.25) -> the leaders' ~1.5x is compression: bf16 effort goes to lsk + 12-bit planes;
   H5_UNCLEAR -> read the lines next to lsk_bytes' slope. The `BULK_*` lines are the MoE probe's own rule: ignore.
8. **compress lsk_bytes** (`proj_gain_pct`): >= 3 -> build lsk-cz tonight; 1.5-3 -> only for shapes with
   saving25 - 0.5 >= 1 us; < 1.5 -> park compression for bf16 (with item 7: H5_REFUTE and < 1.5 together mean the
   bf16 gap to the leaders is not explained by our model: say so to Yannic).
9. **prefill quack probe** (`verdict`, `tf_g1_best_m1024up`, `est753_us`, `bw_g1_m64`, `spawned`, `rel_err_g1`):
   H1_GO (G1 >= 600 TF at some M >= 1024 AND T=753 grouped estimate <= 350 us AND G1 at M=64 >= 3.3 TB/s) -> the 1-day
   CuTe-DSL grouped W4A16 kernel at T=753 starts tonight; H1_NO_GO (< 450 TF or estimate > 500 us) -> Marlin stays at
   753, prefill goes to H2/H3; NO_QUACK / NO_API / CALL_FAILED / INCOMPLETE -> read the error line (the script never
   ran on quack before: it is also its own smoke test); `rel_err_g1` > 1e-2 -> the numbers are not trustworthy;
   `spawned` > 0 -> the JIT starts processes: ask before relying on it in a submission.
10. **prefill MoE port probe** (per adhoc shape): bs753 >= 1.20x (either distribution) -> build D on Sunday; bs753 <
    1.10x -> drop D. bs3012 skewed >= 1.65x -> D also replaces deq at 3012 (indicative only: synthetic skew; a margin
    under 5% decides nothing). Read with item 9: H1_GO and D both positive -> H1 first (larger ceiling).

**(1b) Judged submit files off the scored shapes:**

11. **prefill F1 nearby + T-sweep** (adhoc 0-2 = T 1536 / 7000 / 7168, nearby 0-5): first `sglang_time_median_dpct`
    vs F1's own profile (|d| > 5% -> ratios are direction only). Every check passes and every shape >= 0.97x ->
    submit-safe; a failed check on a deq-bucket shape -> restrict deq to the scored T ranges (or T >= 8192) before
    the final; a deq shape < 0.97x -> move that T range to Marlin (T=1536 the likeliest); a Marlin-bucket shape
    (T <= 1506) < 0.97x or failing -> F1's 753-bucket attention / router plan vs cand_sweep1's on Sunday.
12. **decode nearby** (`22_cand_f1b_bf16nw.py` = the checked bytes, 6 shapes): a failed check -> not submitted until
    fixed; any shape < 1.00x vs SGLang or > 15% below the nearest scored shape's ratio -> fix the plan gating (AD_TABLE
    span guard, h128 page gate) before the final.
13. **bf16 nearby** (`nearby_geomean`, `nearby_min`): geo-mean >= 1.10 and every shape >= 0.97 -> submit-safe; any
    shape < 0.97 -> fix that (layer, m-bucket) entry before the final (Sunday runs the full 60 repetitions).

**(3) Profiles:**

14. **ncu_smoke:** `ncu_status=ok`; anything else, see section 4.
15. **bf16 ncu multi:** cuBLAS m128/m256 tensor pipe < 60% and DRAM < 75% (or a split-K reduce > 1 us) -> the wgmma
    swap-AB / CUTLASS stream-K GEMM (research T2, needs code) is worth building; both > 80% -> m >= 128 is at the
    roof, router m >= 64 (T3) instead. `no_instruction` > 10% on lsk/sk/TMA -> SASS shrinking; < 5% closes it. qkv m32
    sk < 3.5 TB/s -> stream-K.
16. **attention SL ncu** (`sl_kernel` at v1 sliding): tensor + F2FP issue dominant -> convert each K/V tile to f16
    once per CTA, read with ldmatrix(.trans); cluster barrier (MEMBAR.ALL.GPU on arrive.release) visible -> partials
    via st.async + mbarrier; `no_instruction` >= 10% -> trim the 34 KB verify SASS.
17. **MoE ncu bs32 (r8):** long_scoreboard on top and DRAM < 70% -> bytes in flight (S1); issue > 60%, or math/mio on
    top -> S2; no_instruction > 10% -> icache (kernels <= 32 KB).
18. **prefill ncu:** G1/G2 tensor pipe >= 80% -> Sunday D/B; below 70% with long_scoreboard/barrier -> prototype C;
    dequant < 3 TB/s -> wider tiles.
19-21. **decode nsys + ncu d1s:** `nsys_status=ok` first. Chain share C = 1 - sum(ncu main-stream kernel times) / S
    (S = nsys replay span): C >= 0.25 or U > 5 us -> N1 fusions (and research T2's chain-tax microbenchmark is worth
    writing); C <= 0.10 -> N2 per-kernel work; in between -> both, pooler first. Pooler or qkv `_skinny` < 3.0 TB/s ->
    port the bf16 m1 kernel (round 3's lsk already does this for T <= 32: compare with the r3 duel if it ran).

**Round-3 refinements and labs (only with a fast pull / on resume):**

22. **MoE 50_ sweepA vs 10_** (bs1/8/16): load-weighted paired >= 1.01 with `ci_raw_lo` > 1.000 -> 50_ replaces 10_
    (one okc check first); else 10_.
- **bf16 r3f1_tmap vs G** (`bf16.sat.duel_r3f1_vs_r2g`; router m32/128/256 scored + m24/48/64/96/192 adhoc, tests
  first): tests pass, the scored router shapes together >= 1.000 and no router shape > 0.3 us slower than G ->
  10_r3f1_tmap is the next bf16 okc check / submit proposal; a gross router regression -> keep G.
- **MoE r8x vs r8** (bs128/256): both `paired_ratio` >= 1.01 -> r8x (30_ / 40_) replaces r8; else drop r8x.
- **MoE 20_ hyb vs 10_** (bs16 only): >= 1.01 with `ci_raw_lo` > 1.000 -> 20_ becomes the lead; < 0.99 -> C6's bs16 is
  dead; in between -> 10_.
- **attention 11_ w16 vs 10_** (shapes 6/8/10): adopt 11_'s entries only if EACH shape wins by > 2%.
- **decode r3 vs f1b_bf16nw** (all 12, judge reps): >= 1.005 with `ci_raw_lo` > 1.000 and all checks passing -> 10_r3
  is the next decode submission once R3-2 passes >= 1.498x; 0.995-1.005 -> R3-2 decides alone; < 0.995 -> keep
  cand_f1b_bf16nw.
- **decode cluster-boundary guesses** (20_ / 21_ vs 10_r3 on T <= 32): >= 1.010 with `ci_raw_lo` > 1.000 and all
  checks passing -> freeze the cbnd plans (R3-2's `[plans_r3b]` if 61dea5d6 is back, else the winning guess) and one
  okc check. Skip both if R3-2's log already has `[r3b]` rows.
- **attention SL TUNE lab** (`attention.lab.sat_r3b_tune`): research Test 1 confirms if SL reaches SD <= 8/11/14 and
  SV <= 10/14/17 us (B1/16/32); a frozen table beating 10_'s by > 2% on a shape -> refreeze (freeze_r3.py) + one okc
  check; merge/cbar1 dominating the slprof phases -> next SL work is the DSMEM merge, not tiles; `[sl-occ]` < 32
  clusters at the B32 config -> the 13_/14_ direction.
- **MoE r9b XD lab:** per bs, an XD 2/4 shape >= 2% faster than XD 1 in FULL -> freeze the `[table]` (freeze_r9.py)
  and duel it against 10_r8 on Sunday. **decode r3bc lab:** freeze the adopted `[plans_r3c]` / `[plans_r3b]`, duel vs
  10_ on Sunday.
- **MoE self-test diagnosis** (confirmation only, buggy r6 hybrid): expected `stage=K3` with pdl dependence. Anything
  else = a second bug r8 may share: read it before the r8 submit.
- **attention r3 vs r2a_frozen** (all 12 + tests): a paired stand-in for check 916f5b4e only if that check never
  returns; **attention nearby r2a_frozen**: only matters if r3 is not submitted.

After the block (Saturday evening):
- Run `analyze.py`; take the REPORT's items 1-4 (the two new leads), 11-13 (nearby of the judged files) and the
  verdicts of 5-10 to Yannic first; then "What beat the submitted file" and the paired-duel table.
- Write the Sunday code items the rules above selected (`PLAN_SUNDAY_DRAFT.md`, "Sunday / needs_code").
- Refine `order_sunday.txt` and `PLAN_SUNDAY_DRAFT.md`.
- Each submit proposal costs one okc check (Yannic queues it).

## 4. Failures

| what | how it shows | do |
|---|---|---|
| VM will not start / no capacity | Nebius console error | other region (eu-north1, us-central1, eu-west1), then Verda 1x (PROVIDER_NOTES) |
| **SSH "Permission denied"** | `ssh_setup.sh` / `rental_start.sh` say ssh failed | user must be the form's (`okc`), not root; key `~/.ssh/okc_h200` (its .pub in the form); VM still booting -> retry in 30 s |
| wrong GPU (NVL, H100, MIG) | `rental_start.sh` FATAL, `go.sh` refuses | release it; `--force` only for profiling-only work |
| **disk too small** | `rental_start.sh` FATAL "< 100 GB free" (no pull started) | stop + delete the VM, recreate with a >= 250 GiB boot disk (minutes lost, not the block) |
| no passwordless sudo / docker not usable / no rsync | `rental_start.sh` FATAL line | cloud-init user needs `sudo: ALL=(ALL) NOPASSWD:ALL` (Nebius form default); `sudo apt-get install -y rsync`; re-run |
| **image pull slow** | `~/okc_pull.log`, go.log "waiting for docker pull (N min so far)" | nothing at first: the order puts value first and the late start cuts from the bottom. Below 20 min of budget go.sh falls back to bare mode (bf16 / Triton only: low value). If the pull is clearly crawling (< 20 MB/s), stop the VM and decide with Yannic: Sunday in another region |
| pull fails (429 / auth) | go.log "docker pull ended without the image" | Yannic runs `sudo docker login` on the VM, re-pull, `go.sh <min left> --resume --day saturday --privileged --stop-agents` |
| **ncu blocked** | `env.ncu_smoke`: `ncu_status=blocked`, ncu items "skipped (needs ncu)" | already `--privileged`. `blocked_dcgm`: read `dcgm_users.txt` / `stopped_agents.txt`; stop the remaining unit by hand (`sudo systemctl stop <unit>`), then `stop.sh --now; go.sh <min left> --resume ...` (re-runs only skipped / unfinished items; builds stay warm). A decision whose ncu half is missing falls back to its timing half |
| nsys missing | `env.nsys_smoke`: `nsys_status=missing/error` | decode rule 13 uses the ncu half only (sum of kernel times vs the replica's graph time) |
| **an experiment crashes / fails** | progress.log `failed` / `timeout` + log tail in `logs/<name>.log` | the runner continues. A failed submit gate means that file is not proposed (section 3 fallbacks). Re-run by hand only if it is a submit gate, the cause is the tool (not the candidate) and time is left: `bash h200/gpu.sh sudo -n docker exec okc_h200_<stamp> python3 h200/judge_replica.py ...` |
| an item hangs (log silent > 3 min past its est) | `STATUS.json` current = the same item | `stop.sh --now`, then `go.sh <min left> --resume --day saturday --privileged --stop-agents -- --skip <name>` |
| **r8 falls back to Marlin on the rental** | `moe.sat_r8_vs_inc`: `fused=using SGLang Marlin fallback`, `selftest_fail=...` | not a tool failure: no r8 submit; keep the log, if time is left, point the diag script at r8 by hand (built for the r6 lineage, untested on r8) (`bash h200/gpu.sh sudo -n docker exec okc_h200_<stamp> python3 h200/candidates/moe_w4a16/lab/selftest_diag.py --cand ... --inc h200/calib/moe/cand_tune3_frozen_bf16nw.296cb762.py --out /tmp/diag8`) |
| SASS audit cannot build / no cuobjdump | `moe.sat_sass_k3_r8` failed (log: nvcc line, `build ok` missing) | the rest of the block is unaffected; the r8 decision then rests on item 2 + the judge log of 22f682fd |
| quack probe fails | `prefill.sat.quack_w4_probe`: `verdict=NO_QUACK / NO_API / CALL_FAILED` | expected risk (first run of that script): the error line is the answer for tonight; no re-run on the rental |
| CUDA fault (illegal address / Xid) | note "GPU unhealthy" | remaining GPU items are skipped automatically; collect, end the block, report |
| SSH drops / VM vanishes | | the run continues detached. The mirror and `results.jsonl` (fsynced per line) keep everything finished |
| forgot to stop | billing continues at $5.40/h | set a phone timer for T+65; the run itself ends at T+62 |
