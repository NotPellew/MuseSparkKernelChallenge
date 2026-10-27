# Preemptible Hopper dev box (Yannic approved 2026-10-27, ~22:45 UTC) — chosen: **H200 preemptible** (gpu-h200-sxm, eu-north1, policy okc-h200-dev max $2.50/GPU-h, static IP, 500 GiB SSD), SSH alias **okc-h200p**

Why: our local card (RTX 5070 Ti, sm_120) can't run WGMMA, TMA multicast or Hopper clusters, so every Hopper-native
kernel has been developed blind: judge labs take ~12 min per sample and are rationed, and H200 rentals come in 1–2 h
bursts. An H100 has the same sm_90a ISA as the judge's H200, so agents can compile, profile (ncu/nsys), sanitize and
A/B WGMMA/TMA kernels in seconds. Final timing and submit decisions stay on the judge (paired in-prepare labs).

## PREEMPTIBLE setup (Yannic's choice, 2026-10-27)
Nebius facts (docs.nebius.com/signup-billing/pricing-policy, …/compute/virtual-machines/preemptible): you pay the current SPOT price (updates ≤ every 15 min; range $0.79–$4.49 per GPU-hour), not your max; if spot rises above the policy's max the VM is STOPPED (60 s SIGTERM notice) and you restart it manually; disks are kept, DYNAMIC public IPs are not; preemptible VMs only support recovery policy FAIL, so a guest `shutdown` leaves them stopped (compute billing ends, disk keeps billing).
1. **Pricing policy:** name `okc-h100-dev`, **max $2.00 per GPU-hour** (≈ 45 % of on-demand $4.49). We pay the spot price anyway; the max only decides when we get stopped. If the console's current spot is already above ~$1.70, use max = current + ~30 %, but stay ≤ $3.00 — above that, a focused on-demand H200 block (exact judge hardware) is the better buy. Worst case ≈ 8 h/day × $2 = $16/day. Check the H200's preemptible spot too: if it is close to the H100's, take the H200 (judge hardware, 141 GB, 4.8 TB/s).
2. **Static public IP:** reserve/attach a static public IP in the VM's network settings — a dynamic one is lost on every preemption stop.
3. **User data:** paste h200/h100_cloud_init.yaml (idle auto-shutdown after 45 idle min, 60-min grace after boot; `touch ~okc/okc_dev/NO_IDLE_SHUTDOWN` disables it; log `journalctl -t okc-idle`). Confirm on the first idle stop that the console shows STOPPED and billing stops.
4. **How the orchestrator knows it is up:** send the static IP once → `ssh_setup.sh --host <ip> --alias okc-h100`; during a dev window the orchestrator keeps a background SSH watcher armed that wakes it within ~1 min of every boot, then runs `remote_dev.sh up okc-h100` and tells the agents. (Push alternative: with T3 Connect remote access enabled, a T3 webhook can be created that the VM pings from cloud-init on every boot — not available while remote access is off.)

## Rent (Yannic, in the Nebius console; the same project as the stopped H200 VM)
1. Create VM: platform **gpu-h100-sxm**, preset **1 GPU** (e.g. 1gpu-16vcpu-200gb), image **ubuntu24.04-cuda13.0**
   (driver 580.x, Docker + NVIDIA container toolkit), boot disk ≥ 250 GB.
2. User name **okc**. SSH key: paste the output of `cat ~/.ssh/okc_h200.pub` (the same key as the H200 VM).
3. Send the orchestrator the public IP. Expected price ~$2–3/h (check the console). Stop it in the console after
   each block; keep the disk so caches stay warm.

## Bring-up (orchestrator, ~10 min the first time)
```
bash h200/ssh_setup.sh --host <ip> --alias okc-h100
bash h200/remote_dev.sh up okc-h100            # judge image, clock lock, okc_dev container, worker
bash h200/remote_dev.sh status okc-h100
```
Then queue jobs exactly as on the H200: `bash h200/remote_dev.sh queue okc-h100 --timeout <t> --label <l> -- <cmd>`.

## What it is for — and what it is NOT for
| use it for | don't use it for |
|---|---|
| building and debugging WGMMA / TMA / warp-specialized kernels (sm_90a only) | final timing, submit decisions (judge only) |
| ncu / nsys: issue utilisation, stalls, register use, SASS checks (setmaxnreg really applied?) | absolute bandwidth ceilings (H100 HBM3 3.35 TB/s vs H200 4.8; bandwidth-bound times are ~1.4× longer) |
| compute-sanitizer memcheck / synccheck / racecheck in the exclusive lane | decode-layer 80k-context a9 self-checks (~134 GiB, more than the H100's 80 GB) |
| soaks (≥ 2,000 queued graph replays, bitwise) | anything that sends our code to third parties |
| relative A/B of compute-bound variants; quick sanity of bandwidth-bound variants (ratios only) | |

Same as the judge: 132 SMs, ~1.98 GHz max clock, 50 MB L2, 228 KB smem/SM, sm_90a, same judge image.

## Per-block priority list (update before each block)
1. bf16 hybrid (Grok, dev/r13_hybrid/): v18 WGMMA/TMA kernels on real Hopper; ncu of our lsk/lzk at m ≤ 32 (E0).
2. MoE small-batch (Kimi r21k ptx lane, and the next engine round): the TMA-fed consumer; ncu of consumer latency
   (fsk lesson: IPC ~0.39 under a 96-reg cap).
3. Sanitizers + soak for every candidate before its submit.
2b. (moved from H200 #3, Yannic 2026-10-27) ncu of vjeux's `moe_fused` at scored indices 0/3/2/5 and our r20 `moe_gemm` at 0/3: problems/moe_w4a16/VJEUX_H200_REQUESTS.md §1 (use `--cand h200/vjeux_cmp/vjeux/muse_moe_w4a16.py`; register allocation, stalls, SASS — compute-side behaviour transfers to the H100).
4. Decode ports of whatever wins in 1–2 (shapes that fit in 80 GB).

Agents request jobs in their folder's H200_REQUESTS.md (the same file works for the H100; note "H100 OK" when the job
doesn't depend on H200 bandwidth).


## Created 2026-10-27 ~23:30 UTC
- Platform: H200 preemptible (judge hardware, so no 80 GB limit and real bandwidth), not the H100 — the H100-specific limits above don't apply.
- Nebius disables the console's 'Username and SSH key' profile when custom cloud-init is on → h200/h100_cloud_init.yaml creates user okc + key itself.
- No T3 Connect (Yannic) → detection = SSH watcher on the static IP (alias okc-h200p).
