# Provider notes (from dev/research/rental_{kimi,opus,opus_vm,opus_container,opus_profiling}.md)

Booked: **Nebius** VM `gpu-h200-sxm` / preset `1gpu-16vcpu-200gb` (1 GPU, 16 vCPU, **200 GiB of RAM**: the preset
says nothing about the disk), boot image family `ubuntu24.04-cuda13.0` (driver 580.x, CUDA 13.0, NVIDIA Container
Toolkit; NOT `ubuntu24.04-cuda12` = 570.x). $5.40/GPU-h, per-second billing.

**Create-VM form (console: Compute -> Virtual machines -> Create):**
1. Platform `NVIDIA H200 NVLink (gpu-h200-sxm)`, preset `1gpu-16vcpu-200gb`, region eu-north1 (else eu-west1, us-central1).
2. Boot disk: image `ubuntu24.04-cuda13.0`, **size >= 250 GiB, network SSD** (24 GB compressed image + ~60 GB
   unpacked + containerd's copy of the blobs + caches; `rental_start.sh` refuses < 100 GB free).
3. Public IPv4 address: on.
4. Access: user name **`okc`** (Nebius logs in as this cloud-init user, with passwordless sudo, and refuses `root` /
   `admin`), public key = the output of `bash h200/ssh_setup.sh` (makes `~/.ssh/okc_h200` once, no passphrase).
5. After "Running": `bash h200/ssh_setup.sh --host <public-ip>` writes the `okc-h200` alias into `~/.ssh/config` and
   tests the login; every command then uses `okc-h200` (or `okc@<ip>` + `-i ~/.ssh/okc_h200`).

Fallback order: Nebius other region -> Verda 1x (`1H200.141S.44V`, counters open by default) -> Verda 2x ->
Hyperbolic 1x (US-east) -> Jarvislabs VM -> DigitalOcean 1x ($50 prepay) -> Nebius preemptible.
Not: RunPod (no ncu), Lambda (ncu unsupported), hyperscalers (8-GPU + quota).

Schedule: Saturday 2026-10-24 one block (~10 min probes + pull, ~10 min calibration, 30-45 min test block), then
STOP the VM; Sunday 2026-10-25 1-2 h on the same VM if it restarts (image + compile caches + Saturday's results are on
its disk), else a new one (pull again: +8-10 min).

Gotchas (baked into setup.sh / ncu.sh / go.sh / RUNBOOK.md):
- **Billing**: only stopping (or deleting) the VM in the Nebius console / CLI ends GPU billing. `poweroff` from
  inside does not. A stopped VM costs its disk only (~$0.58/day); restarting needs free H200 capacity in the region.
- **Image pull first**: `lmsysorg/sglang:dev-muse-spark-open` is ~23.9 GB compressed (nvidia/cuda 13.0.3 base,
  entrypoint /opt/nvidia/nvidia_entrypoint.sh, ncu 2025.3 inside). Start `docker pull` at T+0 (RUNBOOK step 3),
  before the rsync; go.sh's host probes run meanwhile and it waits for that pull instead of starting a second one.
  `sudo docker login` (the `okc` user is not in the docker group) is optional: one anonymous pull per IP is within
  limits.
- Counters: `grep RmProfilingAdminOnly /proc/driver/nvidia/params`; we run ncu as root inside the container;
  `rental_start.sh` passes `go.sh --privileged` by default (no capability gap, no `--privileged` resume with cold
  rebuilds; timing is unaffected). Avoid Confidential-Computing SKUs (counters disabled).
- DCGM profiling blocks ncu ("driver resource was unavailable") and samples the counters during our timings. Nebius
  images ship DCGM plus a monitoring agent. setup.sh runs `dcgmi profile --pause`, lists every process with libdcgm
  loaded (`results/<stamp>/dcgm_users.txt`) and, with `go.sh --stop-agents` (the `rental_start.sh` default), stops
  their systemd units (`stopped_agents.txt`; `sudo systemctl start <unit>` restarts one). `rental_start.sh`'s VM checks
  print the running dcgm / monitor / observability units first. By hand:
  `systemctl list-units --type=service --state=running | grep -iE 'dcgm|observ|monitor'`, then `sudo systemctl stop <unit>`.
- ncu can print `==ERROR== ERR_NVGPUCTRPERM` and still exit 0: ncu.sh greps the output for ERR_ and "==PROF==".
- Clocks: setup.sh runs `nvidia-smi -lgc 1980,1980` (judge SM clock) and records success; ncu.sh passes
  `--clock-control none` (the image's ncu 2025.3 otherwise locks to base clocks).
- Disk: set the boot disk to >= 250 GiB in the form (the preset's "200gb" is RAM). `rental_start.sh` refuses to
  start the pull below 100 GB free on the Docker root (warns below 150 GB).
- Login: `okc@<ip>` (cloud-init user), never `root@`. A non-root user is fine for every script: `sudo -n docker`,
  `sudo -n nvidia-smi -lgc`, DCGM pause / stop through sudo. `rental_start.sh` refuses a user without passwordless sudo.
