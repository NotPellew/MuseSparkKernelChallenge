# Candidate C H200 retry

T3 owns one fresh start and a verified stop. The absolute cap is 55 GPU-minutes at a fresh eu-north1 spot quote strictly below $3/GPU-h. The prior start was at 07:59:10.476091 UTC on Nov 18. The earliest whole second satisfying the one-hour interval is **08:59:11 UTC**.

Before release, check the 56.70 GPU-minute conservative balance and verify the new batch, gate and measurement paths are absent. Insert the single proposed held line from queue.txt. Supply SEAL from the independent handoff. Check the packet and queue parser, then capture one release epoch and persist it in the operator receipt.

```bash
set -euo pipefail
box=serving/m0e_v2i_20261118/C/box2
bash "$box/run.sh" "$SEAL" --check
bash h200/release_batch.sh "$box/request.spec" --check
release=$(date -u +%s)
deadline=$((release + 3300))
fuse=$((deadline - 300))
```

**Before the VM start**, arm and verify the independent stop timer for exactly `$fuse` with the previously exercised 180-second bounded stop service. Save its readback. **After boot and before releasing the measurement via host_entry**, the operator sets and reads back a fresh regular `/home/okc/okc_dev/NO_IDLE_SHUTDOWN` with removal bounded by this run’s absolute window. Verify the queue guard and idle protection, keep the fuse armed, and remove the flag during cleanup. This flag is operator procedure. Arrange the post-boot flag check before calling the release script. The previous shutdown's cause is unknown.

```bash
bash h200/release_batch.sh "$box/request.spec"
# After verifying the guard and bounded flag, launch through T3's detached host procedure.
# Pass both saved epochs from the operator receipt to the host on its first invocation.
ssh -o BatchMode=yes -o ConnectTimeout=10 okc-h200p \
  "cd ~/MuseSparkKernelChallenge && setsid nohup bash $box/host_entry.sh $SEAL $release $deadline >h200/results/m0ec2_20261118_gate/host-entry.log 2>&1 </dev/null &"
```

Use the existing watcher to collect all three fresh paths under `h200/results/m0ec2_20261118_{batch,gate,measure}`. Stop as soon as the batch drains, or on failure. Verify STOPPED before disarming the fuse and record actual elapsed GPU-minutes. At a release epoch of `1794992351` (08:59:11 UTC), the fuse is `1794995351` (09:49:11 UTC) and the absolute deadline is `1794995651` (09:54:11 UTC). For a later release, calculate both values once from that release epoch. The host refuses an over-cap deadline, including after a delayed queue handoff. Raw A/C are frozen B controls and raw B is candidate C. [Decision rule](PREREG.md)
