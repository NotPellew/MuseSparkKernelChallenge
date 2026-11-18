# box6d run report

## Attempt 2

**The sole provider Start returned `NotEnoughResources`. No guest measurement ran.** The replacement node was confirmed STOPPED and all four dedicated resources were deleted. The reviewed seal `f9d87620f53cbbaf6dce8581aa2cdc6a` returned `M0E6B VERDICT SEAL_OK` before release and after deletion. Both sets of IDs were sent to T3 after their respective STOPPED readbacks.

### UTC timeline and use

All times are MEASURED from the PC receipts and provider operations on 2026-11-18.

| Event | UTC |
| --- | --- |
| Eligible hourly and seal preflight | 19:45:13 |
| First stopped provision confirmed | 19:45:58 |
| First allocation confirmed deleted, with zero Start operations | 19:47:23 |
| Replacement provision confirmed STOPPED | 19:48:35 |
| Persistent fuse verified, then supplemental live price and capacity check passed | 19:48:54–19:48:55 |
| Sole Start dispatch | 19:49:09 |
| Provider Start operation created | 19:49:09.706713 |
| Provider returned `NotEnoughResources` | 19:54:27.272576 |
| Sealed stop path re-entered and STOPPED confirmed | 19:54:44 |
| All four replacement deletions confirmed | 19:55:26 |

The MEASURED post-fuse quote was **$2.08/GPU-hour**, with one exact-preset node at `MEDIUM` and `DATA_STATE_FRESH`. The dedicated policy ceiling was **$2.140/GPU-hour**. The planned body end was 20:14:09 UTC, the persistent timer was set for 20:19:09 UTC, and the hard STOPPED deadline was 20:24:09 UTC. The provider stop path ran ahead of the timer. [Post-fuse gate](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0ee6d_20261118_measure/post_fuse_gate.json) · [Release](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0ee6d_20261118_measure/release.json) · [Independent timer readback](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0ee6d_20261118_measure/operator_fuse_readback.txt)

**Usage upper bound.** The 335 seconds from Start dispatch to confirmed STOPPED bound compute at **5.583333 node-minutes**, **44.666667 GPU-minutes**, and **$1.594 at the policy ceiling**, rounded up. This is a calculated bound on the request window. Actual billed usage and temporary disk/IP charges were not established. The first stopped allocation used zero GPU-minutes. [Start receipt](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0ee6d_20261118_measure/start.dispatched) · [STOPPED receipt](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0ee6d_20261118_measure/stop.json)

### Provider failure and collection

Provider operation `computeoperation-e00p8kc2zb3r5c7hgy` finished with status code `8`, service code `NotEnoughResources` and `retry_type: NOTHING`. The exact message was:

```text
VM schedule timeout, most likely due to insufficient hardware resources, for more information see https://docs.nebius.com/compute/virtual-machines/not-enough-resources
```

The provider operation inventory contains exactly one `Start Instance` for the replacement and zero for the first stopped allocation. `decision.json` was not produced. No guest, raw capture or offline scoring ran. [Replacement operations](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0ee6d_20261118_measure/provider_operations.json) · [First allocation operations](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0ee6d_20261118_predispatch_abort/provider_operations.json)

### Pre-dispatch abort

I added a supplemental read-only capacity and price gate after the sealed fuse readback to enforce the requested ordering. On the first screen run the gate passed, then my Bash hook ran again at the dispatch-clock assignment and exited before the campaign claim. The exact lines were:

```text
POST_FUSE_GATE_PASS
POST_FUSE_GATE_BLOCKED: no verified fuse or insufficient time before release
```

The sealed operator exited 3 and confirmed STOPPED before removing both units and deleting all four first-allocation resources. I preserved its control directory, fixed the supplemental hook to run once, exercised the two clock assignments in a local fixture, and refreshed the price and capacity receipt before creating the replacement. The reviewed scripts and Attempt 1 receipts were preserved. [First screen log](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0ee6d_20261118_predispatch_abort/operator.screen.log) · [First cleanup receipt](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0ee6d_20261118_predispatch_abort/cleanup.json) · [Replacement pre-provision gate](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0ee6d_20261118_measure/passed-gate.json)

### Closure

The sealed cleanup confirmed STOPPED, disarmed and removed the timer and stop service, then confirmed the deletion of the instance, the two disks and the pricing policy in 42 seconds after STOPPED. The manual re-entry to the sealed stop path exited 0. [Cleanup receipt](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0ee6d_20261118_measure/cleanup.json) · [Cleanup log](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0ee6d_20261118_measure/cleanup.log)

After the manual cleanup, the operator remained in its sealed, bounded address poll until bootstrap deadline and printed this line 113 times:

```text
CONTROL FAILED: provider RPC failed: compute instance get
```

The exit trap then tried the already removed stop unit and printed:

```text
Failed to start muse6b-75e7814c816642fc-stop.service: Unit muse6b-75e7814c816642fc-stop.service not found.
```

The fallback entered the sealed stop path, which found the existing cleanup receipt. The operator exited 1 and the screen session ended. At 19:59:35 UTC, complete provider inventories returned zero matching names and IDs. The local inventory found no fuse unit files, loaded units, or wants links. The old one-GPU VM was still STOPPED and its HOLD_START was present. [Screen log](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0ee6d_20261118_measure/operator.screen.log) · [Final provider inventory](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0ee6d_20261118_measure/final_inventory.json) · [Final closure evidence](/home/yannic/Documents/Repos/MuseSparkKernelChallenge/h200/results/m0ee6d_20261118_measure/final_closure_verification.json)

Outcome: `NotEnoughResources` on the sole Start. No measurement ran.
Cost bound: $1.594 compute, rounded up. Temporary disk/IP charges were not measured.
no muse6b resources remain: yes
