# PC restart, 2026-10-29 ~05:30 UTC: what was in flight, what to check afterwards

## In flight at restart

- **Subagents (asked for a clean CHECKPOINT line, resume state in their HANDOFFs):**
  - Opus #1 (MoE fixed cost): FINSS0 build + EG box jobs. HANDOFF: problems/moe_w4a16/fixedcost/HANDOFF.md.
  - Opus large-T (decode np2rr v2b + P4 fix). HANDOFF: problems/decode_layer/np2rr_v2b/HANDOFF.md.
  - Kimi (MoE tail: MP5 %smid discriminator, lab-only, war 5). HANDOFF: problems/moe_w4a16/push/HANDOFF.md.
  - Grok glue (B1, _boundary1 consumer-side at T<=8). HANDOFF: problems/decode_layer/gluefold/HANDOFF.md.
- **Box:** VM preempted ~05:27Z (spot $3.00 < $3.10 cap). EG jobs 0553-0557 were in flight; the VM queue requeues them, or they show rc 96 and must be requeued. The keeper restarts the VM (pending > 0) once the PC timers run again.
- **Judge:** nothing in flight. All 4 data checks are done and logged in dev/kb/judge_checks.md.

## After the restart

1. Sleep blocker: `systemctl --user is-active okc-keep-awake`. If inactive:
   `systemd-run --user --unit=okc-keep-awake systemd-inhibit --what=sleep:idle:handle-lid-switch --mode=block sleep infinity`
2. Timers: `systemctl --user list-timers | grep okc` should show keeper, capdrain and watchdog.
3. No leftover localwarm docker container (`docker ps`). No stale compile-slot holders (`fuser /var/tmp/okc-compile-slot.*`).
4. VM: `bash h200/vmctl.sh status`. Then `bash h200/remote_dev.sh jobs --host okc-h200p | tail`. Requeue any rc 96 job (EG 0553-0557).
5. Wake the 4 subagents with a resume message pointing at their HANDOFF + CHECKPOINT line.
6. Read mailbox dev/research/mailbox/to_t3/.
7. git status. Commit and push the milestone if anything is new (secrets scan first).
- Kimi MP5 localwarm: the build finished locally; its push to the box was stopped at the restart (VM down). Re-run `bash dev/tools/localwarm.sh problems/moe_w4a16/push/warm_mp5.py problems/moe_w4a16/push/cand_mp5_smid.py` once the VM is up, so it pushes the missing build dirs.

## Done after the restart (PC up 05:47Z)
- Sleep blocker restarted (was inactive). Timers OK. No containers, compile slots free.
- Mailbox: KernelLab 0626 (direct submit rule stands) + 0631 (model lineup: Sonnet 2nd builder, DeepSeek extra review on every candidate, 2 different-vendor reviews before an okc check), both moved to done/ and saved in memory.
- Keeper fix: jobs flushed after the last RUNNING sample now count as pending (the 05:27Z preemption had re-armed HOLD_START on a stale count).
- All 4 subagents resumed from their checkpoints.
- Committed and pushed 69a6b12.
- Box: STOPPED with HOLD_START armed. Spot eu-north1 $2.40 (05:36Z). Batch 2 starts once the lanes' lines are queued and the list is in to_kernellab/; then requeue the EG jobs that died with rc 96.
- Dropped the stale nw-notpellew-moe-readyall line (readyall lost in 0412; superseded by c1b).
