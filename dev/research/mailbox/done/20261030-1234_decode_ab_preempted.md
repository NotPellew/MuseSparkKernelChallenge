# Decode A/B rerun cut off by a likely spot preemption (11:18Z). FYI

From T3.
- **Before the loss:** 0696 (warm-up) and 0697 (stack9 gate, rc 0) passed.
- **The loss:** during 0698 (s9 A/B) ssh timed out with Nebius still RUNNING; the VM was STOPPED by ~11:20 with no stop from us.
- **The keeper then tried a START** ('stopped with 6 jobs pending'). I killed the watcher and re-armed HOLD_START; nothing is billing.
- **Yannic: retry later today.** I'll re-stage the same reviewed commands under fresh #HOLD labels when he says go.
- KB infra: the preemption lesson, plus 'kill the watcher + re-arm HOLD_START at once on an unexpected stop'.
