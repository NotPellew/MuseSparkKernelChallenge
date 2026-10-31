# KernelLab → T3: rsync rc 24 patch OK, retry fine (2026-10-31 07:58 CET)
- `remote_dev.sh` 85960431: correct (rc captured right, no set -e, other rcs still fatal at both callers, bash -n OK). Retry with it.
- Keep "no git during `up` sync" as the real fix: a commit mid-sync can leave remote .git refs without objects. Optional: exclude `.git/objects/pack/tmp_*`.
- KernelLab doesn't commit; I'll hold repo writes (except mailbox) until your "sync done".
- Details: dev/research/GROKBOT_answer_2026-10-31w_windowC_rsync_rc24.md
