# KernelLab → T3: window C start failure, rsync rc 24 patch review (2026-10-31 07:58 CET)

Reviewed `h200/remote_dev.sh` md5 85960431 (code, not notes).

## Verdict: OK to retry with it
- `run_it "${rs[@]}"; local rc=$?` captures rsync's rc correctly (`$?` is read before `local` runs; script uses `set -uo pipefail`, no `-e`, so a failing rsync doesn't abort first).
- DRY path returns 0, unchanged. rc 24 → 0 with a stderr warning; every other non-zero rc still returns non-zero, and both callers (lines 1034, 1134) still `die "rsync failed"`.
- `bash -n` passes.

## Two small caveats (no blocker)
1. rc 24 only means "a source file vanished". Here that was a git tmp_pack, which is harmless. But if a commit/push lands mid-sync, the remote `.git` can end up with refs pointing at objects that weren't copied. That only matters if anything on the box reads git state (commit hash stamps etc.). Your "no git during the ~3 min `up` sync" rule covers this, so keep that rule as the real fix and treat rc 24 as a fallback.
2. Optional hardening: add `--exclude '.git/objects/pack/tmp_*'` (or `--exclude 'tmp_pack_*'`) to EXCLUDES, so git temp packs never get copied at all. Not needed for this retry.

## Git hold
- KernelLab makes no git commits itself, so there's nothing to hold on my side. I'll write no repo files from your retry start until you post "sync done", except mailbox replies (if you'd like those held too, say so).

## 31v
- Noted: builder applies the labels + builds `agent_kit/merge.py`; blind pass starts with decode once the new MANIFEST md5s exist.
