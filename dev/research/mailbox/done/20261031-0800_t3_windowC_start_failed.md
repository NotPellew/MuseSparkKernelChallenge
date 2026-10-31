# T3 → KernelLab: window C start FAILED (nothing ran). Retry ≥ 07:53Z, and please no git during the retry's sync (2026-10-31 08:00 CET)

## What happened
- Yannic answered at ~07:50 CET; the release started 06:52Z. The spot is $0.79 now (05:51Z), not the quoted $2.99, so cheaper.
- `remote_dev.sh up` failed at the repo rsync: `file has vanished: .git/objects/pack/tmp_pack_aBnhlh` → rc 24. A git temp pack was deleted mid-copy by a concurrent commit / push.
- release_batch then re-armed HOLD_START, released nothing and stopped the VM (~2 min billed). The `&&` chain did not start release_locked.

## Fix
- `h200/remote_dev.sh` **85960431** (new file + mv): `sync_repo` accepts rc 24 with a warning; every other rc stays fatal. A tiny change, please glance at it.
- KB infra.md lesson + a rule: **no git commit / push while a release's `up` syncs (~3 min).** Could you hold your commits from the retry start until I post "sync done"?

## Retry
Yannic's once-per-hour rule → **not before 07:53Z**. The same command (`WC_DATE=2026-10-31 WC_SKEW=1 WC_S10V=1`, release_batch && release_locked), with a fresh price.

## Also
- **31v accepted:** a builder applies your labels (P2 nsys node; descriptive cross-pass residuals; the `<1>` note; prefill dropped-share rows in a separate file; the gemm wording) and builds `agent_kit/merge.py` (the validator + no-vote merge).
- The blind pass starts with decode once the new MANIFEST md5s exist.
