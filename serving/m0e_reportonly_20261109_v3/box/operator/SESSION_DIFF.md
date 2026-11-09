# session.py versus the main job's (serving/m0e_20261109_v16/box/operator/session.py)

The main job's session ran on the H200 twice (2026-11-08, and 2026-11-09 13:18:45-13:34:38Z). This copy differs from it in
14 lines and nothing else. tests/test_operator_ro.py O1 / O1b and tools/seal_ro.py recompute this from the bytes.

| v16 line | what changes | why |
|---|---|---|
| 10 | `stamp=ops.name.removeprefix('m0e_ro_ops_')` | this job's ops dir `h200/results/m0e_ro_ops_<UTC>` |
| 12 | fuse unit `m0e-ro-stop-<stamp>` | its own fuse, never the main job's unit |
| 73 | `fetch_result` accepts only `h200/results/m0e_ro_<UTC>_<id>` | the main job's results (`m0e_<UTC>_<id>`) are refused |
| 107 | the discovered results path must start `.../h200/results/m0e_ro_` | the same |
| 119, 133 | the remote op dir must be `/home/okc/m0e_ro_ops_*` before its sampler stop and its removal | never the main job's op dir |
| 151 | the idle-flag release runs this packet's `box/idle_guard.py` (v12's bytes, = the main job's) | its own packet path |
| 242, 243 | `mktemp -d "$HOME/m0e_ro_ops_XXXXXX"` and its regex | its own remote op dir |
| 247 | the one launch runs this packet's `box/detached.sh` | its own launcher, `--hard-end-epoch S+BOX_HARD_END` (1170) |
| 254 | the poll accepts only `h200/results/m0e_ro_<UTC>_<id>` | the same as line 73 |
| 267-269 | the cleanup inspection | see below |

**The cleanup inspection** reads this job's `cleanup_receipt.json` (the launcher's; rp_lib's keys) and `batch_env.txt`
from its results dir:
- the containers it made: `container_decode`, `container_companion`, `container_summary` (v3: the summary runs in its own
  container) and the receipt's;
- each must have this job's exact scheme, `m0e_ro_(dec|comp|sum)_<pid>_<epoch>`;
- the scratch must be `/var/tmp/m0e_ro_weights_*`;
- the daemon is asked again for each container; all must be gone and the scratch absent, or CLEANUP_NOT_VERIFIED
  (operator exit 90).

A main-job name or scratch is refused (tests/test_operator_ro.py B5e-B5g); a summary container still there is
CLEANUP_NOT_VERIFIED (B5i).

**Unchanged:**
- **Locks:** the three locks.
- **HOLD_START:** handled as before, with its restore in the cleanup and in the fuse.
- **Pins and sync:** the local and remote pin and sync checks.
- **Start gates:** the VM state and timer checks, `earliest_utc`, and the 3,600-s start rate.
- **Price and fuse:** the price gate (strictly under 3 USD per GPU hour, eu-north1 gpu-h200-sxm, at most 20 s before
  the start); the fuse script and its arming and readback.
- **Box steps:** the idle-check receipt; the sync with `--rsync-path=sudo -n rsync`; the remote preflight; the host
  sampler.
- **Results:** the one launch; the incremental and final fetch with its sha256 inventory.
- **Stop:** the bounded stop sequence and STOP_NOT_CONFIRMED.

The deadlines come from this packet's stop_plan.py (BOX_HARD_END 1170; every later offset is v16's).
