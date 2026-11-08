# Own-start offline session relative to read-only v4 pattern

Inherited mechanics: `session.py`, `stop_plan.py`, `host_memory.sh`, `remote_preflight.sh` copied locally into this
new packet. No v4/v5/v6 or first offline seal bytes changed. No VM tool has been executed in preparation.

Changes: launcher path points only to this packet; shorter work/fetch/stop deadlines (PREREG.md); explicit owner
and numerics-only flags; remote clock-skew check; pinned digest for all image uses; idle state uses its own suffix
and transactional rollback; cleanup inspection accepts only this packet's recorded container and scratch; final
transfer permits only metadata extensions and rejects symlinks; fuse attempts bounded metadata recovery before
its stop; no stage-2b or stage-3 scorer is involved. No inherited timing estimate constitutes current evidence.

Desk preparation after review (not performed against the real ops/results tree here):

```
python3 -B serving/m0e_offline_20261108_v2/tools/prepare_operator.py h200/results/m0e_ops_<UTCSTAMP>
```

Run `date -u` before supplying UTCSTAMP. The helper refuses an existing directory and materializes exact sync
paths/hashes and the seal-check script. It never contacts the VM. In paths.json, owner/T3 records the actual
start window and only then owner_go/numerics_only_confirmed. Running the prepared session is an operator action
outside this implementation task. Copying it into another packet/session is not permission to co-run with v5.

CPU fixtures execute the shell runner with fake hardware/container commands and extract cleanup into a fake
cloud/clock environment. They cover real ordering and failure logic, not SSH, systemd or physical shutdown.
The independent fuse depends on this PC's user manager staying alive. The guest watchdog removes only its
identity-bound container; the cloud's response to stop requests cannot be guaranteed by software here.

V2 changes: strict nonvacuous/count/exclusive-witness evidence; nonzero-magnitude KA codes; clipped final
timer/disarm commands; shared bounded.py process-group runner; sealed emergency_stop.py in place of a
generated shell fuse. Preparation copies and hash-checks both new operator helpers. The cap is unchanged. The runner also forces zero extra idle-lease expiry grace, so its fallback release occurs at the fetch deadline, inside this cap.
The fuse scheduling property is retained for inspection but its live clock accuracy is unverified.
