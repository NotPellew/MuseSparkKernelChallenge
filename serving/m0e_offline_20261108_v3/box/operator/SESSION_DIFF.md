# Offline v3 operator changes

The v2 operator pattern is retained: one separate start, one detached launch, explicit activation flags,
exclusive locks, strict price and spacing gates, the same 30-minute cap, independent fuse, and fetch before stop.
Runtime paths point only at this v3 packet and older read-only pinned inputs. No serving/m0e_20261105_v* file is edited.

HOLD_START restoration failures are now logged as CRITICAL and cannot suppress either the session's stop sequence
or the independent fuse's fetch/stop/status sequence. A failed restoration never produces CLEANUP_COMPLETE or
disarms the fuse merely because the VM is observed STOPPED. Diagnostic log writes in the fuse cannot suppress stop.

Transient regular *.tmp files are excluded from result safety size/suffix inventory, transfer, and final SHA256
inventory. Durable metadata suffix restrictions, size limits, and rejection of every symlink remain in force.
CPU fixtures replay the real safety/hash snippets on private files, with fake ssh/rsync only.

The idle guard is byte-identical to v2. N2, N3, N4 and N6 are retained as stated notes in REPORT.md.

Desk preparation after the required different-vendor clean re-check:

```
python3 -B serving/m0e_offline_20261108_v3/tools/prepare_operator.py h200/results/m0e_ops_<UTCSTAMP>
```

Run date -u before supplying UTCSTAMP. The helper creates a fresh directory and materializes exact sync paths,
hashes and source-copy checks. It never contacts the VM. T3 records the already-decided GO carry-over in
DECISIONS.log beside the seal, fills the approved start window and activation flags, and performs the live price
and hourly-spacing gates. That log is an operator-side receipt outside this packet's content seal; the builder
neither creates it nor asserts that a live launch or clean re-check has occurred.
