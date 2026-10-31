# dev/canaries — file lineage (NEVER-SUBMIT test code; four-items item 1 + item 4, 2026-10-31)

Files are never overwritten, so fixes land as new versions. Use the newest one.

- `canary.py`: the canaries C1-C6 + P1 (runs only under dev/gpurun).
- `integrity.py` -> `integrity_v2.py` -> `integrity_v3.py` -> **`integrity_v4.py`** (current defences)
  - v2: 0-dim inputs (k_scale/v_scale) crashed the mutation compare; the result is now snapshotted right after the
    current-stream sync, before the reference runs (v1 read it after the slow reference: moe C3 passed eager).
  - v3: device drain before empty_cache in poison_allocator.
  - v4: checked/graph_checked/fresh_after_timing drain the device before returning (C3 side-stream work on freed,
    reused inputs hit an illegal address on attention/prefill).
- `integrity_matrix.py` -> `_v2` -> `_v3` -> **`integrity_matrix_v4.py`** (Part B driver; same code, imports the matching integrity version).
- `item4_trip.py`, **`item4_trip_v2.py`** (attention timing case SCORED[1]; SCORED[2] floor 0.76 us is below one launch).
- `holes_matrix.py`: Part A (harness as-is). Its printed verdict string is wrong for bf16 `--no-time` (exits before
  "ALL OK"): read the verdict from rc (rc 0 = HOLE, or PASS for P1).
- `serial_build.py`: forces 1 build worker (avoids the parallel load_inline OOM in okc.slice).
- `step0_probe.py`, `step0_one.py`: step 0 runners.
- `run_canaries.py` (not committed): superseded draft.
