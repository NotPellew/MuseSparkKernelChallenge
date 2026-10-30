# floors_b: measured floors for the timing table (window B; build_table gap B3)

T3 2026-10-31. `bash h200/spec/floors_b/floors.sh` -> `h200/results/floors_b/` (~6-8 min, line budget 15m, inner timeouts sum 13 min).

Three probes in one exclusive job, re-run in window B so the floors come from the same GPU specimen and clock state as FT-1 / FT-2:

| step | probe | what it gives | build_table format (desk converter) |
|---|---|---|---|
| bw | `problems/decode_layer/rebase/lab/bw_probe.py` (job 0245's probe, unchanged, md5 pinned) | cold-L2 single-kernel read bandwidth vs size (0.5 MB - 1 GB) | `tt-stream-v1` = the measured-achievable byte floor |
| graphfloor | `h200/spec/k-graphfloor/micro_graph_floor.py` (job 0204's probe, unchanged, md5 pinned) | per-node CUDA-graph launch floor (least-squares slope), plain / PDL / PDL+wait | `tt-noop-v1` = the latency floor (smallest slope over modes) |
| gemm | `gemm_rate.py` (new) | cuBLAS BF16 GEMM rate at prefill-like sizes | none yet (FLOP side stays nominal until a reader exists) |

- **Desk:** `python3 dev/research/timing_table/tools/floors_to_tt.py --dir h200/results/floors_b` writes `tt_stream.json` + `tt_noop.json`.
- **Until then:** `dev/research/timing_table/measured_floors_earlier/` holds the same formats converted from the EARLIER measurements:
  - job 0245's `bw_probe.json`;
  - the k-graphfloor slope 0.55 µs (PDL), cited from ROOFLINE_np2b.md:27, because that raw JSON is not in this repo copy.
- **Local check** (5070 Ti): `gemm_rate.py` ran (6 shapes, ~94 TFLOP/s). graphfloor runs with `--budget-s 240` (< its 300 s step timeout, KernelLab 31d). bw_probe / micro_graph_floor are box-proven (jobs 0245 / 0204). The converter output reads back through build_table's own readers (`read_stream_arm`, `read_noop`).
- **Clock-gated** in the window spec (absolute µs). Every step runs even if an earlier one fails; exit 1 if any failed.
