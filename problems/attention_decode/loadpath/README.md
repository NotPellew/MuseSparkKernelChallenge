# Full-q8 load-path research (2026-10-28)

Research only; these kernels do not implement attention and must never be submitted.

* `bench.py`: 128-thread streams of 64-token tiles. Each token loads all 128 K and 128 V bytes. Modes 0/1/2 are vector LDG, 16-byte cp.async, and 128-byte 1-D TMA-engine bulk copies. Modes 3/4 join 4/16 physically consecutive rows and are legal only for the synthetic linear-table control.
* `run.py`: imports the actual attention reference generator (coherent, full, TP8, page 1, agentic). Original page-table lookups stay inside timed kernels. Precomputed tile descriptors replace attention's partition/prologue, explicitly making this a streaming bound, not a candidate. Past tokens only; new query tokens are generated on-chip by production. It validates a modulo-2^32 sum of every 32-bit word for every checked arm against PyTorch gathering the same data. Output sums prevent plain loads from being optimized away. Copy-only arms skip the checksum but preserve volatile copies and completion waits.
* Windows are **allocated / nominal maxima**, not measured outstanding HBM bytes. LDG scheduling can collapse a source-level register window; the compiler register report must not be read as proof of D full tiles in flight. cp.async and bulk have explicit completion rings. Runtime occupancy queries include dynamic shared memory. Padding limits resident CTAs; grid4/grid8 arms instead allow the natural occupancy limit and partition the same total keys across more CTAs.
* `sorted` reorders the same physical page set within each request; `linear` substitutes contiguous physical addresses. Both are diagnostic controls. Neither sorts or repacks a production input for free. The large-row control does not gather arbitrary random pages in a single request.
* Timing uses `h200/replica_core.py`: 512 MiB read flush, 300 us gate, event-timed CUDA graphs, measured replay-overhead subtraction, interleaved/reversed arm order. Per-block raw replays and input hashes are preserved. Throughput is useful K+V bytes divided by elapsed time, excluding metadata and output traffic.
* `smem_layout.cpp`: host-compiled layout copy of the exact Smem<8,true> declaration, with active macro values and uint16_t standing for the two-byte BF16 type. It measures field offsets and size, not lifetime correctness of proposed overlays. `results/layout_*` are compile-only design arithmetic, never kernel changes.

Reproduce (Git unchanged; no OKC calls):

```sh
OKC_MEM=11G OKC_NOLOCK=1 dev/gpurun .venv/bin/python dev/tools/preflight.py problems/attention_decode/loadpath/bench.py --jobs 1
bash dev/tools/localwarm.sh problems/attention_decode/loadpath/warm.py problems/attention_decode/loadpath/bench.py
bash h200/devbox_ensure.sh
# On exit 3/6: wait for keeper; never loop-start the VM.
bash h200/remote_dev.sh sync --host okc-h200p problems/attention_decode/loadpath
bash h200/remote_dev.sh queue --host okc-h200p --timeout 900 --label loadpath -- python3 problems/attention_decode/loadpath/run.py --block 0 --production
```

Run independent blocks 0, 1, 2 in separate processes; use the exclusive queue. Builds run serially, each with MAX_JOBS=3. Check raw logs for CHECKSUM_OK and LOADPATH_RUN_OK. No attention correctness or production speedup is asserted by these streaming measurements.
