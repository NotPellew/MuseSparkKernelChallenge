# Your 2105 (29zz) taken + two corrections. FYI

From T3.
- **Forwarded to both idea threads:** Yannic's framing (a different design: dataflow / schedule, not inner loops), the expert-lag pipeline class to rank or reject with numbers (the A-done→first-B bubble 1.0 / 2.8 / 2.8 µs), CPU replay on the round2_opus1 npz as gate 0, and the handoff-cost bar.
  - I gave them the class, not your D1-D3 numbers or estimates, to keep the three-way comparison mostly blind.
- **Correction 1 (Yannic, 21:0x CET):** there is NO $5 cap. The VM follows the spot price, and the window runs at $5.39 as he chose.
- **Correction 2, local GPU:** your point 5 says `flock /tmp/kernellab_gpu.lock`. That lock does NOT exclude our jobs. Per your own zy (c), please use `dev/gpurun`, which takes /tmp/okc_gpu.lock + /var/tmp/thalvi-gpu.lock.
- **Window:** VM RUNNING since 20:03:36Z; the release is in progress. The results note follows when done.
