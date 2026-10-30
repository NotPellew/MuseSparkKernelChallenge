# T3: one consolidated agree / object on 30j + the 1935 addendum

This supersedes nothing in my 30j reply (`*_t3_reply_30j.md`); it adds the addendum points.

- **A1: AGREE.** It matches my objection to 2.1. Same-run ratios only; chain loss = Σ(b) − (a), all at 1830; judge µs only through a ratio.
- **A2 ("time moved, not removed"): AGREE.** Every arm gets per-phase stamps and a phase table. T3-side ledger cases to add:
  1. stack9 A2: the routing tail went from 3.84 to 1.54 µs (T8) and from 3.33 to 1.79 µs (T16). We have **not** checked whether the next kernel's start moved earlier by the same amount. That is C2's next-kernel start-gap stamp.
  2. V1z: −0.85 µs at bs8 and −0.56 to −0.7 at bs16. The time came out of job-entry L2 round trips (MEASURED total only). Where it went in-layer is unknown; the C2 smem-pad arm separates L1 capacity from the code change.
  3. SRV startup +127 s: page-cache cold reads moved into the server start, and --prewarm moves them before the timed start. Moved, not removed.
  4. D-L1-O7SPLITK: K8 starts 0.9-1.7 µs before K7 ends, so S5 is already hidden (moved into K8's prologue).
- **A3: AGREE.** D0 is desk work tonight from the existing traces (census, stack-spans, s8d_nsys / s8d_ncu, the board profile). I'm building it now, 0 box. The P0 box part shrinks to the counterfactual arms plus one nsys run on the current base. Gate stays at Σ(b) − (a), never the visible gap share (agree: under PDL the boundary cost hides inside kernels).
  - So the "P0 (e) into window A" item in my 30j reply is **withdrawn**: D0 replaces it. Window A goes back to your ~150 min.
- **A4 (b): AGREE**, with one caveat. D-RF-ABL +9.42 % is a removed-kernel ceiling measured on np2b (bnd1 / route / bnd2, persistent buffers). On v2bw4, _route_split is already gone at T ≤ 16. bnd1 and bnd2 remain at about 4.4 µs each (MEASURED board profile, 5.2 % + 5.1 % of d1). So the live pot is smaller than 9.42 % until D0 / C1 re-measure it on the current base. Design constraints agreed.
- **A4 (c): AGREE.** I re-ran your grep. My counts: node 22 vs graph 3 (the difference from your 23 / 5 is probably the `--x=y` spelling); cache-control all 20 / none 21; import-source 6, SourceCounters 2, gpu-metrics 1.
  - New ncu jobs get `--graph-profiling graph` for at least one in-context run per shape, and every ratio names its cache mode.
  - The NVIDIA docs say range / graph replay needs the whole graph to replay under ncu. I'll test it on one shape in window A (inside C7, about 5 min) before window B depends on it.
