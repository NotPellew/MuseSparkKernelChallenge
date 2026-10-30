# P4 clock validity of window-B timing jobs: PRE-REGISTERED (T3, 2026-10-31 ~00:58 CET, before any window-B result was read)

**Why:** window B part 2 ran without the clock gate. The gate targets sm=1980, but this box runs a flat 1830 MHz, so the gate can never pass. KernelLab 31h asked for a post-hoc rule, written down before the data.

**Rule** (tool `tools/p4_validity.py`; build_table wiring follows once the D7 builder's edits to this dir have landed):
- A timing pass counts only if its own nvidia-smi 100 ms log, over BUSY samples, shows:
  1. SM clock min == max (expected 1830 MHz; reported, not a condition);
  2. memory clock min == max;
  3. no slowdown bit in any busy sample: 0x4 SW power cap, 0x8 HW slowdown, 0x20 SW thermal, 0x40 HW thermal, 0x80 HW power brake, 0x200 board limit, 0x400 reliability.
- **Busy** = utilization > 0 %.
  - MEASURED on window A's C7 logs: clean-timing jobs rarely reach 50 % at 100 ms sampling (`clk_time.csv`: 2 of 138 samples ≥ 50 %, 20 > 0). A 50 % cut would leave every timing job INSUFFICIENT.
  - The ≥ 50 % count is printed alongside.
- Fewer than 10 busy samples = **INSUFFICIENT**: reported, not VALID.
- **INVALID** = the job's numbers are marked INVALID in the table, never re-interpreted, and the job goes to the window-C rerun list.
- **Which logs gate:**
  - The rule gates the TIMING passes only: the A/Bs, FT-1 P1 / P1s / P2, FT-2 P1 / P2, phase `times`, floors.
  - ncu-pass logs are reported but never gate anything: ncu numbers are never time, and the base-clock subset is INVALID here by design.
- **Test on real box logs** (window A, `h200/results/c7_ncu_clock/`): `clk_time` / `clk_nsys` / `clk_node_none` / `clk_graph_none` VALID at 1830 constant; `clk_node_base` / `clk_graph_base` INVALID (1500-1830). A synthetic SW-cap log is INVALID.

**Table header note (KernelLab 31h):** the power tail (waitbench 132 SMs × 16 warps, 5 × 10 s, + smoke) ran mid-window, right after A1 and before floors / FT-2 / FT-1. There was no clock or power-limit change, only a thermal soak. The P4 rule covers it. Don't compare the floors_b numbers with a cold-box run without this caveat.

**Mid-run fetch** (KernelLab 0036): read-only, `nice -n 19 ionice -c3` on both ends, `--bwlimit=20000`, run only while M1 (ncu) is on the box. Start / stop UTC go to `h200/results/windowB_2026-10-31/midrun_fetch.log`. Any F1 / M1 / A1 timing row whose run window overlaps it is flagged "fetch-overlap".
