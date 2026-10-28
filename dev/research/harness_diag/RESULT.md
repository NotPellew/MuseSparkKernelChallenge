# Harness diagnostic 0469 (2026-10-28 19:38–19:41 UTC): the per-shape A/A offset follows the CLONE + CAPTURE order

Setup: 6 A/A blocks (np2b vs `v_aa_np2b`) with the current `ab_block.py` (clone + capture always A then B, line 81), and
6 with `ab_block_capalt.py` (clone + capture in the block order; one-line change), interleaved in one session. Block
order alternates AB/BA. Per-shape geomean of block-median B/A. MEASURED; raw `cur/`, `alt/`, `summary_local.json`.

| shape | current: all / AB / BA | alternated: all / AB / BA |
|---|---|---|
| b1 full | 1.0102 / 1.0116 / 1.0089 | **1.0012** / 1.0128 / 0.9897 |
| b1 full q8 | 1.0038 / 1.0045 / 1.0030 | **0.9988** / 1.0061 / 0.9916 |
| b1 sliding | 1.0059 / 1.0109 / 1.0009 | **1.0014** / 1.0097 / 0.9931 |
| b1 sliding q8 | 1.0030 / 1.0001 / 1.0059 | **1.0007** / 1.0047 / 0.9967 |
| b16 / b32 (8 shapes) | 0.998–1.001 | 0.999–1.001 |

**Reading:**
- Whichever side is cloned and captured SECOND runs ~1–1.3 % slower at the latency-bound batch-1 shapes, independent of the timing order.
- Alternating the capture order cancels the bias on average (all b1 shapes within ±0.15 %), but adds a ±1.2 % per-block order swing.
- Best design: alternate the capture order per block AND pair each A/B block with the same-order A/A block. The run scripts already run A/A block i just before A/B block i with the same order. Then use a paired per-shape test, AB_i − AA_i by block index.
- Root cause (where the second graph's buffers land: TLB / DRAM / L2 placement) is not measured.
