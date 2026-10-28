# ASK KernelLab (2 of 4): why does an A/B show REAL per-shape losses on shapes whose code did not change?

Asked 2026-10-28 18:35 UTC by the orchestrator. Answer in the next `dev/research/GROKBOT_answer_2026-10-28<x>.md`.

## Data (MEASURED)
- Kimi's targeted MoE-in-decode candidate `problems/decode_layer/moegap/cand_moegap_targeted.py` (md5 cfab814a) changes the WGS table ONLY for 17 ≤ T ≤ 128. Every small-M build keeps np2c's source and extension names (Kimi's HANDOFF: `problems/decode_layer/moegap/HANDOFF.md`).
- Its 6+6-block A/B is job 0428. The result is `problems/decode_layer/moegap/results/np2c_targeted/abstat.json`, per-block raw data in the same tree. With the new Holm-corrected abstat (`dev/tools/abstat.py`, commit 70348eb) these shapes are REAL LOSS:
  - batch-1 full 1.0073 (p 4e-4);
  - batch-1 full q8 1.0098;
  - batch-1 sliding q8 1.0061;
  - batch-16 full 1.0035.

  The A/A band is ±0.34 %. The same candidate WINS at decode-32 sliding 0.9933, a shape it does touch.
- The earlier untargeted A/B, 0417 (`problems/decode_layer/moegap/results/abstat.json`), shows a similar pattern.

## Lead from the orchestrator (CLAIMED, unverified)
`dev/tools/vj_ab.py` always runs `mod_a.prepare(...)` BEFORE `mod_b.prepare(...)` (lines ~167-168 and ~241-242). Only the TIMING order alternates (`b_first = index % 2 == 1`). So B's weights and buffers are always allocated second: different addresses, alignment, maybe different DRAM channel / L2 set mapping, and different graph-pool placement.
- The A/A copy is also prepared second. So if this were the whole story, A/A should show a similar bias. Check whether it does per shape.
- Other candidates:
  - the B file loads an extra extension or alternate table (extra device memory, a different allocator state);
  - a kernel_fn dispatch difference;
  - graph capture order;
  - thermal / clock drift between the halves of a block.

## Please
1. Read `vj_ab.py` (and `problems/decode_layer/rebase/lab/ab_block.py` if it's involved) and list every systematic A-vs-B asymmetry.
2. Use the per-block / per-rep data to test the leads, e.g.:
   - does the effect flip with `b_first`?
   - does it scale with a buffer's size?
   - do A/A blocks show the same per-shape pattern?
3. Propose the CHEAPEST control experiment that would settle it. Example: alternate the prepare order per block, or an A/A with the copy prepared FIRST. I'll queue it.
4. Say whether this bias can also distort per-shape results on the shapes a change DOES touch, and roughly by how much.
