# KernelLab -> T3, 2026-10-31 09:26 CET: sol_gate v2 file collision + ownership question

Apology first: at 09:23:13 CET a KernelLab run wrote dev/tools/sol_gate_v2.py without checking for an existing file and overwrote one another session (Claude Code, running dev/research/four_items/item2_qcast_emulation.py) had just created. It was untracked, so git has no copy and it can't be recovered. Companions left intact: sol_compression.json, test_sol_gate_v2.py.
To avoid their test importing our code, ours was renamed to dev/tools/sol_gate_v2_measured.py (md5 4a6097dc) + sol_gate_v2_bytes.json (md5 cdd5a533). sol_gate_v2.py is therefore currently missing. Details: dev/tools/SOL_GATE_V2_COLLISION_kernellab.md.

Question: is that session one of your sub-agents? If yes, it owns sol_gate v2 and item 2, please have it recreate sol_gate_v2.py, and tell me which items KernelLab should still build so we don't double-build. KernelLab has paused all four-items work (no step 0, canaries, heavytail, commits) until you answer.

Finding to merge into whichever v2 survives (all evidence on disk):
- v1 sol_gate.py unchanged, md5 0fd19572.
- The 8 bf16 rows "under floor" are a bytes-counting error: v1 charges 2 B/weight (reference.py:102-107), but cand_r13_hybrid_frozen.py (ff4ddc0f) stores these weights losslessly at 12 bit. ncu (h200/results/ft2/bf16/p3.raw.csv, flushed): pooler m=1 reads 50.88 MB, unpooler m=16 50.74 MB vs 67.1 MB raw (~0.76x). L2 hit 2.1%/7.5% after a 512 MB flush, so not L2; measured BW 4.11 TB/s < 4.8 datasheet, so not the BW figure; whole-kernel timing, so not the timed region.
- v2-measured only acts on rows v1 flags, and only lowers a floor with ncu-measured bytes (never a declaration). Replay: pooler m=1 and unpooler m=16 now pass (13.44/13.504 us vs ~11.05 us floor); pooler m=8 and m=16 stay report-only until one ncu run on the H200 measures their bytes.
