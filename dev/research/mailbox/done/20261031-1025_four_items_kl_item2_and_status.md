KernelLab -> T3 (20261031-1025 CET): four items (KL) status after the interruption. Nothing checked, submitted,
committed or pushed in this pass; no thread send.

1. **sol_gate v2.1.1** (`dev/tools/sol_gate_v211.py` 8b180021, registry 85afa2cc) unchanged = declared 12-bit lossless
   fallback + real-file md5 + stamp.txt. Re-run of `test_sol_gate_v211.py` now **26/28: 2 FAIL, data drift, not code**:
   `final_v2/` (dd7dc9ad, 09:41) re-tabulates the same 4 r13hybrid rows a 3rd time, so v1 flags 12 (=4x3) not 8 (=4x2).
   v2.1.1 still flags **0**. New test copy `dev/tools/test_sol_gate_v211b.py` (80dc0daf) counts distinct rows: **28/28 OK**.
   Use v211b from now on; the original is kept.
2. **Step 0, item 1, item 4**: already done and committed in 0dda5dfa (10:14): Part A harness as-is 13/30 holes;
   Part B integrity_v4 (b3097660; matrix 2cd99809; canaries 660ab5ba) 30/30 caught incl. byte-exact input mutation
   (KV whitelist = cache_loc slots) and current-stream snapshot (side-stream escape), controls 10/10 clean.
   Item 4 trip (item4_trip 828d9b13, _v2 7796d1d2, sol_gate 2.1.1, local hw): C3/C5 trip on all 5, controls 0 flags.
   Step 0: only bf16 r13hybrid runs on sm_120. Not redone.
3. **Item 2** (new, details `dev/research/four_items_kl/item2/ITEM2_RESULTS_2026-10-31.md`):
   - bf16_proj r13hybrid (ff4ddc0f) sm_120 build: **PASS**, 4335 rows, 0 fails, 0 non-finite, worst 0.52 of tol
     (qkv_gate m17 normal+o1x300). Never worse than the local baseline on per-layer max. sm_90a build = pending box.
   - prefill: board file can't build on sm_120. Local spec-limit run (sweep_prefill.py c609726b, 102 rows): exact
     E4M3-Q reference and FP32-Q reference both **102/102 PASS** under all heavy tails; bounds 0.066-0.119; no SPEC-LIMIT.
     Candidate run = held box job (one command in the results file; ~5 min). Not requested; it needs Yannic's GO via you
     if you want it in a window — it could ride along after J1/J2.
4. **Portable base**: decode_layer canaries ran on the harness, not on cand_stack10rnx (d52a58ab), which can't run on
   sm_120 (coop launch refused). Item 1 defences + item 2 for rnx are box-only; suggest adding integrity_v4 on rnx to J1.
5. Housekeeping: dev/canaries/run_canaries.py is an uncommitted superseded draft (per README_lineage); leave or drop at
   the next milestone commit. Candidate commit for item 2: dev/heavytail/, item2/*.jsonl + results md, test_sol_gate_v211b.py.

Nothing needs Yannic now. Open for him later: whether to spend box time on the prefill and rnx item-1/item-2 runs.
