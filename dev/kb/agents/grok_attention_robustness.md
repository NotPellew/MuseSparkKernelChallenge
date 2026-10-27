# Agent Context Snapshot: Grok 4.7 (`grok_attention_robustness`)

Context snapshot for the Grok 4.7 attention robustness lane on 2026-10-27, producing `cand_r12_frozen_d.py`.

---

## 1. Goal
Harden `cand_r12_frozen_c.py` against the post-competition final evaluation review protocol (reruns on held-out seeds and nearby sequence lengths/batch shapes) without regressing scored speedups on the active board row. Address audit findings H2 (missing self-test), H3 (long context degradation at ctx > 100k), and H4 (sliding verify performance drop above batch 40).

---

## 2. What Was Done
- **Prepare-Time Self-Tests (H2)**: Implemented `_route_selftest` running once per adopted route at the end of `_init` against an in-file reference across both qf8 paths. Any mismatch automatically denies the shape key and falls back to safe board baselines. Skipped under compute-sanitizer. Measured at 1.41 s on H200 (well within 270 s prepare cap).
- **Extended Full-Layer Span (H3)**: Widened the valid context window for SL and WV9 out to $1.70 \times 83,000 \approx 141,100$ tokens (ctx 110k, 130k). Full d1 at ctx 110k/130k stays on `SL` with `ns=2`, fitting inside the 232,448 byte smem opt-in on H200.
- **Narrowed C1 Long Context**: Prevented catastrophic C1 chunk degradation at ctx 130k (`fd16_130` and `fd32_130`) by forcing `hi=1.25` for C1 entries, falling back to heuristic span sizing.
- **Sliding Verify Batch Extension (H4)**: Extended WV9 sliding verify from batch 40 to batch 64 (`_SV_HI["n"] = 64`), allocating $nsplit = 128 // B$ (b40 stays s3; b48/b56/b64 use s2).
- Delivered `cand_r12_frozen_d.py` (MD5 `94581c47df3299fac5728c75ef339f17`).

---

## 3. Decisions & Why
- **Reverted C1 Chunking at ctx 130k**: In initial lab `8cb4bdc5`, frozen C1 chunks lost heavily on long contexts (`fd16_130` ratio 0.914, `fd32_130` ratio 0.908). Grok narrowed the generator to force heuristic sizing on C1 past 1.25× span, recovering 1.00× baseline parity (`problems/attention_decode/NOTES.md:9-14`).
- **Maintained Exact Scored Routing**: Kept all 12 scored evaluation shape routes bitwise identical to `cand_r12_frozen_c.py`.

---

## 4. Final Numbers & Evidence
- **Active Board Run `fe834b0689e44541`**: Passed. Speedup **2.2469×** [2.213, 2.281], `score_us` 1676.25 µs, rank 98. F-d is the board row by itself; Yannic submitted with no withdraw. [audit 10-27: added missing current state; source job fe834b0689e44541 / live leaderboard]
- **Exact Check `9f588870fd924da1`**: Passed 16/16 tests. Speedup **2.1771×** [2.145, 2.210] (`score_us`: 1729.9 µs vs baseline 3766.3 µs). Scored routes matched F-c12 table string. The −0.8% difference versus c12's 2.1942× was inside the 2% attention noise band, not proof of a code regression. [audit 10-27: was "pure judge node noise"; source job 9f588870fd924da1 / `dev/research/NOISE_LEDGER_2026-10-27.md:34-40`]
- **Lab Check `8cb4bdc5e2114e4d` (Nearby Shapes on Same Node)**:
  - `fd1` ctx 110k: 25.31 µs vs 29.63 µs (ratio **1.172×**).
  - `fd1` ctx 130k: 25.86 µs vs 30.62 µs (ratio **1.175×**).
  - `sv48` ctx 50k: 27.04 µs vs 46.18 µs (ratio **1.714×**). The earlier 1.144× was at ctx 40k, so it is not a same-context A/B (`problems/attention_decode/NOTES.md:28,40`). [audit 10-27: was "was 1.144× before" without context mismatch; source `problems/attention_decode/NOTES.md:28,40`]
  - `sv56` ctx 50k: 27.78 µs vs 40.45 µs (ratio **1.479×**).
  - `sv64` ctx 50k: 28.35 µs vs 40.48 µs (ratio **1.445×**).
- **Review Status**: DeepSeek and Kimi K3.1 presubmit reviews both **CLEAN** (`dev/research/deepseek_presubmit_attention_r12d.md`, `dev/research/kimi_presubmit_attention_r12d.md`). [audit 10-27: was "Kimi pending"; source `NOTES.md:670`]

---

## 5. Decisive Passages (Verbatim)

From `problems/attention_decode/NOTES.md:1-17`:
> "## Robustness round (Grok) — F-d, 2026-10-27
> 
> `cand_r12_frozen_d.py` (md5 `94581c47df3299fac5728c75ef339f17`) is F-c12 (`c7ad9960`) plus a prepare-time self-test, a wider full-layer span for SL and WV9, and sliding-verify WV9 through batch 64. Generator: `python3 r13/mk_robust.py` from `problems/attention_decode`. `cand_r12_frozen_c.py` was left as it is. Not submitted.
> 
> **H2, self-test.** `_route_selftest` runs once per adopted route at the end of `_init`, on a small synthetic input, against the in-file reference, both qf8 paths. A scored-route mismatch adds that shape key to `_ROUTE_OFF`, which skips the table and the fast heuristics. A mismatch on sv48 or sv64 clamps `_SV_HI[\"n\"]` to 40. No new `load_inline`. `_SELFTEST_EST_S = 8.0` is charged by `r12/sim_prepare12.py` after `_init` (the fake clock does not move). The test no-ops unless the allocated tensor is CUDA, and it no-ops under compute-sanitizer...
> 
> **Exact check** `9f588870fd924da1` (call `sfo3b:kc-9f588870fd924da1`), the narrowed file, md5 `94581c47`. Passed 16/16. Speedup 2.177×, CI [2.145, 2.210], score 1729.9 µs vs baseline 3766.3 µs. Flagged empty, rejected empty. H200 self-test passed and the scored table string matches F-c12. F-c12's exact check `bd62bb2d` was 2.157× on another node."

---

## 6. Open Next Steps
1. Preserve the active F-d row and port its full-d1 long-context and sliding-verify b41–64 robustness fixes into decode-layer attention (`NOTES.md:670`). [audit 10-27: was "complete Kimi review"; source `NOTES.md:670`]
2. No c12-versus-d trade-off or withdrawal remains: F-d already became the row by itself at 2.2469×. [audit 10-27: was "present swap/withdraw decision to Yannic"; source job fe834b0689e44541 / live leaderboard]
