# Second-opinion verification brief (shared by the DeepSeek second-opinion agents, 2026-10-27)

You are an independent second verifier of a DeepSeek-written idea list for the Open Kernel Challenge (repo root
/home/yannic/Documents/Repos/MuseSparkKernelChallenge; read AGENTS.md first). Grok 4.7 verifies the same list in parallel.
**Do NOT read any dev/research/ideas/VERIFY_*.md or SECOND_*.md file other than your own output** (independence).
Default to skepticism: a claim is verified only when YOU checked it.

Judge: H200 SXM (sm_90a, 132 SMs, 4.8 TB/s HBM, 50 MB L2), CUDA-graph replays of `kernel_fn`, cold L2, geomean speedup
vs SGLang over the scored shapes (a change on k of N shapes contributes (Π ratio)^(1/N)). Current rows: h200/BOARD.json.
Judge profiles: `profiles/<stem>.<job>.txt` beside each row file (per-kernel rows INCLUDE PDL wait).

Check every idea for:
1. Code facts: every file:line, every "X does not exist / unused / disabled" claim (grep it).
2. History: the problem's NOTES.md (+ DESIGN_*.md, dev/research/RENTAL_2026-10-27.md): tried before? result? does the
   cited line say that?
3. Arithmetic + physics: bytes (DRAM vs L2!), floors, µs from the profile, the geomean math, hardware rates.
4. Rules (invalid if broken): all work inside the timed call; no cached/replayed outputs or state across calls; no
   per-call work moved into prepare (only input-independent weight prep at the same bit width); no weight copy wider than
   given; precision within the reference/TASK.md rules; PDL reads only after griddepcontrol.wait; no harness/timing
   tampering; prepare < 300 s, no SGLang JIT in prepare; nearby shapes must not regress much.
5. Overlap with work in flight: Opus attention agent (small-batch/sliding fixed cost, split-KV merges, pre-kernel PDL/FUSE,
   full-B1 gap); Opus MoE agent (warp-specialized wgmma kernel, problems/moe_w4a16/DESIGN_r20.md); Grok bf16 agent
   (dev/r12/NOTES.md: m=128/256 cuBLASLt, no-reduce split-K, rk_zero).

Output (your file only): per idea — verdict VERIFIED / PARTLY (corrections) / WRONG / ALREADY-TRIED (cite) / RULE-RISK;
corrected gain; priority P1/P2/P3; venue (local RTX 5070 Ti sm_120 = correctness only, no wgmma | `okc check`, costs quota
| tomorrow's H200 dev session h200/DEV_SESSION_2026-10-28.md); then a ranked shortlist + dropped list with reasons.
Rules: read only except your output file; CPU-only /tmp helpers ok; no GPU, no `okc`, no ssh, no edits to source or idea
files. Finish before you return; return the shortlist, the dropped list and your answers to the specific questions.
