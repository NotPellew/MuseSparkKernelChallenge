# o1_nobarrier HANDOFF (Opus decode lane)

Task (orchestrator 10-29, Yannic GO via KernelLab): Lead 1 of GROKBOT 29p — delete `_boundary1` with O1, NO barrier,
on the decode base np2rr_v2b/cand_v2bw4.py (7e60888d, on the board as 72eeacf8, 2.1229x). Gates: preflight, localwarm,
gate_vj with the RR prepare line, spans vs v2bw4, 6-block A/B + A/A vs v2bw4; orchestrator does reviews + okc check.

## 08:10 UTC 10-29 — built, local gates done, 3 box jobs queued
- `make_o1.py` (299928e6) -> `cand_o1.py` **f806b371**. Design + math in make_o1.py's docstring. Scope **T <= 8** (d1, v1
  shapes): at T 9..16 the two-row form needs the 32-row fused instance, which has no routing warps (registers full).
- Deviation from 29p: 1/rho(s1) is applied explicitly in the combine (R1b saves no work here and would change the MoE
  eps and the fp16 range of its x).
- Sim (MEASURED, CPU/GPU torch, real weights, 4096 random tokens, /tmp/o1sim/flip.py): O1 rounding vs the _boundary1
  path changes top-8 on 2.4 % of tokens; worst judge gap 8.1e-4 (ROUTE_TOL 5e-2). So the ids-exact RR-style check
  would switch O1 off; `_np_o1_check` accepts near ties (fp64 gap <= 2e-3) and compares out / s2 on the other tokens.
- preflight vs v2bw4 (judge nvcc 13.0): VERDICT PASS; all 36 sk2 instances spill 0, war 0; regs equal to v2bw4 except
  o8 (TOKR 8, o projection) 69 -> 72; fused 16-token 86 / 90 (= base). Mangled names changed (new params), so the
  per-instance compare was done by template (script inline in this session).
- KernelLab sk2 WAR analyzer on the dumped SASS: 36 functions, 390 arrives, 97 fence-protected (L1), **0 unprotected**.
- localwarm: o1nb_ bf16_proj built + pushed; A/A copy `v_aa_v2bw4.py` (4a275414, ext names aaw4_) built + pushed;
  all staged in ext_cache/ (gitignored).
- Queued at the END of h200/next_window/queue.txt: opus-o1-gate (25m), opus-o1-spans (25m), opus-o1-ab (35m);
  spans / ab exit 3 unless the gate log has GATE ALL OK and "[o1] O1 on". KernelLab mailbox: 20261029-0909.
- NOT done: box results, sanitizers (do before promotion: synccheck / memcheck kns=sk2_kernel via np2rr_v2b/san_w4.py
  pattern), KB row.

## 08:36 UTC 10-29 — O1 results (MEASURED): NOT promotable; o1b built + queued
- 0573 gate: GATE ALL OK, SOAK ALL OK, CHANGE SOAK ALL OK; "[o1] O1 on ..., worst rel 5.0e-03, near-tie id changes
  12/114 tokens". Prepare 12.5 s on the first (cold) run; 0575's cached prepares 8.7–9.1 s = v2bw4 8.8–9.0 s.
- 0574 spans (v2bw4 / o1 / v2bw4): weighted -0.22 %. o + pr chain 26.5 -> 24.4 us at d1 (-2.1), _boundary2 4.8 -> 6.9 us
  (+2.1): recomputing s1 before its PDL wait does not hide (it launches only when the unpooler's CTAs trigger).
- 0575 A/B vs v2bw4: NOISE, paired 1.0014 [0.9989, 1.0039]; REAL LOSS v1 sliding 1.0084.
- o1b (make_o1.py o1b -> cand_o1b.py ae66a636): s1 written by the fused kernel's routing warps (64 columns per CTA, after
  the k1/k2 hand-off), _boundary2 reverted to v2bw4's. Preflight PASS (36 sk2: 0 spill, war 0; fused 84/90), WAR
  analyzer 0 unprotected (96 protected), localwarm pushed (o1nc_), staged in ext_cache.
- Queued (END of queue): opus-o1b-gate / -spans / -ab (o1b_jobs.sh b2c15cf6, gate writes SOAKS OK, spans/ab guard on it).

## 08:45 UTC 10-29 — near-tie rate + error margins (KernelLab ask)
- 10.5 % (box) vs 2.4 % (sim) is a metric difference: the box check counts ids changed IN ORDER (any swap inside the
  top 8), the first sim compared top-8 SETS. /tmp/o1sim/flip2.py (4096 tokens per scale, real weights): ordered-id
  changes 9.45 / 10.38 / 10.47 % at stream scale 2 / 0.02 / 30 (box: 12/114 = 10.5 %); set changes 2.32 / 2.39 / 1.83 %;
  worst judge gap 5.3e-4 / 6.9e-4 / 7.0e-4 (ROUTE_TOL 5e-2, KEEP_TOL 0.03).
- Gate error margins (gate_vj, 47 cases, worst / judge bound): o1 stream 8.01e-2 / 0.150 (53.4 %), hidden 3.54e-2 /
  0.084 (42.1 %) = v2bw4's 8.03e-2 (53.5 %) / 3.54e-2 (42.1 %); at T <= 8: o1 stream 53.4 %, hidden 40.8 % = v2bw4's.
  Medians at T <= 8: update 7.72e-3 vs 7.67e-3, hidden 5.84e-3 vs 5.88e-3. O1 does not move the margins.

## 08:56 UTC 10-29 — o1b WINS (MEASURED); o1b sanitizers + o1c queued
- 0577 gate o1b: GATE ALL OK, SOAKS OK. 0578 spans: weighted +0.41 %, d1s 78.4 vs 79.6/79.8, v1s 101.3 vs 102.9/102.7.
  Per-kernel incr at d1s v2bw4 -> o1b: o +1.76 (epilogue loads), _boundary1 -4.88, fused +1.20, MoE +1.08.
- 0579 A/B vs v2bw4 (board): **REAL WIN paired 0.9938 [0.9913, 0.9963]**, d1f 0.9745, d1s 0.9763, v1f 0.9863, v1s 0.9843,
  no loss. Stack item (CI low end < 1 %).
- o1c (cand_o1c.py 8021de4b) = o1b + o epilogue inputs in registers before the main loop (o8h instance only) + s1 inputs
  loaded before the k sums. Preflight PASS, WAR analyzer 0 unprotected, localwarm pushed.
- Queued (END): opus-o1b-san (o1b_san.sh 5d4d7b91), opus-o1c-gate / -spans / -ab (o1c_jobs.sh 7091a530), opus-o1c-san
  (o1c_san.sh aa13327f). KernelLab note 20261029-0955.
- Next: item A (T16 routing tail) on the winning O1 file (o1c if it beats o1b, else o1b).

## 09:40 UTC 10-29 — o1c WINS over o1b (MEASURED); sanitizers clean
- 0580 o1b san / 0584 o1c san: synccheck 0 errors, memcheck 0 device errors (sk2_kernel, moe_fused; only the pre-existing
  Triton cuFuncSetAttribute host error), every case PASS with RR on, 0 _route_split.
- 0581 o1c gate ALL OK + SOAKS OK (same [o1] line 12/114). 0582 spans weighted +0.83 % (o1b's session +0.41 %).
- 0583 o1c A/B vs v2bw4: REAL WIN paired 0.9931 [0.9911, 0.9951] (o1b 0.9938 [0.9913, 0.9963]); d1f 0.9677 (o1b 0.9745),
  d1s 0.9723 (0.9763), v1f 0.9796 (0.9863), v1s 0.9811 (0.9843); d16 raw-only losses (not significant after Holm).
