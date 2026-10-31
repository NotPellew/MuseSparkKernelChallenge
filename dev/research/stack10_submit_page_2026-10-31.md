# stack10 submit page (D6), window B, 2026-10-31

Filled by `dev/research/kernellab_tools/d6_page.py` from `d1_triage_windowB.json` (D1, `d1_triage.py`). No number on this page was typed by hand.

## The decision for Yannic

**Submit stack10 now, wait for the K=30 skew test in window C, or not submit (keep v2bw4 on the board)?**

Two pre-registered gates say *no submit without your call*: B1.1 (one shape is a REAL LOSS) and B1.3 (bit-identity FAIL). B1.2 passes. KernelLab's read: stack10 is a real 1.75 % aggregate win; both red gates are probably measurement/comparator artefacts, but neither is proven to be.

| option | what it means | risk |
|---|---|---|
| A. submit now | stack10 replaces v2bw4 (uses 1 decode submit) | the d32-sliding loss is real (≈1.0039 B/A on that shape) and/or the skew FAIL is a latent race |
| B. wait for window C (KernelLab's suggestion) | run the K=30 skew rate test (prereg v3) and the balanced d32-sliding A/B; submit only if both pass | needs your GO for window C box time |
| C. don't submit | keep v2bw4 on the board | forgo the 1.75 % aggregate win |

## Gate verdicts (most important first)

| gate | verdict | numbers |
|---|---|---|
| B1.1 timing vs v2bw4 | **FAIL (gate: per-shape REAL LOSS -> no submit, Yannic decides)** | aggregate: geo 0.9825, A/A-corrected 0.98251 [0.98210, 0.98293] p=5.4e-16 -> win 1.75 %, CI end 1.71 % > 1 % band: PASS; A/A geo 0.99999; abstat says REAL WIN; Holm REAL LOSS: batch 32, ctx 80000, layer sliding, page 1, spread agentic, dist soft (1.0039 [1.0018, 1.0060] p=0.0053 REAL LOSS (v1 NOISE)); v1 rule regressions: none |
| B1.3 skew / numerics | **FAIL (pre-registered bit-identity rule)** | 11 fail, 0 inconclusive, 0 warn; smem 4 TINY2/MID launches, values [147328] (want 147328): OK; reference check false: 0; memcheck: ERROR SUMMARY ['1'] (literal pre-reg '0 errors': FAIL); API-call errors [('CUDA_ERROR_INVALID_VALUE', 'cuFuncSetAttribute')], of which known Triton loadBinary probe 1, other 0; device memory errors 0 -> memory-only reading: PASS; trap hits 0 |
| B1.2 gate/soak/judge/synccheck, both O1 states | **PASS** | O1 on: 8 checks, all OK / 0 errors; O1 off: 8 checks, all OK / 0 errors |
| clock gate | FAIL (all reads) | target 1980 vs box flat 1830-1830 MHz; part 2 ran ungated; P4 per-job validity decides timing (pre-registered 31h) |
| P4 clock validity | {'VALID': 29, 'INVALID': 6} | INVALID: h200/results/ft1/attn/p3/clk_ncu_base.csv: INVALID SM clock not constant (1500-1830 MHz); h200/results/ft1/decode/p3/clk_ncu_base.csv: INVALID SM clock not constant (1500-1830 MHz); h200/results/ft1/moe/p3/clk_ncu_base.csv: INVALID SM clock not constant (1500-1830 MHz); h200/results/ft2/prefill/smi_p1A.csv: INVALID SM clock not constant (1290-1830 MHz); slowdown bits: sw_power_cap 26/43; h200/results/ft2/prefill/smi_p1B.csv: INVALID SM clock not constant (1275-1830 MHz); slowdown bits: sw_power_cap 27/40; h200/results/floors_b/smi.csv: INVALID SM clock not constant (1440-1830 MHz); slowdown bits: sw_power_cap 3/25. None of these is a stack10 gate. |
| J2 Q1 (try_wait hint) | NOT POSITIVE (lead closed) | trywait−none 1.222 W, trywait_h−none 1.26 W; 3× rule False, ≥2 W False, W_min>W_max True (128.22 > 127.80) |
| job integrity | OK | 39 jobs, 38 rc 0, non-zero [['0728-nw-t3-s10-skew-b', 1]] (the B1.3 FAIL itself) |

## B1.1 in two readings (the gate is not changed after the fact)

- **Pre-registered (abstat v2.1, order-stratified, Holm over 12):** batch 32, ctx 80000, layer sliding, page 1, spread agentic, dist soft = REAL LOSS -> gate FAIL.
- **Paired per-rep median B/A − 1 on that shape, by block order (%):** ab arm AB [0.88, 0.48, 0.56] (mean 0.64), BA [0.25, 0.29, -0.02] (mean 0.18); A/A arm AB [0.05, 0.06, -0.03] (mean 0.03), BA [-0.04, 0.12, -0.06] (mean 0.01).
  The loss is larger when stack10 is captured second (AB order) while A/A is flat in both orders, so it is order-dependent; a small real loss on this one shape is still possible (the BA-order mean above is its size if so). The old v1 rule calls it NOISE.
- Every other shape: WIN or NOISE; b1 shapes win 3.4-6.2 %. d32 full (the watch item from the okc check) is 0.9984 [0.9970, 0.9998] p=0.035 NOISE (v1 NOISE).
- Board context (single draw, not a gate): okc check b51f1ab5 PASS 13/13, 2.144x [2.112, 2.176].

## What is still unproven

1. **B1.3 is a comparator problem, not a bug** (KernelLab 31l/31q, T3 REPORT f08a328e agree): every stack, v2bw4 included, gives bit-different output on ~70 % (per 31q / REPORT) of repeated same-input calls (fp32 atomic order); TINY2/MID SASS is identical to stack9; reference checks pass. Not proven: a latent race. Decides it: the **K=30 rate test, prereg v3** (`dev/research/skew_ratetest_prereg_2026-10-31_v3.md`, md5 449a9ce4, scorer `dev/research/kl_skew_ratetest_v3.py` md5 cf72aa22), window C, needs your GO. Optional, your call: the fp64-accumulator lab build (cost per T3 0215: 2-4 h desk + ~10 min box), which should make calls bit-identical.
2. **B1.1 d32-sliding loss** is order-dependent and v1-NOISE; the balanced d32-sliding A/B prereg (aeb14cae) resolves ~0.4 % effects per its own power note; an effect the size of the BA-order mean would likely stay UNRESOLVED.
3. memcheck: the literal '0 errors' rule fails on the known Triton `loadBinary` cuFuncSetAttribute probe present in every stack's sanitizer log; 0 device-memory errors. The memory-only reading is what v2/v3 pre-register for window C.
4. B1.1 has no smi log, so P4 can't be checked for it (interleaved A/B; the clock affects both sides).

## Sources

- D1 output: `dev/research/kernellab_tools/d1_triage_windowB.out.txt` / `.json`; B1.1 re-run equals stored verdict.json: True.
- md5: abstat.py ed4338f0, merge_ab.py a3977ba0, p4_validity.py d6ec8217, cand_stack10.py 1c7a451e, cand_v2bw4.py 7e60888d.

## T3 additions (script-appended from the cited files; no number typed by hand)

### Where d32 sliding's time moved (FT-1, same window B, one process; `h200/results/ft1/decode/ft1_decode.csv`, shape idx 4 = d32s)
- P1 clean total: v2bw4 163.12 µs, stack10 163.584 µs, time_shift 0.464 µs (consistent with B1.1's AB/BA mix).
- Per kernel (nsys rule A, stack10 − v2bw4; one process, per-kernel rows near the per-kernel noise: indicative only):
  - experts   `okc::moe_fused`: +0.320 µs (nsys 90.656 µs)
  - pooler    `sk2<2,32,2,2,2,2>`: +0.256 µs (nsys 14.416 µs)
  - router    `sk2<2,32,1,1,8,1>`: -0.240 µs (nsys 4.896 µs)
  - o         `sk2<2,32,2,2,2,2>`: +0.192 µs (nsys 4.736 µs)
  - unpooler  `sk2<2,32,4,2,2,2>`: +0.192 µs (nsys 13.68 µs)
  - qkv       `sk2<2,32,3,1,4,2>`: -0.177 µs (nsys 11.312 µs)
  - attention `attn_kernel`: +0.080 µs (nsys 10.128 µs)
  - glue      `_boundary1`: -0.080 µs (nsys 4.736 µs)

### Root cause of the B1.3 FAIL (`dev/research/s10_numerics_2026-10-31/REPORT.md` f08a328e, Opus, written blind to KernelLab 31l; both agree; the numbered findings verbatim)
- 1. **stack10 runs stack9's device code (MEASURED).** The SASS of the TINY2 / MID builds is byte-identical; only the source-path identifier differs. TINY, main, attention and bfp load the same modules. The only runtime difference is the dynamic shared-memory request of TINY2 / MID: 147,328 B instead of 214,912 B.
- 2. **stack8d, stack9, stack10 and the board file v2bw4 are all non-deterministic at the bit level (MEASURED).** In every gate soak, about 70 % of repeated same-input calls differ bit-wise from the first call: v2bw4 0.719, stack8d 0.690-0.719, stack9 0.687, stack10 0.680-0.708, with 4,800 calls per gate.
- 3. **The non-determinism comes from two fp32 atomic reductions whose summation order depends on timing (DERIVED from source; consistent with every observation):**
- 4. **On the H200, stack10's outputs come from the same small closed set of discrete rounding outcomes as stack9's and stack8d's, at the same frequencies (MEASURED, skew tensors).**
- 5. **The B1.3 and window-A bitid FAILs are comparator artefacts, not a V1z effect (MEASURED).** Both comparators assumed a bit-deterministic base and sampled it 3 to 5 times. The T1 O1-on FAIL value **3.2e-4** is identical in stack9's own bitid against stack8d (job 0680), where no V1z is involved.
- 6. **The memcheck error is Triton's oversized-smem probe, which pre-dates stack10 (MEASURED).**
- 7. **No evidence of a race. A race is not excluded by proof.** The determinism-by-construction test in section 3 would close that.
- 1. **Attention split-KV merge.**
