# bf16 descriptor32 actual0868 — phase analysis (2026-11-02)

Owner artifact: `dev/research/problem_owners_2026-10-31/bf16/descriptor32_actual0868_analysis_v1/`
(`REPORT.md`, `analyze_0868.py`, `tables.json`, `input_manifest.json`, `lane_windows.json`, `lanes.html`, `FREEZE.sha256`).

## Preserved verdict

**INCONCLUSIVE_AA.** No accepted regression and no accepted gain; no A/A rerun, no block addition, no threshold rescue, no rescoring.
Frozen packet: A/B `0.9626971818735209` CI `[0.9488043831496129,0.9767934048857341]`, all six A/B ratios `<1`;
A/A `0.9983093723128327` CI `[0.9831341191842893,1.0137188643951685]`, fails the fixed 1% band.
Clean gross process medians `9.376–9.952 us`; same binary `f23ce54394b352fcf7e221b46c3287d2232ff0908fb39d436fe429b3af950b3a`, 0 builds.
No current BOARD/decode/serving/stress claim; queued_2000 UNRUN.

## Measured phase WHY

- Clean: all six A/B block ratios `<1`; B medians `9.792–9.952 us` vs A `9.376–9.600 us`; mean block B−A `+0.368 us`
  (range `+0.192…+0.576`). But same-policy A/A ratios swing `0.9767–1.0171`; A/A CI is wider than 1%.
  Process-static offsets: A medians span `224 ns`, AA span `224 ns`, same-policy A−AA per block reaches `224 ns`,
  while within-process half-median drift is `≤32 ns`. P4 clocks constant `1830/3201 MHz`, util `68.1–71.2%`;
  the offset cause is **UNKNOWN**.
- Profiled (descriptive nsys, never clean): op mean A `6.417568` / B `6.789719 us`, B−A `+0.372151 us`
  (`21.9×` the two-profile spread); flush `641.453300/641.506027`, B−A `+0.052727` (`0.33×` spread);
  pre-gap `−0.014793`, post-gap `−0.048595` (both below spread); cycle B−A `+0.361401`, closure `−0.000089 us`.
  The apparent B-slower delta is inside the op, not flush or gaps — but profiled durations do not replace clean.
- Mechanism is **CLAIMED, not measured**: same `.so`, two instantiations (`ESC_COMPACT false→true`, both 60 regs,
  same `[512,1,1]/[256,1,1]/4096 B` geometry). A does one coalesced 32-lane escape load; B does lane-0 4 B
  descriptor load → shfl → bounds decode → count-lane escape load, two dependent global loads before the payload.
  `+0.372 us` is consistent with one extra dependent load round-trip; whether latency/issue/cache is **UNKNOWN**.
  No in-kernel phase stamp, counter or HBM observation. Logical metadata `524288 B` (A) vs `20212 B` (B),
  `25.94×`, Δ`504076 B`; logical payload `12582912 B`; observed_hbm_bytes `null`; floor `null`.

## One prospective falsifier (prereg, not acceptance)

One fresh process, same bank/binary/flush/graph construction, `4096` clean replays per arm, paired ABBA×2048
(`8192` total, same envelope as one clean worker). Metric: median paired clean `d_i = gross_B,i − gross_A,i`
(flush excluded); 95% CI from 6 contiguous `682–683`-pair blocks, packet t95 df5 form. `θ = 0.0950 us`
(1% of A clean median `9.499 us`; ~3× 32 ns event quantization; 26% of observed `0.372 us`).

- `Δ >= +θ` → edit X: in `i2_escape_entry<true>` / `v18s_gemv` prologue, issue lane-0 descriptor load, then the
  first descriptor-independent payload `v18s_ldw` batch, then shfl/decode + count-lane escape load; keep the
  warp-uniform bounds traps. Codegen twin: preflight.py no new spills, 60-reg baseline or better, SASS diff prologue-only.
- `Δ < +θ` → edit Y: keep `ESC_COMPACT=true` (25.94× smaller metadata); next single move is payload-body
  x-load/`ST` pipelining, not descriptor decode.

Ports to the whole problem: o-bank GEMV is one layer GEMM and the descriptor helper is shared across banks. A
confirmed ≥1% per-op cost extrapolates (CLAIMED, not measured) to ~`22.3 us`/decode step if it recurs in 60 layers;
a <1% result validates compact metadata for the serving repack. Not a test-noise claim; no BOARD result.

## Boundaries

Only new files in the owner artifact dir plus this note; no old source/packet/seal/result/claim edited; old analyzer
not run/rewritten; no A/A rerun, block addition, threshold rescue, rescoring, new compile, GPU/H200/SSH/queue/okc/
GrokBot/network use, or git mutation. ncu not used (clean_excl not measured from gross; bucket UNKNOWN). No HBM
traffic/floor/SASS/spill claim.
