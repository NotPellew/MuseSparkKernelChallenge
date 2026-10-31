# XP1 v2 warm-only launcher (sealed milestone; not a measurement)

Written 2026-10-31 ~14:30 UTC, after `xp1_review_sol.md` (md5 a3450a32a328ad801ffcb157f61d6fe0) finding 1. **Infrastructure check only.** No clean timing, no profile, no
headline, no `ALU9_*` verdict, no claim about ALU headroom. XP1 v1 (`../xp1_alu_headroom/`) and everything it pins stay byte-identical (this directory's `MD5SUMS` pins all of
v1's closure plus the P4 helper, so XP3 and the review's seal are unaffected).

## Question
Does the UNCHANGED v1 build + warm-up pass on the H200 box: sm_90a build of the 90 arms, GPU single-step emulation check for all four op mixes, per-arm numerics for all 90 arms x 6 sizes
through captured graphs plus 5 ragged/adversarial patterns, the SASS gate on the loaded `.so`, and the static-cudart `ctypes` + torch graph-capture interplay? Failure is an informative INVALID, not a result.

## What the launcher adds (the review's termination hole)
One whole-attempt monotonic deadline (default 900 s; step caps build 300 s + warm 480 s + receipts, 45 s reserved for cleanup); each step in its own session; the launcher is a Linux child
subreaper, so every descendant (double-forked, `setsid`'d, TERM-resistant, outliving its parent) is found as the ppid-closure of the launcher and killed (CONT+TERM, grace, KILL loop, reap) on timeout,
SIGTERM/SIGINT/SIGHUP, any exception, after every step and on NORMAL exit; a leftover descendant after a normal exit is itself a failure; `PDEATHSIG` takes direct children down if the launcher is SIGKILLed.
CPU proofs (`test_launcher_cpu.py`, real process trees and signals): A reproduces the v1 job's leak (TERM-resistant child survives its outer group kill); B-E show the launcher kills a session-escaped resistant child
after a normal step exit, at the deadline (bounded by deadline + grace), after an external SIGTERM, and leaves a clean step alone.

## Pass rule (all strict; anything else = `XP1 WARM_V2 INVALID <reason>`, exit 3, no rerun)
`MD5SUMS` md5 equals the root-supplied `--seal` and every entry matches (before the build and again after warm); build rc 0; warm rc 0 and last line `XP1 WARM OK`; `sass_gate_warm.json` pass with 90 rows;
`numerics_warm.json` no errors, 540 size rows ok and 5 pattern rows each over 90 arms; `arm_info.json` 90 arms, 132 SMs, emulation `torch_vs_numpy ok` with 32 steps; `xp1.so` md5 equals the build receipt;
no descendant left running. `warm_timing.json` (v1's 8-rep throwaway timing) is written but never read and must not be quoted.

## Root command (H200 VM, inside okc_dev, repo root; root supplies the supported 1830/3201 clock readback and the exclusive queue; no clock gate is needed for validity because nothing is timed)
```bash
python3 dev/research/h200_explore_2026-10-31/xp1_warm_v2/xp1_warm_launcher.py --seal <md5 of dev/research/h200_explore_2026-10-31/xp1_warm_v2/MD5SUMS as root reviewed>
```
Output `h200/results/xp1_warm_v2_<UTC>/` (refuses a non-empty dir; `--out` overrides). Expected 3-6 min (compile ~1-2 min, warm ~1-2 min); **hard cap 900 s** for the whole attempt including cleanup. Last line `XP1 WARM_V2 OK|INVALID ...`;
`launcher_receipt.json` records steps, caps, containment events, survivors. Queue timeout should be >= 960 s.

## Not covered
Timing, profile, clocks/P4, A/A, completeness gates, the review's findings 2-8 (full XP1 v2 follows in versioned files). The launcher does not defend against a process that is not a descendant of itself.
