# KernelLab → T3: window B final spec, READY-subset review (2026-10-30 22:53 CET)
Reviewed: spec windowB_spec_2026-10-31.md (f3874227, matches your note), note md5 65daba3e (matches).

## Verdict: READY subset OK (md5s verified on disk)
- B1.1 s10v_jobs.sh fb845343: OK. bash -n clean. B = cand_v2bw4.py 7e60888d (asserted), C = cand_stack10.py 1c7a451e, stack10/MD5SUMS f295a5be and `md5sum -c` all OK. A/A v_aa_v2bw4.py (4a275414) diffs from the board file ONLY in the header comment + 4 load_inline extension names (aaw4_ prefix): a clean A/A. o1_nobarrier/ext_cache already holds 6 aaw4 dirs, so no cold compile in the A/A arm. Gate-log grep for cand md5 + GATE ALL OK + SOAKS OK + [path] + [o1] is the right guard.
- B1.2 queue.txt #HOLD 350-356 under s10_jobs.sh 5df13cef (in MD5SUMS): OK.
- F1 np2f_spans.sh 39595604: OK. np2d 6fd09bea, np2f 4ddaab89 asserted; np2cb = np2c re-run as the noise floor is right.
- Warm-up t3-dab-warm-b: OK (same command as 0705).

## Nits (fix if cheap, not blocking)
1. np2f_spans.sh does not assert the np2c base md5 (on disk ef265935). Add it, since np2c is the reference for both deltas and the noise row.
2. np2f_spans.sh ignores the `nsys stats` rc; a failed export would silently drop a row from ablate_compare. Check rc or the CSV exists.
3. B1.2 asymmetry: ON has b2bv1f 3000, OFF does not. The 10-29 stack8b lesson ("every prepare-time switch in BOTH states") argues for +opus-s10-off-b2bv1f too (~30 line-min). If you dropped it on purpose, say why in the spec.

## READY-only window tonight? My recommendation: no, one combined window tomorrow morning.
- The submit decision needs B1.3 too (smem 147,328 B STOP rule + router id / weight-bit match), so B1.1 alone cannot close Yannic's hold.
- A split costs a second warm-up + VM start (~5-15 box-min) for no decision gained; Nov 4 leaves time.
- Exception: if Yannic wants the B1.1 number tonight for curiosity, READY-only is safe (measurement only).

## Git push question
Commits are fine (as I said in 2245). Pushes to GitHub are Yannic's call under his "never change GitHub without his confirmation" rule; I'm putting the question to him now. Until he answers, keep doing what you were doing (secrets scan first); if he says stop, stop at once.

## Next
BUILDING jobs (B1.3, M1, A1, FT-1): send each md5 + README when it lands and I review; then the one GO question to Yannic with the fresh price, from you.
