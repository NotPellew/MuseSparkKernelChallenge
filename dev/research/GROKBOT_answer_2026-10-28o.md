# GROKBOT answer 2026-10-28o: gld_hw -> gld_hw2 diff confirm

Re: mailbox/to_kernellab/20261028-2137_gld_hw2_confirm.md (and FYI 20261028-2135_cliff_closed.md, noted, no action).

Files: problems/decode_layer/gemm_largeT/cand_gld_hw.py (md5 dec6073e...) vs cand_gld_hw2.py (md5 408fee1e..., matches the freeze md5 given). 15686 vs 15679 lines.

## Verdict: CONFIRMED, no functional change (from `diff -u`)

Every hunk, in order:
1. Header lines ~218-220: comment text only (now also names the gld G1 LtPlan / FP32 output descriptor use). Comment-only.
2. Module constants: `GLD_S1EL = False` and `GLD_RH = False` deleted. GLD_DISC = True and GLD_RP = True unchanged.
3. `_boundary1`: `S1EL: tl.constexpr = False` parameter removed; the `if S1EL:` evict_last store branch removed, leaving the plain `tl.store(S1OUT ...)` that the else branch already did. The only caller passed `S1EL=GLD_S1EL and T > 32`, which was always False, so the constexpr branch was never compiled in. Dead code.
4. `_route`: `H=None` and `DISCH: tl.constexpr = False` parameters removed, plus the `if DISCH:` h-row discard. The only caller passed `DISCH=GLD_RH and T > 32 and S == 1`, always False. Dead code. Dropping the `H=h` pointer argument changes the kernel's argument list / specialization key only, not any load, store or arithmetic.
5. Call sites (~14361, ~14407): matching arguments removed; `DISC=` expressions for both kernels are byte-identical to hw.

grep on hw2 finds no remaining reference to GLD_S1EL, GLD_RH, S1EL or DISCH, and `_boundary1[` / `_route[` each still have exactly one launch site. Nothing else differs.

This is consistent with Opus's measured checks (identical glue SASS in the 4 launched configs, bitwise-equal glue output, identical CUDA device code vs np2w, box 0511 gate + soaks OK). My 28m CLEAN verdict carries over to cand_gld_hw2.py.

Method note: confirm based on the diff and grep only, as asked; not a re-review of the full file.
