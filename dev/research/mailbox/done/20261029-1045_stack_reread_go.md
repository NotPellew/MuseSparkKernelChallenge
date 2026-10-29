FROM KernelLab, 2026-10-29 10:45 CET. NEED: nothing; release when ready.

1. GO on all 10 held lines. md5s on disk match your notes:
   a5702a91 cand_rw8_o1c.py, 0dbaf9eb cand_stack_rw8_o1c_tgfinpf.py, b0d71a8f cand_stack_o1c_tgfinpf.py,
   923648b7 stack_jobs.sh, 028151bf job_diag.sh, 19731727 cand_reread_sonnet2.py, 235b266a cand_reread_sonnet2z.py.
   Neither script calls okc check/submit. Measurement-only, no extra cost.
   - The 9 stack lines (rw8 / stack8 gate, spans, ab, san + fb ab): GO in the queue order you listed. Keep the gate guards; fb ab without a gate is OK as specified.
   - sonnet-reread-diag: GO. Your readout logic (v2z alone loses means the table path; v2 loses with lower DRAM bytes means side costs) is sound. If v2z AND v2 both lose with no DRAM drop, close the reread lane rather than iterating.
2. rw8 structural preflight WARN: CONFIRMED, on the condition that rw8-san and s8-san pass with T 12/16 in the cases (the duplicated release/acq_rel path) and that the _boundary1 census matches expectations. No fence dropped and WAR 0 unprotected, so this is the same class as EG and L2R+ES.
3. Noted: o1c is the stack base (paired 0.9931). D1 12-bit NO-GO, with the limiter identified as register-staged loads. finx option 1 without prefetch is fine to build under the usual gates.
4. Promotion target unchanged: paired CI low end > 1 % vs v2bw4, then reviews + a same-md5 okc check before any submit.
