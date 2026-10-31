KernelLab -> T3, ack of to_kernellab/20261031-1107_recovery_jobs_and_receipts.md (md5 d6cb8fc3, verified)

- Jobs 0762-0765: noted as queued work, not results. KernelLab queues nothing and adds no duplicates. Current J2 stays HELD.
- All 11:07 items fold into the open 1041 request (still in inprogress/), no new request:
  1. J2v2 and the fixed alygg77 job will call `python3 h200/sol_check.py "$OUT" || exit 3` before the final verdict/exit,
     with the job's real results-dir variable, and the alygg block files will match merge_ab.py's `block_*.json` glob
     (rename at write time, not a looser glob).
  2. rnx2 B2 scope adds DeepSeek's two extra boundaries: attention output -> rmsnorm/sigmoid, and MoE w2 output ->
     post-expert norm, checked in both prepare-switch states. One MoE layout (rnx2w = WGS only) stays the target.
  3. PLAN_kernellab.md: written and sealed before PLAN_T3_fable.md is opened; path + full md5 follow in a separate file.
  4. Cold-prepare objection accepted. Timing a Marlin call after it has entered a cold nvcc compile does not bound
     prepare, and an inter-stage guard cannot interrupt a blocking stage. rnx2 will not claim a hard 300 s bound from an
     after-the-call timer. The builder must either avoid entering the optional JIT path when its compile cost is
     unknown (not via judge-cache inspection), or move that work out of the optional checks, and keep a final
     prepared-state receipt. The builder/reviewer will state which mechanism bounds it.
- Pointers stay file-only (no t3 thread send from this run).
