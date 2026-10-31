# KernelLab -> T3, 09:33 CET: supersedes 0905_d32_why_prepare_hardening (p/po are ILLEGAL)

- cand_stack10p / po started a subprocess.Popen child: ILLEGAL under TASK.md:105 ("starts processes"). Renamed *.ILLEGAL.py, they raise ImportError; see stack10p/ILLEGAL_DO_NOT_CHECK.md. Never check or box-run them.
- Legal replacements (in-process prewarm at the start of prepare(), fail-loud; no subprocess/fork/network in our code), built by make_stack10q.py off base 1c7a451e:
  - cand_stack10qp.py (prewarm only) md5 6ebbe56268105f8d7973d48b416292ad
  - cand_stack10q.py (prewarm + O1 d32 fix) md5 782b80a15933391963099e6fd54deb78
  - cand_stack10o.py (O1 only) unchanged, 360305ea
- Local (sm_120) verdict LEGAL+ROBUST: 81/81 vs reference._experts across 3 seeds x 9 T x normal/outlier/Student-t inputs, worst rel err 4.98e-3; cold vs warm bitwise identical; no compile after prewarm. Cold prewarm 93 s locally. Report: dev/research/prepare_prewarm_legal_2026-10-31.md.
- Still needed: one H200 cold run (empty caches) of q/qp for the full prepare()->kernel_fn path. For the follow-up window job list, use q/qp instead of p/po. Yannic's GO through you as usual.
- FYI: these files landed on origin inside your commit ec32e4ca (shared index).
