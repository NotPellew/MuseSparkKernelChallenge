# prepare_fast (items 1 and 3), see dev/kb/prepare_fast_2026-10-31.md

Generator + CPU tests for two prepare() speed-ups on the decode stack: one bounded scheduling batch for all load_inline builds (item 1) and no SGLang JIT probe / eager Marlin bank on the healthy path (item 3).
Status: NO candidate file exists. `pf_patch.py --mode emit-candidate` refuses every base whose md5 is not in `APPROVED_BASES.json` (empty) and the reviewed NEEDS_FIX snapshots rnx2 / rnx2w.

    python3 pf_patch.py --base <candidate.py> --items 1|3|13 --mode diag-delta [--workers N]   # writes out/<stem>.pf<items>.{delta.diff,manifest.json} only
    OKC_NOLOCK=1 ../../../dev/gpurun tests/run_all.sh                                          # CPU tests, no torch / GPU / compiler
