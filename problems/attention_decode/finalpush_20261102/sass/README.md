# SASS dumps (regenerated 2026-11-02 14:00-14:01 UTC)

Produced by `dev/tools/preflight.py` with `PREFLIGHT_DUMP_SASS` (judge nvcc 13.0.88, `-cubin -arch=sm_90a`). The
file name is preflight's hash of the device TU. Raw text, 43 MB: keep it out of git, or commit only an `xz` copy.

| dir / file | TU | sha256 |
|---|---|---|
| `p_vs_hard3/c6b4bdf7….sass` | hard3 `cand_vj_hard3.py` (8c222e43) | `cd4afd8c68dfab06…` |
| `p_vs_hard3/3ef172b9….sass` | `cand_hard3_p.py` (3c4fdc5a) | `c453fc1cfa90c852…` |
| `pf2_vs_pf/ea3acfc7….sass` | `cand_hard3_pf.py` (65c461b3) = `cand_hard3_pf2.py` (10435b1c): one unique TU | `cddb891388b59e23…` |

- The TU hashes are the same as the 11:49 UTC preflight dumps that `receipts/sass_opcounts.txt` was made from.
  `python3 receipts/sass_ops.py` over these files reproduces that table line for line.
- Regenerate with:

  ```
  PREFLIGHT_DUMP_SASS=<dir> preflight.py <cand> --base <base> --jobs 1
  ```

  Run it under `CUDA_VISIBLE_DEVICES= MAX_JOBS=1 OKC_SKIP_STALE_LOCK_CLEANUP=1 OKC_MEM=11G OKC_NOLOCK=1 dev/gpurun`.
- Used by:
  - NOTES.md (F2F / F2FP counts);
  - FIXES_pf2.md (C), the `bar.sync 0` sites: hard3 `attn_kernel<8,true,0>+0x153a0` is `BAR.SYNC.DEFER_BLOCKING 0x0`;
  - `synccheck/classify_synccheck.py`, which also accepts a `.sass` text.

## pf3 (added 2026-11-02 14:30 UTC)

| dir / file | TU | sha256 |
|---|---|---|
| `pf3_vs_pf2/7ad0434a….sass` | `cand_hard3_pf3.py` (69bc91ed) | `053bf518845f669a…` |
| `pf3_vs_pf2/ea3acfc7….sass` | `cand_hard3_pf2.py` base (the same TU as pf) | `ebf926dbcdb41388…` |

- `pf3/sass_delta.txt` is computed from these two files.
- 18 of 20 kernels are byte-identical; only `attn_kernel<8,true,0>` and `<1,true,0>` differ.
- The directory is 29 MB.
- The two `ea3acfc7….sass` copies (`pf2_vs_pf/`, `pf3_vs_pf2/`) differ only in the per-compile anonymous-namespace
  hash inside the 20 `Function :` names (40 diff lines); the instructions are identical.
