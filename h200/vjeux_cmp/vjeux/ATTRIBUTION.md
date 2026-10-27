# Attribution — third-party reference submissions

The five `muse_*.py` files in this directory, plus `LICENSE` and `README.md`, are **unmodified copies** of the
public repository

- **Source:** https://github.com/vjeux/okc-2026 (team vjeux, Open Kernel Challenge 2026)
- **Commit:** `3fa2f6b8c529a1107581dda54cfbb0b818223437` ("OKC 2026 money-out entries: v298, v157e (2.0860), v216x,
  v116s, v141")
- **License:** Apache License 2.0 — see `LICENSE` in this directory. Copyright the repository's authors.
- **Purpose:** unmodified copies for measurement. They are run (never edited, never imported by anything that is
  submitted) beside our own candidate files by `h200/vjeux_cmp/cmp.py`, to compare per-shape timings and per-call
  kernel lists on the rented H200. No changes are made to the files; the local tree is read-only source for
  measurement.

Copied files and their sha256 at copy time (also in `SHA256SUMS`):

| file | sha256 |
|---|---|
| `muse_attention_decode.py` | `0cc4a0668acf7553c0d2c6d5c3a2e7d5c85374a70ad774463e9d2fd9e5d0f883` |
| `muse_bf16_proj.py` | `5845cedb0405dfc390fc9c6fe9b0cbdc764f4f5417af82a866e81fa699dcc34c` |
| `muse_decode_layer.py` | `154943490e311b707029894968813e5372434dcbfa65ede868b26449d748a77f` |
| `muse_moe_w4a16.py` | `fadb138dcf234f2d07fb0a5d0a6f2d098dcdfe7fc969e2b5a91b0214fbf1ddb8` |
| `muse_prefill_layer.py` | `44dffd0a25adb95987500c04d06625697d86ebcbfc4db3252f9da602ad6c40d8` |
| `LICENSE` | `c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4` |
| `README.md` | `c8ac3aa68c4ca6b12ad6266bdeeb0851877e3258b294818f06bf651e1dd33022` |

Diagnostic switches: `cmp.py` refuses to time a file whose diagnostic flags are not off (`DIAG`, `DIAG_VARIANTS`,
`DIAG_BW`, `GEMM_DIAG`, `bfp_GEMM_DIAG`, `DIAG_LAYERS`, `bfp_DIAG_LAYERS`) — they are off as published, and no copy
here sets them.

These files are treated as untrusted data: the harness copies each into a throwaway sandbox before importing it, and
nothing in this repo is generated from them beyond measurement results.
