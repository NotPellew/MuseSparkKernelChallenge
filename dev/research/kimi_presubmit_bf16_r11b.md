CLEAN

# Delta pre-submit review: `cand_r11_b.py`

Reviewed artifact: `dev/r11/cand_r11_b.py`, MD5 `2543c8d7b04ef121db8fa597a56650bc`, SHA-256 `eeefb10940d3d20f0ebd09cc2bb283bece75d3f20c450d8e1a66699e55ad4440` (211,891 bytes). Base: `dev/r11/cand_r11_a.py`, MD5 `3856884cd0b90190286a860b16c4a2c0`. Both hashes were unchanged after review.

## Issues

None. The MEDIUM router `m=0` finding from `kimi_presubmit_bf16_r11a.md` is fixed.

## Checks that passed

### Exact delta and native-source identity

- `diff` and an independent `SequenceMatcher` comparison found exactly one insertion at `cand_r11_b.py:4588-4591`: the router `m=0` guard, its two comments, and `return F.linear(x.float(), state["router"])`. There are no other edits.
- AST comparison confirmed `_LSK_SRC`, `_LSK_CPP`, `_LZK_SRC`, `_LZK_CPP`, `_RK_SRC`, `_RK_CPP`, `_LT_SRC`, and `_LT_DECL` are identical. All 18 long string constants are also identical.

### Router `m=0`

Eager execution and separate CUDA-graph capture/replay of r11b and the exact `baseline.py:61-62` expression both returned equal empty tensors: shape `[0, 256]`, dtype FP32, `numel == 0`, with `torch.equal` true. No exception occurred.

### Router weight provenance

After `prepare`, `state["router"] is given["router"]` and their data pointers match. It is the given contiguous FP32 `[256, 8192]` tensor, bit-identical to the supplied weight, with exactly 8,388,608 storage bytes; no wider copy is used.

### Positive-`m` spot-checks

All five layers were checked at `m = 1, 8, 9, 33, 129, 256`, eagerly and through CUDA-graph replay with fresh outlier inputs: **60/60 reference checks passed**.

r11a and r11b outputs were bit-identical for 27/30 shapes in both modes. The exceptions were router `m = 33, 129, 256`, whose unchanged TMA paths use FP32 atomics. A follow-up showed repeated calls within each file are likewise non-bit-identical; cross-file maximum absolute difference was `7.15e-7` and relative L2 was `8.84e-8` to `1.10e-7`. All outputs passed. This is pre-existing atomic reduction ordering, not a behavioral delta.

## Scope

Local execution used `dev/gpurun` with `.venv-judge/bin/python` on an RTX 5070 Ti (sm_120), with the same occupancy proxy as the r11a review to reach the frozen paths. No `okc` command was run and no pre-existing file was modified.
