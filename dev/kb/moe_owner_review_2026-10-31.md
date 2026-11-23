# MoE owner review — CPU theory tests, no GPU result

Recorded 2026-10-31 16:45:40 UTC after live date check. Full evidence:
`dev/research/problem_owners_2026-10-31/moe/review_v1/REVIEW.md`,
`results.json`, `test_theories.py`, and future-only `NEXT_TEST.md`.

- **TRIED / CPU mapping PASS:** actual ordinary rnx4w WGS repacker + independent DQ7/PTX-coordinate reader matched 6,291,456 codes and 393,216 scale bytes; four mutants caught. No second weight layout is inherently needed for those MMA weight fragments. **REVISIT** small-batch consumer with decode S-fix; activation/pipeline/compiler/Hopper proof remains. Both MMA choices retain N=8 padding: no automatic math saving. Not proof for KPERM's alternate permutation.
- **DO NOT BUILD naive grouped tail:** four-token/128-thread subgroups cover rows but reduce final active CTAs (model: T128 128->32, T256 132->64) without saving bytes; each thread handles four times more columns per row. Not a measured runtime regression or closure of all subgroup designs.
- **TRIED / remap negative control:** ranges-only CTA rotation gives inconsistent split-unit slots in all 10,543 split units across 352 modeled cases. Coherent logical slots pass the model; actual publication/progress untested. **PARK diagnostic**, no change to the current kernel and no seed-fitted table.
- **REVISIT M-YBF on B2-corrected path:** store raw completed-GEMM BF16 output, apply unchanged FP32 norm gain on final reads. CPU fixed-order equality held on 98,304 values; incorrectly storing post-gain values as BF16 changed 93,466. Extra loads/multiplies must be counted; no GPU win. Preserve FP32 fixup/atomic storage.

Root/decode own current portable-source and release fixes; Stage1/KPIP remain held at the reviewed snapshot. No old package or seal edited; no children, GPU/compiler/operational/git mutations. Owner's bootstrap seal remains intact. Future implementation/execution requires root capacity/path/base allocation and exact reviewed release; this note grants none.
