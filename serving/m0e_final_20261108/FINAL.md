# M0e final patch: SMALL_BLOCK_BOUNDS from the H200 stage 3 PASS (written 2026-11-08, `date -u` 22:17 UTC)

**Final patch:** `patch.diff`, md5 **b40bb0c604e9512c285965d8f0f7b1e2**, sha256
`9f7a28f638a69a55450e8fb0b8d52b7f73bedfcc8ccc9563cbb82a9e91e4e9fe`, **245,167 B**.

**Built from:** the sealed pre-run patch `serving/m0e_20261105_v12/patch.diff` (md5 6afbe2f6bdd6579f4c71f4873abf3877,
245,128 B), by the reviewed finalizer `serving/m0e_20261105_v12/tools/finalize_bounds.py` (v12 seal; PREREG section 5),
unmodified. The finalizer:
- verified that the artifact is the run's own frozen Part A file;
- verified that the run's `summary.json` says PASS, exit 0;
- reran the sealed scorer `m0e_score.py final` on a private copy of the results, which printed `M0E VERDICT PASS`.

All MEASURED; CPU only; dev-job session `20261108T220937-m0e-final-bounds-addd8e39dab8`; `-B` on every Python run.

## The one-line change

Source-level (the two patches applied to a55ab7d5, `diff -r`, `checks/tree_pre_vs_final.diff`), one line in one file:

```
python/sglang/srt/layers/moe/muse_spark_wgs/selftest.py:29
- SMALL_BLOCK_BOUNDS: Optional[tuple] = None
+ SMALL_BLOCK_BOUNDS: Optional[tuple] = (0.06405495968386096, 0.002690368899343709)
```

In the patch file itself (`checks/patch_vs_6afbe2f6.diff`), the finalizer changes two lines, as its design states:
- line 4408: the bounds line;
- line 4376: selftest.py's git `index 0000000..7d0d456` header becomes `index 0000000..762c15b`, the blob id of the new
  file content.

The index header is not source. `git hash-object` of the applied final `selftest.py` is `762c15b`, and of the pre-run
one `7d0d456`; both match their patches.

## Provenance

- **Results:** `h200/results/m0e_20261108T210612Z/raw_results/`.
  - The H200 session ran 2026-11-08 21:42:53-22:00:38 UTC (T3, `serving/m0e_20261105_v12/STAGES.log`).
  - The launcher's `start_epoch` was 21:44:11Z and stage 3 started at 21:56:07Z (`batch_env.txt`).
  - Image `sha256:11244d80...`; one NVIDIA H200.
- **Verdicts:** STAGE 2 PASS (not informative) and STAGE 3 PASS, recorded by T3 in v12's `STAGES.log` (22:05:54Z).
  - `summary.json`: PASS, exit 0, no finding.
  - Part A is SEPARABLE on L1.r0, L31.r3, L59.r2 and L59.r6.
  - Part B: 20/20 items fast, 0 failed.
- **Artifact:** `10_part_a/small_bounds.json`, sha256 `4282a3a6ce5fb149cd40d7f2555134d00d18da946ecf53f36270927b4a7b0089`.
  This equals the recorded bounds_sha256 and the run's own `.sha256` file (`checks/step1_artifact.log`). Its content
  equals `summary.json`'s `part_a` exactly, and `SUMMARY.md` names both values.

| statistic | N | D | ratio | bound |
|---|---|---|---|---|
| bias | 0.008803553289381958 | 0.4660661127649176 | 52.94 | 0.06405495968386096 (`0x1.065e7e4fd20c6p-4`) |
| excess | 0.00019279323397436568 | 0.03754325120931514 | 194.73 | 0.002690368899343709 (`0x1.60a1ccdfabb00p-9`) |

The artifact is bound to patch 6afbe2f6 and CUDA sha256 `2db4a3d2...ec527`.

## Checks (`checks/summary.tsv`, 22:11:36-22:16:16 UTC)

| check | result |
|---|---|
| finalizer (`checks/finalize.log`) | rc 0; refused nothing; scorer rerun on a copy: `M0E VERDICT PASS`; 2 patch lines changed |
| patch diff against 6afbe2f6 | the two lines above, nothing else |
| applied-tree diff | exactly one source line, `SMALL_BLOCK_BOUNDS` in `selftest.py`, nothing else |
| written values, bit for bit | read back from the applied tree's source (AST, `literal_eval`): two Python floats, `==` and `float.hex()` identical to Part A's bounds |
| `check_patch.py --selftest` | PASS |
| `check_patch.py` on the final patch | CLEAN: 245,167 / 409,600 B (59.9 %), 14 files, +4,772 / -0, longest added line 367 / 400 |
| applies to a55ab7d5 (`make_tree.sh`, `git apply --whitespace=error-all`) | pre-run and final both rc 0 |
| `prove_device_code.py` on the final tree | IDENTICAL: CUDA sha256 `2db4a3d2...ec527`, CUDA text, C++ text and build child source equal M0d's |
| `fixtures_cpu.py` on the final tree | 89/89 |
| `dryrun_probe_cpu.py` on the final tree | DRYRUN OK: path problems [], defects 10/10 caught, mixed True |
| `schema_vs_dryrun.py` on that dry run's records | 8/8 |
| `test_finalizer.py` (the finalizer's own tests) | 21/21 |
| v12 packet and the results dir | unchanged: md5 of every file before and after, including v12's `tests/out/` |

**No test asserts `SMALL_BLOCK_BOUNDS is None`.** The only test that names it, `test_finalizer.py` T4, expects the line
to change.

**How the checks ran:**
- The v12 tests that write into their own `tests/out/` (fixtures, dry run, schema) ran from a private copy of the v12
  packet in a scratch repo view. The copy matched v12's MD5SUMS, and its stale outputs were removed first.
- My first check run failed only because my script passed relative patch paths to `make_tree.sh`. It is kept in the
  dev-job artifacts (`checks_attempt1.sh`, `summary_attempt1.tsv`). The whole check set was then rerun, and the results
  above are from that rerun.
- **The size limit** is check_patch.py's `MAX_BYTES` 409,600, from `serving_api.json` `rules.max_patch_bytes`. T3
  re-read the live API at 19:31 UTC and found it identical (STAGES.log); it was not re-read here (no network).

## Seal

`FINAL_SEAL.md5` lists the md5 of `FINAL.md`, `patch.diff`, `FINAL_IDENTITY.json`, the finalizer's `MD5SUMS` and every
file under `checks/`. Verify it with `md5sum -c FINAL_SEAL.md5` in this directory.
