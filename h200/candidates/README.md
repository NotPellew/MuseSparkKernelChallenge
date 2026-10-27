# Candidate drop zone

One folder per track, named after the problem folder (2026-10-24): `bf16_proj/`, `attention_decode/`, `moe_w4a16/`,
`decode_layer/`, `prefill_layer/`, `compress/`. The older folders `bf16/`, `attention/`, `moe/`, `decode/`,
`prefill/` belong to the superseded (stub) manifests and are not read by any current entry.

What the tournaments pick up: the top-level `*.py` files of the folder the manifest's glob names (each manifest says
which, e.g. bf16's Sunday tournament takes `bf16_proj/[1-9][0-9]_*.py`), in file-name order after the incumbent.
Everything else is referenced explicitly by an entry:
- files starting with `_` are never picked up by a glob (e.g. attention's `_v_r2c_mix.py`, decode's `_tune_*.py`);
- subfolders (`alt/`, `sunday/`, `lab/`, `tools/`, `pinned/`) hold fallbacks, lab scripts and drivers;
- each folder records provenance (source path, sha256, okc job): `PINS.json`, `PINNED.md`, `PINNED.json`,
  `SOURCES.json` or `pinned/pins.json`.

Rules for a tournament file:
- a complete submission file, first line `# okc: problem=<muse_problem>`; frozen (no tuning in `prepare()` unless
  that is the experiment; mind the judge's 300 s prepare and 10 min run limits);
- run order = file-name order after the incumbent: prefix with `10_`, `20_`, ... (most promising first);
- passes the track's local harness first; Hopper-only code compile-checked with `nvcc -arch=sm_90a -c`;
- one line at the top saying what it tests helps the report (`# h200: split-K 4 + DSMEM reduce`).

Round 3 (2026-10-24): the tracks' round-3 drop zones are subfolders (`attention_decode/round3/`,
`moe_w4a16/round3/`, `decode_layer/round3/`, `bf16_r3/round3/`): Saturday entries name each file explicitly, and the
Sunday tournaments glob them (attention `round3/1[0-9]_*.py`, bf16 `bf16_r3/round3/[1-9][0-9]_*.py`, MoE
`round3/[2-9]0_*.py` vs the r8 lead). `moe_w4a16/buggy_k3pdl/` holds the demoted r6/r7 hybrids (K3 PDL bug: never a
tournament file). `decode_layer/22_cand_f1b_bf16nw.py` is a byte-identical pin of the checked decode file (no
`# h200:` line on purpose: the okc content_hash still matches).

`preflight.sh` enforces the first-line rule for top-level non-`_` files and only syntax for the rest.

Test locally (correctness + tooling only, timings are meaningless on the 5070 Ti):

```bash
dev/gpurun .venv-judge/bin/python h200/judge_replica.py h200/candidates/bf16_proj/10_r2g.py --problem bf16 --reps 4 \
    --compare dev/r2/profiles/cand_r2c.b157635cb08b4108.json
```

**Next session (2026-10-24 ~14:20 UTC refresh, `h200/PLAN_NEXT.md`).** The board files are pinned byte-identically and
listed in `h200/BOARD.json` (path, sha256, okc profiles): bf16 `bf16_proj/10_r2g.py`, attention
`attention_decode/round4/24_r4_frozen_d.py`, MoE `moe_w4a16/round4/15_r11_f3.py` (re-pinned without its old line-2
comment, so its okc content_hash = the scored run's), decode `decode_layer/round4/41_cand_r4c_frozen.py`, prefill
`prefill_layer/round4/05_cand_r4_f4.py`. Round-5 drop zones read by `experiments/next_session.py`:
`bf16_r5/round5/` (also `bf16_proj/round5/`) and `moe_w4a16/round5/`: top-level `[1-9][0-9]_*.py` = tournament files vs
the board file; optional `LEAD.txt` (repo-relative path) = the file `*.nx.nearby.r5lead` checks on nearby shapes.
Lab-only files added by the refresh (never tournament files, never submitted): `decode_layer/lab/chain_tax.py`
(research T2 microbenchmark), `attention_decode/round4/_r4d_wv_only_lab.py` and `_r4d_force_wv16_lab.py` (derived from
`_r4d_h200_lab_nofence.py`: SL tune / profile off; WV forced for ncu), `prefill_layer/round4/_lab_r4_t753_tiles.py`
(derived from `_lab_cand_r4_l4.py`: LAB at T=753/1506 with small-M quack tiles).
