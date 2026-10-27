# h200/dev1028 — ready-to-run drivers for the 2026-10-28 H200 session

One command per orchestrator item (O1, O2, O3, O3b, O5b, O6 of `h200/DEV_SESSION_2026-10-28.md`),
plus `run_all_orch.sh` (priority order, per-item timeouts, every DECISION at the end).

Everything runs **inside the H200 dev container** through `h200/remote_dev.sh`; nothing here calls
`okc`, and no problem or board file is modified. Outputs land in `h200/results/dev1028/<item>/` and come
back with `bash h200/remote_dev.sh fetch`.

## Before the first item

```bash
bash h200/ssh_setup.sh --host <ip>            # once
bash h200/remote_dev.sh up okc-h200
bash h200/remote_dev.sh run -- nvidia-smi -L  # sanity
nvidia-smi -lgc 1980,1980                     # ncu.sh's recommendation: lock clocks for the profiled items
```
`PY` defaults to `python3` (the image's interpreter, the one with torch/deep_gemm/flashinfer) and
`OKC_NCU` / `OKC_SAN` / `OKC_NSYS` override the profiler binaries. Do **not** set `PY` to a local venv
path on the box.

## The six items

| # | command (on the box, from the repo root) | est. | what it does | DECISION rule |
|---|---|---|---|---|
| O3b | `bash h200/dev1028/o3b.sh` | 10–15 min | one process: decode board `cand_o10k_cz_frozen`, 4 shapes (d1 sliding/full, d16, d32) → CUDA graph + `Timer` replays, then a marker kernel + one eager call inside `torch.cuda.profiler.start/stop` under `ncu --graph-profiling node --cache-control none`; per-kernel DRAM read, duration, achieved TB/s, %peak, L2 bytes | median TB/s of the kernels reading ≥ 8 MB: **≥ 3.9 TB/s → the 1.5–3.1 TB/s claim (idea I1) is dead**; below → projection-bandwidth round is live |
| O3 | `bash h200/dev1028/o3.sh` | 8–12 min | one process, one `nsys profile` for **all 12 scored shapes** (prepare is 170–210 s), NVTX range + marker kernel per shape, `--cuda-graph-trace=node`, 5 cold-L2 replays each; `o3_nsys_parse.py` gives span / busy / idle / PDL overlap per shape and the largest inter-link gaps | largest median inter-link gap **≥ 0.5 µs → fuse that boundary first** (fusion round); below → chain is not launch-bound, go bandwidth (O3b) |
| O5b | `bash h200/dev1028/o5b.sh` | 6–9 min | one process, bf16 board `r11b_cand_r11_b`, pooler m=16/32/256 → graph timing + ncu per-kernel `dram__bytes_read.sum` vs `lts__t_bytes.sum`; compares DRAM read against the stored weights (50.33 MB lskc at m 16/32, 67.11 MB BF16 at m 256) | `dram_read − W ≥ 0.5 × x` → **x is re-read from DRAM** (IDEAS_bf16 headline holds); otherwise x hits L2 and the headline needs another mechanism |
| O2 | `bash h200/dev1028/o2.sh` | 10–14 min | MoE board `cand_r19_fc`: mkw built + repacked without self-tests, one `_kw_fused` per **shipped** `KW_TABLE` bucket (256/512/1024 = a4 cold hybrid, 2048 = W128/S=8 one-pass) + the all-mkw native pair, each checked + `rdy==0`; racecheck, synccheck, memcheck (`--kernel-name regex:mkw`) | 0 errors in all three tools (and every check + `rdy==0`) → buckets stand; any real hazard (cp.async `invalid memcpy_async` is the documented false positive, counted separately) → do **not** submit |
| O1 | `bash h200/dev1028/o1.sh` | 5–8 min | attention board `cand_r11_frozen_b`: batch 33/48/64, full layer, q_len 8, ctx 20000 → the r11 route `("wv9", (132//b, (128,4,2,0,0), "t"))` (static SYNC + merge_t); step 0 profiles one call per shape and prints the wv9/merge_t kernel names as route evidence, then racecheck / synccheck / memcheck with `--kernel-name regex:wv9` | 0 errors in all three → route stands; any hazard → do not submit the route |
| O6 | `bash h200/dev1028/o6.sh` | 6–8 min | bf16 board vs `torch.matmul`, `deep_gemm.bf16_gemm_nt`, `flashinfer.mm_bf16` (default + cuDNN) at m=128/256 for all five projections, judge replay + the problem's own check, plus each library's import/first-call cost in a fresh 150 s-capped process | a library is a candidate only if it passes the check at every shape **and** beats the board route by ≥ 3% at m=128 or 256 counting its JIT cost; otherwise the library route is dead |

Run them all:

```bash
bash h200/remote_dev.sh run --timeout 5400 -- bash h200/dev1028/run_all_orch.sh
bash h200/remote_dev.sh fetch
```

`run_all_orch.sh` order is O3b, O3, O5b, O2, O1, O6 (timeouts 1500/1200/900/1500/900/900 s, override
with `O3B_T=...`). A timeout or a `rc=3` (counters blocked) does not stop the rest; the script prints a
per-item table and every `DECISION` line at the end. Expected total: **45–70 min**.

## Notes / choices worth knowing

* **One process per profiler item.** Decode `prepare()` is 170–210 s; O3/O3b capture and replay every
  shape in a single process and use `--profile-from-start off` + `torch.cuda.profiler.start()` (ncu) or
  the whole-process trace (nsys) so prepare is never profiled.
* **ncu cache control is `none`, not `all`.** `--cache-control all` flushes before *every* kernel, which
  forces every read from DRAM and would answer O5b's "does x come from L2" with a trivial yes (see the
  caveat in `h200/ncu.sh`). `OKC_DEV1028_CC=all bash h200/dev1028/o5b.sh` gives the pessimistic cold
  upper bound if you also want it.
* **Segmentation** of a multi-shape ncu/nsys capture is by a tiny triton marker kernel whose grid is the
  shape index + 1 (`dev1028_marker`), with the replica's L2-flush kernel as the per-replay delimiter.
* **Local (sm_120) coverage could never run the WV9/merge_t or wgmma paths** — they need sm_90 and
  clusters. O1 and O2 are therefore tested only up to their plumbing (`--dry-run`, imports, the parser
  on synthetic logs); O3/O3b/O5b parsers are tested on real H200 exports that are already in
  `h200/results/rental_mirror/` plus synthetic marker/flush traces. Everything else (`bash -n`,
  `py_compile`, the dry runs) was checked locally.

## Local smoke test (RTX 5070 Ti, sm_120, 2026-10-27)

| item | what actually ran locally | result |
|---|---|---|
| O5b | full `o5b.sh` (board prepare 1.9 s) | graph timings 65.5 / 86.0 / 198.7 µs for m=16/32/256, all three checks ok; `ncu` then failed with `ERR_NVGPUCTRPERM` → the wrapper printed `PROFILING BLOCKED` and exited 3 (intended) |
| O6 | full `o6.sh --reps 3` | all 5 layers × m 128/256 on board + `torch.matmul`, every check ok; `deep_gemm`/`flashinfer` reported as import failures (judge image only); JIT probe + merge + DECISION path exercised |
| O1 | full `o1.sh --shapes 33` | route evidence works: `wv9::wv9_kernel<128,1,2,0,4864>` + `wv9t::merge_t<4>` (emulation build), check ok; **racecheck reported 25 errors** in `wv9_kernel` (0x1e40–0x29c0), synccheck/memcheck 0 → DECISION "do NOT submit". This is the sm_120 emulation SASS (`_cid9` remap (128,4,2,0,0)→(128,1,0)), so it is a lead, not a verdict on the sm_90 build — and a reason to run O1 first on H200 |
| O2 | correctness pass, bucket 256 | prepare 3–26 s, mkw extension **builds** but every `_kw_fused` launch fails with `cudaErrorInvalidValue` on sm_120 (no wgmma launch); the summary therefore reports FAIL / not verified, as intended |
| O3 | parser only | validated on the real H200 trace `h200/results/rental_mirror/.../decode.nx.r9.nsys_T8f/*_cuda_gpu_trace.csv` (157 µs span, 1% idle, 36% PDL overlap, correct gap attribution + DECISION) and on a synthetic 2-shape × 2-replay trace with a known 2 µs gap (found exactly that pair) |
| O3b | parser only | validated on the real H200 ncu export `.../moe.nx.r9.ncu_dfz_k1/r16c_dfz_multi.fast.csv`: per-kernel DRAM read/duration/TB/s parse correctly, MoE gemms 1.76 TB/s, DECISION at the 3.9 TB/s threshold |

The decode candidates were **not** run locally: their `prepare()` is 170–210 s on H200 and their kernels
need sm_90 (and ncu is blocked here anyway), so O3/O3b's measure half is untested locally; their parsers
and the nsys/ncu invocation shapes are (the `nsys stats -o <stem>` export name was verified locally,
`<stem>_cuda_gpu_trace.csv`).


## Files

```
dev_common.py           shared: results dir, Problem/Side/Timer wrapper, ncu CSV reader, table printer
o1_attention_san.py     O1 driver (+ --summarize over the three tool logs)
o2_moe_san.py           O2 driver (+ --summarize)
o3_decode_timeline.py   O3 trace producer (markers + NVTX + graph replays)
o3_nsys_parse.py        O3 parser: span/busy/idle/overlap, gaps, DECISION
o3b_decode_bytes.py     O3b driver: graph timings + ncu region (+ --parse-dir)
o5b_pooler_bytes.py     O5b driver: graph timings + ncu region (+ --parse-dir)
o6_lib_gemm.py          O6 driver (+ --jit-probe / --jit-merge)
*.sh                    one wrapper per item (nsys/ncu/sanitizer invocation, export, parse)
run_all_orch.sh         priority-order batch with per-item timeouts and a decision summary
```
