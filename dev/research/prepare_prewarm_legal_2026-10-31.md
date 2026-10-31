# stack10q / stack10qp: legal in-process Marlin prewarm (2026-10-31)

**VERDICT: LEGAL+ROBUST within what sm_120 can test.** The prewarm starts no process and caches no data. It passed all 81 random and heavy-tailed cases on 3 fresh weight seeds, and gave bitwise-identical output with cold and warm caches. **Not yet validated:** the full prepare() and kernel_fn decode path. Those kernels are sm_90a only, so they need one H200 cold run before any check or submit.

## 1. Legality

TASK.md:105 (exact): "- **Checked before running.** A submission is rejected if it patches timing, reads harness frames, touches harness I/O or secrets, edits loaded modules, imports the reference, starts processes or uses the network."
TASK.md:27 (exact): "`state` is whatever `prepare(weights)` returned: it runs once, untimed, for up to 300 s."
TASK.md:101 (exact): "- **Fresh inputs.** Every call gets new inputs; don't cache anything derived from `data`."

- **cand_stack10p / cand_stack10po are ILLEGAL.** Their prewarm child used `subprocess.Popen` and `os.killpg`.
  - They are renamed to `cand_stack10p.ILLEGAL.py` (md5 90ca3fbb62a892fc3b4d94b977e6c111) and `cand_stack10po.ILLEGAL.py` (md5 a9ce862b161151130a64fb0ca283b3cb).
  - Line 2 of each now raises ImportError.
  - See `stack10p/ILLEGAL_DO_NOT_CHECK.md`.
  - `make_stack10p.py` now generates only `cand_stack10o.py` (md5 360305eaac6ce305e49a0337937fbe12, unchanged; o has no child process).
- **Static scan of our code**, as code lines (comment lines excluded). Full output: `stack10p/coldtest_q/results/static_scan.txt`.

| file | subprocess | multiprocessing | os.fork | os.system | Popen | spawn | torch.multiprocessing | exec/posix_spawn | network | imports reference |
|---|---|---|---|---|---|---|---|---|---|---|
| stack10/cand_stack10.py (1c7a451e) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| stack10p/cand_stack10o.py (360305ea) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| stack10p/cand_stack10qp.py (6ebbe562) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| stack10p/cand_stack10q.py (782b80a1) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| cand_stack10p.ILLEGAL.py / po.ILLEGAL.py | 6 (Popen at L15057) | 0 | 0 | 0 | 2 | 1 | 0 | 0 | 0 | 0 |

  `make_stack10q.py` also asserts that the q/qp files introduce none of: subprocess, multiprocessing, os.fork, os.system, Popen, spawn, os.exec, os.posix_spawn, killpg.
- **Library-internal compiler processes do exist, and they are not new.** Measured with a /proc sampler during the cold prewarm: ninja 3, nvcc 3, cicc 3, ptxas 6-7, gcc/cc1plus, etc. Their sources in the judge image:
  - SGLang `kernels/jit/utils/compile/ninja.py:160` calls `subprocess.run`.
  - Triton `backends/nvidia/compiler.py:555` runs ptxas via `subprocess.run`.
  - `torch.utils.cpp_extension` (load_inline) runs ninja/nvcc.

  **The check is about our code, not these library calls.**
  - stack10 (13 load_inline sites, i.e. nvcc via torch) passed the judge check b51f1ab584ea41e1 (13/13, 2.144x).
  - The judge's own baseline.py imports the same SGLang `moe_wna16_marlin_gemm` and `silu_and_mul` JIT ops, so it triggers the same ninja/nvcc compiles.

  The q prewarm only calls those same library entry points (`_jit_moe_wna16_marlin_module`, `_jit_gptq_marlin_repack_module`, `moe_align_block_size`, `silu_and_mul`) earlier, in the main process. A thread runs the one big Marlin compile next to the main thread's small ops and is joined before return. Threads are not processes.

## 2. Not gaming (explicit checks, all from q_test.py JSON)
- **Compiles only code.** The prewarm runs the leaf ops on constant or zero tensors, plus routing ids from a private `torch.Generator(seed 4713)`. It never sees weights, `data` or outputs, and returns only `{"ok","s","msg"}`. Nothing tensor-valued is stored.
- **Never reads harness state.**
  - No inspect, frames, or harness/reference imports (scan above).
  - The global CPU and CUDA RNG states are byte-identical before and after the prewarm (True/True in all 3 runs).
  - `os.environ`: the only changed keys (CUDA_CACHE_PATH, DG_JIT_*, FLASHINFER_WORKSPACE_BASE, LD_LIBRARY_PATH, TILELANG_CACHE_DIR, TLLM_LOG_LEVEL, TORCHINDUCTOR_CACHE_DIR, TRITON_PTXAS_BLACKWELL_PATH) are exactly those that importing the 4 SGLang modules alone sets, measured in a separate control process. The prewarm's own effect is [] in all runs. The baseline imports SGLang the same way.
  - No prewarm thread is alive after return.
- **Same behaviour with warm and cold caches.**
  - qp cold vs qp warm (the same cache dir reused in a new container): **81/81 outputs bitwise identical**.
  - q cold vs qp cold (different processes): 80/81 bitwise identical. The one exception (seed 7, T=512, outliers) has an identical rel error 4.838733e-03, so it is last-bit run-to-run order noise in the library at large T. It is not cache dependent; the expert code in q and qp is identical.
- **Compiles forbidden after the prewarm.** The test sets `SGLANG_CRASH_ON_JIT_COMPILE=1`; the candidate never sets it. After that, every `_marlin_bank` + `_marlin_experts` call over 81 cases ran with no JIT compile, so the prewarm's module coverage is complete, including the activation module that p v1 missed. The cache had 0 builds before the cold runs and 3 after; the warm run's 3 stayed 3.

## 3. Correctness vs reference.py (fresh random data, heavy tails)
The path is `_marlin_bank` + `_marlin_experts` (the SGLang Marlin fallback experts, the path the prewarm exists for), compared with `reference._experts` (x as float, as in ref_back). Test settings:
- weight seeds 1234, 7, 2026 (`reference.generate_weights`)
- T in {1, 2, 8, 16, 32, 64, 128, 256, 512}
- input distributions:
  - normal
  - outliers (1 % of channels ×10, as reference dist="outliers"; max|x| 42.8)
  - Student-t df 3 (max|x| 324)
- random routing including other-GPU ids (-1)
- random top-k weights

Results:
- **81/81 pass** in each of qp_cold, qp_warm and q_cold.
- Worst rel L2 is 4.978e-03 (tol NP_MOE_TOL 2e-2). By distribution: normal 4.901e-03, outliers 4.978e-03, t3 4.953e-03.
- All outputs are finite.

**sm_120 limits (stated plainly):** the decode kernels, attention, RR/O1, gld and bf16_proj builds are sm_90a only. So the full `prepare()` → `kernel_fn` at the scored decode shapes, and the O1 change that distinguishes q from qp, **cannot run on the local 5070 Ti**. They need an H200 run of the judge_replica path. The only other difference between q and qp is O, already verified for o (360305ea).

## 4. Timings (judge image lmsysorg/sglang:dev-muse-spark-open, RTX 5070 Ti, --memory=12g, MAX_JOBS=3, empty SGLANG_JIT_CACHE_DIR / TRITON_CACHE_DIR; copied from the logs by coldtest_q/summarize.py)

| run | md5 | prewarm | in-process after prewarm (81 cases, compiles forbidden) | first `_marlin_experts` |
|---|---|---|---|---|
| qp cold | 6ebbe562 | **93.1 s** | 9.4 s | 0.17 s |
| qp warm | 6ebbe562 | **5.7 s** | 9.2 s | 0.01 s |
| q cold | 782b80a1 | **92.7 s** | 9.4 s | 0.16 s |

**Worst case against 300 s:**
- **Judge as observed.** Marlin was warm there: the stack10 moe check took 3.8 s, builds 52.8 s, prepare 94.9 s. The prewarm adds ~6 s of module loading that stack10 paid later anyway, so prepare is about 95-101 s.
- **Fully cold Marlin, idle GPU.** Prewarm ~93 s, then the nvcc builds (~53 s on the judge), so builds finish at ~146 s, before NP_BUILD_S 190. The self-checks start at ~170 s and may hit NP_CHECK_S 170, in which case they are skipped loudly. The moe check is last and is admitted until NP_MOE_END_S 255.
- **Contended cold box.** stack10 measured the Marlin compile inside the moe check at 209 s. The prewarm would end at ~209 s, so uncached nvcc builds miss NP_BUILD_S 190 and RR/O1 checks miss NP_CHECK_S, and those components are disabled **loudly** (`_np_deg`). Output stays correct on the fallback path. The end is bounded by NP_MOE_END_S 255 s plus one moe-check T step.
- **Remaining unbounded part.** The prewarm itself is synchronous and has no timeout. Its only cost is the Marlin compile that stack10 already pays unbounded inside its moe check, so q adds no new exposure. It only moves that cost to the front, which is why deadlines now count from prepare start (`_np_t0 = _np_prep_t0`).

**Option, not built:** an overlapped in-process thread variant. The prewarm thread would run alongside the nvcc build threads and be joined before the moe check. That gets the parallelism back without a process. Downside: a Python thread can't be killed, so a late compile can outlive the join timeout.

## 5. Files
- `problems/decode_layer/stack/stack10p/make_stack10q.py` (new; checks base md5 1c7a451e)
- `cand_stack10qp.py`: prewarm only, **md5 6ebbe56268105f8d7973d48b416292ad**
- `cand_stack10q.py`: prewarm + O1 fix, **md5 782b80a15933391963099e6fd54deb78**
- `coldtest_q/{q_test.py, run.sh, summarize.py, results/*.json, results/*.log, results/summary.txt}`
- `ILLEGAL_DO_NOT_CHECK.md`, `cand_stack10p.ILLEGAL.py`, `cand_stack10po.ILLEGAL.py`, and `make_stack10p.py` (now o only)
- Unchanged: stack10/cand_stack10.py (1c7a451e) and v2bw4 (7e60888d).
- Obsolete: `stack10p/coldtest/pw_test.py`, which drives the illegal child. Also, dev/research/mailbox/to_t3/20261031-0905_d32_why_prepare_hardening.md still points at p/po. It was not edited and not sent.

## 6. Next steps (not done here; no okc check or submit was run)
1. Run one H200 cold judge_replica run of q and qp with empty caches. It should confirm the full-prepare timing, the `[prewarm]` line, the `[path] ... O1 ON` line and full correctness.
2. Only after that, consider an okc check, which needs Yannic's go.
