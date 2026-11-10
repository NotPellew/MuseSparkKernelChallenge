# Tiny Muse Spark for SGLang 297e54fd: tooling, stage 2a and local rehearsal

Written 2026-11-10 (`date -u` 19:06 UTC) by the implementation sub-agent (Opus 5.5) for T3, under Yannic's approval of
about 18:20 UTC. No H200, no VM, no okc command, nothing committed. The old `serving/tools/tiny_muse/` is untouched
(`git status` clean for it). MEASURED means run or read here, with the file named; CLAIMED means inferred, with the
basis given. Where-from for every config key and tensor name: `PROVENANCE.md`.

## 0. Result

- **Tooling:** new tools in this dir make a 2-layer model that 297e54fd loads as `MuseSparkForConditionalGeneration`,
  with 1-layer vision and audio towers, a synthetic tokenizer and a tiny DFlash2 drafter (`--draft`). The MoE layers
  are the old tiny model's: NVFP4, 32 experts × [8192, 2048] + [4096, 2048] per rank, Marlin.
- **Stage 2a: PASS, fresh** (MEASURED). verify_tiny catches all 16 planted defects.
- **Local rehearsal, 5070 Ti, stock arm twice:** every turn returned exactly 220 tokens, at c=1 and c=4.
  - Stock-vs-stock identical turns: 0 of 3 and 0 of 12. Not informative, as on 11-06.
  - Three LOCAL-ONLY deviations were needed (section 4).
- **The live args all run on sm_120,** including `--speculative-draft-attention-backend fa4` with the tiny drafter and
  `--mm-feature-transport cpu`.
- **Patched smoke:** applies, serves from the overlay, every turn 220 tokens. There are 0 `[fast-moe]` lines, by design
  on sm_120.

## 1. Files

| file | md5 | what |
|---|---|---|
| `make_tiny.py` | `f1b882799ca7582aae2b4dcfefddbe0d` | writes config.json (release + deviations), hf_quant_config.json, generation_config.json, processor_config.json (release, byte-identical), tokenizer.json / tokenizer_config.json / special_tokens_map.json (synthetic), model.safetensors; `--draft` adds `draft/`; refuses a non-empty `--out` and any changed `ref/` file |
| `verify_tiny.py` | `b9ff570a87cc619f7eff5ee577c6f5b6` | re-derives every expectation from the written config and 297e54fd's rules (no sglang / make_tiny import): architecture, config constraints, quant selection, tokens and processor names, tensor coverage / shapes / dtypes, the patch's per-rank contract, the safetensors data section, the drafter |
| `launch_tiny.sh` | `8992c58901069dd24332dd80dc7eca00` | the live launch args at TP1/EP1 (header comment lists every change); `DFLASH=1` adds the drafter with fa4 |
| `st_io.py` | `539a6f4bce55e4dce42498f91f6804c2` | byte-identical copy of `../tiny_muse/st_io.py` |
| `test_verify_tiny.py` | `c1357188fafb24325bc6b4549feec23c` | 16 planted defects must FAIL, the control must PASS (header-only sparse copies) |
| `PROVENANCE.md` | `f5f653942bb1fa78fc8923c2ab3d8615` | sources and `file:line` for every value and tensor name |
| `ref/` (5 files) | sha256 in `PROVENANCE.md` §1 | release config, hf_quant_config, processor_config (new, fetched 2026-11-10), drafter config, drafter header |
| `rehearsal_20261110/` | `inner.sh` `1b9b2638…`, `run_arm.sh` `08d74adf…`, `summarize.py` `29b85c26…`, `cpu_probe.py` `e44d0837…` | the local rehearsal driver and its results (`arms/`, `logs/`; no weights) |

Unchanged and still used: `../tiny_muse/client.py` `9d00f2b16c7a908e235ef6e8e4b593c2`.

## 2. Design (what changed from the old tiny model, and why)

- **Architecture.**
  - 297e54fd registers only `MuseSparkForConditionalGeneration` (`srt/models/muse_spark_omni.py:474`; the registry
    loads `EntryClass` only, `registry.py:134`).
  - The config is the released omni `config.json` with explicit deviations: 2 text layers (sliding + full), 32
    experts, vocab 8192, context 32768.
  - Smallest towers:
    - NaViT: 1 layer, hidden 32, 2 heads;
    - audio: 1 stage, depth 1, hidden 16;
    - projector 64, so `out_hidden_size` is 128.
  - The geometry the processor reads is kept: patch 14, temporal 2, merge 2, 32×32 positions, 1,920 samples per audio
    token. The towers never run (no request carries media); they are built and loaded through the real code.
- **MoE.**
  - The text tensors are byte-for-byte the old tiny model's plan: 51 tensors, the same names, shapes and dtypes.
  - The per-rank expert shape is the patch's kernel contract (32, 4096, 4096, 8). `_check_shapes` passes, then
    `_check_ep` refuses at EP1 ("32 global experts: the self-test needs experts outside the rank"), as with the old
    tiny model. The `[fast-moe]` refusal and summary lines are CLAIMED unchanged on the H200, from source:
    admission.py's messages are unchanged, `num_marlin_layers` = 2, and the drafter builds no experts layer.
- **Quantization.**
  - Like the release, `config.json` carries the flat `quantization_config`. 297e54fd reads it first
    (`model_config.py:1727`), and `modules_to_not_convert` wins there (`modelopt_quant.py:1653-1656`).
  - Tiny lists the same kinds of names as the release (lm_head, attention / pre / post projections, tower linears),
    but no experts entry, so both layers are NVFP4.
- **Tokenizer.**
  - The processor is built even under `--skip-tokenizer-init` and resolves 8 special tokens.
  - Tiny ships a synthetic WordLevel tokenizer, 8,192 ids. Every special token the configs or the processor name sits
    at its released id − 200000: bos 0, eos 1, pad 18, `<|patch|>` = image_token_id 92, and so on.
  - transformers 5.19.0 in the image has no Muse Spark processor, so AutoProcessor returns the tokenizer (MEASURED). It
    does so for the release's `processor_config.json`, which tiny ships unchanged, so the release takes the same path
    (CLAIMED).
- **Drafter** (`--draft`):
  - the released DFlash2 at one TP8 rank's attention / MLP shard, 1 layer, reading target layers [0, 1];
  - hidden stays 8192, because it uses the target's lm_head;
  - names equal the released header's.
- **`--hicache-size 1`.**
  - SGLang splits it into a 271,268-token full-layer host pool and a 217,014-token SWA host pool (MEASURED). That is
    about 40× the stage 2b client's largest load.
  - It takes the same fixed-size host-pool path as the judge's 160 (`pool_host/base.py:221-224`) and passes the 10 GiB
    host-reserve check on the 196 GiB H200 VM and in a 16 GB container here. 1 is the smallest value: the flag is an
    int, and 0 means ratio sizing.
  - The host pools are smaller than the device pool, so SGLang warns; that changes nothing at 2b's load.

## 3. Stage 2a (MEASURED, `rehearsal_20261110/logs/`)

| run | make_tiny | verify_tiny | notes |
|---|---|---|---|
| first build, `--draft` (18:30 UTC) | rc 0: 90 tensors 3.00 GiB in 9 s; drafter 21 tensors 0.52 GiB | PASS | `stage2a_first_*.log` (verify_tiny was later extended, see the final run) |
| **final, no `--draft`** (19:02 UTC) | rc 0 | **PASS** | `final_2a_nodraft_*`, 8 file md5s |
| **final, `--draft`** | rc 0 | **PASS** | target files identical to the no-draft build |
| fixtures on the final build | | **16/16 defects FAIL, control PASS** | `final_test_verify_tiny.log` |
| inside the judge image (CPU) | rc 0 | PASS | `img_build.log`: all 8 md5s equal the PC build |

Tiny model md5s (both builders): config `6d7e60d2…`, generation_config `454aa294…`, hf_quant_config `0d0a4041…`,
processor_config `7581ea13…`, special_tokens_map `b986a2c5…`, tokenizer_config `4a9ab94c…`, tokenizer `57cc41bb…`,
model.safetensors `d78ad758…` (full values in `logs/final_2a_nodraft_md5.txt`).

## 4. Local rehearsal, RTX 5070 Ti (sm_120), judge image `f832b5c3…` (MEASURED, `rehearsal_20261110/arms/`)

Every run went through `dev/gpurun` (shared GPU lock, 1500 s cap), in a fresh container with `--memory 16g` (D2:
18g), `--ipc=host`, `--ulimit memlock=-1`, `HF_HUB_OFFLINE=1`, the repo read-only. Other processes held 5.2-5.4 GB
of the 16 GB card throughout (a llama-server, Thalvi's desktop, browsers; not touched).

**Finding the local settings:**

| run | change on top of the live args | result |
|---|---|---|
| a0 | none | weights load in 11.8 s (3.12 GB, `quant=modelopt_fp4`, FP8 KV, SWA pools); FlashInfer autotune 116 s cold; **CUDA OOM** capturing the 16384-token prefill graph ("Tried to allocate 2.00 GiB", 9.9 GB free at start) |
| a1 | `--cuda-graph-max-bs-prefill 2048` | KV pool sized before capture (5.34 GB at 0.85); OOM capturing 2048 tokens with 1.03 GB left |
| a2 | + `--mem-fraction-static 0.65` | `norm_residual.cuh:729: Requested cluster size 16 exceeds this kernel/device limit 12` (as on 11-06) |
| a3 / a4 | + env `SGLANG_FORCE_FUSED_OP_BACKEND=triton` | healthy 55 s / 35 s, all turns 220; a4 recorded an intermediate launcher (`584ec0cf`, comments only), so the evidence set was re-run |

**Evidence set (launcher `8992c589`, client `9d00f2b1`, the three changes of a3):**

| run | concurrency | turns ok / planned | tokens per turn | client exit | identical turns vs stock a |
|---|---|---|---|---|---|
| r1 stock a (healthy 43 s) | 1 | 3 / 3, 0 bad | 220 (all 3) | 0 | |
| r1 stock a | 4 | 12 / 12, 0 bad | 220 (all 12) | 0 | |
| r2 stock b (healthy 31 s) | 1 | 3 / 3, 0 bad | 220 | 0 | **0 of 3** |
| r2 stock b | 4 | 12 / 12, 0 bad | 220 | 0 | **0 of 12** |
| r3 patched (healthy 21 s) | 1 | 3 / 3, 0 bad | 220 | 0 | 0 of 3 |
| r3 patched | 4 | 12 / 12, 0 bad | 220 | 0 | 0 of 12 |

Earlier pair a3 / a4: the same, 0 of 3 and 0 of 12. Stock against itself matches on no turn, so by STAGES.md 2b rule 2
the comparison is **not informative**.
- Report-only: the runs agree on the first 0-32 tokens of each turn, then split.
- The outputs are not degenerate: 215-219 distinct ids per 220.
- That fits greedy near-ties on random logits; the cause is not established.

GPU in use after the clients: 14,006 MiB (14,646 MiB with the drafter), including about 5.2 GB of other processes.
Host MemAvailable, read before and after each run, was at least 15.2 GB (14.5 GiB).

**Drafter (`DFLASH=1`, fa4):**
- d1 (16 GB container): the drafter loads with `attention_backend=fa4`. fa4 has an sm120 kernel; the drafter's KV is
  set to BF16 for fa4. Target prefill, target verify (8 tokens per request) and draft verify graphs all captured.
  It then failed the host-reserve check: "Requesting 0.44 GB but only have 0.42 GB free". The cgroup headroom was
  10.4 GiB against a 10 GiB reserve; the drafter adds host RSS.
- d2 (18 GB container): healthy after 51 s; c=1 3 of 3 and c=4 12 of 12 turns, all 220 tokens. Decode runs in CUDA
  graphs, accept length 1.00 (a random drafter).

**LOCAL-ONLY deviations** (exact errors above; the H200 launcher keeps the live values):

| deviation | why (sm_120 / this PC) |
|---|---|
| `--mem-fraction-static 0.65` (live 0.85) | the fraction is of the whole 16 GB card, 5.4 GB of which other processes hold: OOM in prefill graph capture (a0, a1) |
| `--cuda-graph-max-bs-prefill 2048` (live: default, 16384) | the 16384-token prefill capture needs 2 GiB more than the card has (a0) |
| `SGLANG_FORCE_FUSED_OP_BACKEND=triton` | the JIT norm-residual kernel requests cluster size 16, sm_120 allows 12 (a2) |
| container `--memory 18g` with `DFLASH=1` (16g without) | HiCache's 10 GiB host reserve is checked against the container cgroup (d1) |

**Not a deviation:** `--speculative-draft-attention-backend fa4` and `--mm-feature-transport cpu` run on sm_120 as
given.

## 5. Patched arm, smoke only (not stage 2b evidence)

- Overlay: the image's package `/sgl-workspace/sglang/python/sglang` was copied with `cp -r`; `git apply
  --whitespace=error-all` of `79ee7d9d931d8658f699fa49fed5a5e9` returned rc 0; then `PYTHONPATH=/tmp/ov/python`.
  This is the method of `serving/rehearsal_2026-10-30/make_overlay.py`.
- Proof from `arms/r3_patched/overlay_proof.txt`: `sglang`, `muse_spark_fp4_moe` (with `num_marlin_layers`),
  `muse_spark_nvfp4_moe` and `muse_spark_wgs/admission.py` import from `/tmp/ov`.
- The server process itself ran from the overlay: `server.log:2` names `/tmp/ov/python/sglang/launch_server.py`; the
  stock arms name `/sgl-workspace/…`.
- **`[fast-moe]` lines: 0**, per rank and in total. `_fast_moe_may_run()` = False on capability (12, 0); the patch's
  hook requires (9, 0) before it calls admission (patch hunk in `muse_spark_nvfp4_moe.py`). So every layer took stock
  Marlin with no fast-path code run.
- Every turn was 220 tokens: 3 of 3 and 12 of 12, client exit 0.
- So this shows the rebased patch applies to the image's own package and serves cleanly as stock on a non-SM90 card.
  It does not reach admission; the first live admission is the H200.

## 6. What the H200 stage 2b + 3 job must now pin (new version on the clean v16 harness; not built here)

Items from the rebase report (`serving/m0e_rebase_297e54fd_20261110/REPORT.md` §7) are listed there. These are the
tiny-model and image items, with their v16 locations:

| # | pin | v16 location | new value |
|---|---|---|---|
| 1 | image | `box/run_m0e.sh:23` `IMAGE=lmsysorg/sglang:dev-muse-spark-open`; `remote_preflight.sh:23,58,61`; `--pull=never` at `run_m0e.sh:87,224,335` | `lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f` (16.1 GB compressed, 56.4 GB unpacked; pull on the VM, about 25 min at this PC's 11 MB/s, CLAIMED faster on the VM) |
| 2 | tiny tool dir | `run_m0e.sh:22` `TINYT`; `stage2b_arm.py:36` `TINY`, `:183` launcher | `serving/tools/tiny_muse_297e54fd` for make_tiny, st_io, verify_tiny, launch_tiny |
| 3 | client stays in the old dir | `run_m0e.sh:223` `$TINYT/client.py`; `stage2b_arm.py:189,218` `{TINY}/client.py` | `serving/tools/tiny_muse/client.py` (needs its own path variable once TINYT moves) |
| 4 | tool md5s | `stage2b_score.py:57-62` `TOOLS` + `LAUNCHER`; `PINS_m0e.md5:26-30` | make_tiny `f1b882799ca7582aae2b4dcfefddbe0d`, st_io `539a6f4bce55e4dce42498f91f6804c2`, verify_tiny `b9ff570a87cc619f7eff5ee577c6f5b6`, launch_tiny `8992c58901069dd24332dd80dc7eca00`, client `9d00f2b16c7a908e235ef6e8e4b593c2`; plus the 5 `ref/` files (make_tiny refuses changed ones) |
| 5 | tiny file set | `stage2b_score.py:66` `TINY_FILES` (still names `draft_config.json`) | `config.json, generation_config.json, hf_quant_config.json, processor_config.json, special_tokens_map.json, tokenizer.json, tokenizer_config.json, model.safetensors`; optionally pin their md5s (section 3: the image builds the same bytes) |
| 6 | build without `--draft` | `run_m0e.sh:232` make_tiny; `:236,284` `md5sum *` would fail on a `draft/` dir | `python3 -I $TINYT/make_tiny.py --out $S2B/tiny` (no `--draft`), `python3 -I $TINYT/verify_tiny.py $S2B/tiny` (both ran under `-I` in the image) |
| 7 | launcher env | `stage2b_arm.py:193` MODEL / PY / PORT | unchanged; the new launcher reads the same three and still `exec`s python |
| 8 | expected log lines | `stage2b_score.py:73-74` `LAYER_LINE`, `SUMMARY_LINE` | unchanged (CLAIMED from source, section 2) |
| 9 | args | `launch_tiny.sh` | live args at TP1/EP1: `--mem-fraction-static 0.85`, `--mm-feature-transport cpu`, `--enable-hierarchical-cache --hicache-size 1`, `--context-length 32768`, no prefill-graph cap, no Triton override, no drafter |
| 10 | patch md5 | `stage2b_score.py:56` `PATCH_MD5`, `m0e_score.py:30`, `tools/seal_v16.py:54` | `79ee7d9d931d8658f699fa49fed5a5e9` |
| 11 | health cap | `stage2b_score.py:72` `HEALTH_MAX_S = 600` | v16's cold stock_a on the H200 took **397.1 s** (285.5 s prefill capture, old image, `h200/results/m0e_20261109T130658Z`). The new image also runs a FlashInfer autotune before capture: 116 s cold here, none in v16's log. Cold could approach 600 s (CLAIMED). See question 1 |

Stage 3 is unaffected by the tiny model. Its pins are the rebase report's items 2-10 (base tree, `realprobe.py`
imports and so on).

## 7. Unverified

- Nothing ran on an H200, so the patch's admission in a live server (`_check_ep` refusal, summary line) is CLAIMED from
  source.
- Every local result carries the three LOCAL-ONLY deviations: Triton fused ops, smaller pools, a prefill graph cap.
- No real tokenizer or chat template: the server never tokenizes.
- The towers and the multimodal path never run (no media in any request).
- The tiny drafter has random weights (accept length 1.00); it shows plumbing only.
- The cause of stock-vs-stock disagreement is not established.

## 8. Sessions

- dev-job `20261110T181733-tiny-muse-297e54fd-2a365705e4ac` held the 297e54fd shallow fetch and a copy with the patch
  applied.
- dev-job `20261110T182948-tiny-muse-297e54fd-models-a05fc7548e52` held the tiny models and the warm caches.
- Both are finished and clean (19:08 UTC).
  - The second needed a `chown` of its cache dir first, because the containers wrote `/root/.cache` as root.
    `inner.sh` chowns only `/out`, so a later run should chown the cache dir too.
  - The models rebuild in 10 s, byte-identical.
- The judge image stays pulled locally (56.4 GB). / had 130 GB free at the end.

## 9. Open question

1. Should the new stage 2b job raise `HEALTH_MAX_S` from 600 s to 900 s, so the cold first arm (397 s on the old
   image, plus the new image's FlashInfer autotune) cannot fail on the cap? **Recommended: yes.** The alternative is an
   unscored warm-up launch in the same container. It costs one more server start, about 1.5 min on the H200 (CLAIMED
   from v16's warm arms, 79-81 s).

Note for the job design (not a question): keep stage 2b without the drafter, as pinned (`DFLASH=0`). The drafter run
here (d2) is plumbing evidence only, and report-only steps belong in a separate job (KB lesson of 2026-11-09).
