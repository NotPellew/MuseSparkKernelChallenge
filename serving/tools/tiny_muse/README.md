# tiny_muse — a 2-layer Muse Spark Open that SGLang loads unchanged

The serving track can only be measured on 8×H200 with the real 816B checkpoint.
Everything else — the weight hook, the MoE kernel, the graph capture, the patch
itself — has to be debugged somewhere cheaper. This directory builds a 2-layer
stand-in whose **per-layer shapes and checkpoint format are the real ones**, so
that SGLang's own loader, `MuseSparkNvFp4FusedMoEMethod._process_weights_for_marlin`
and `MuseSpark1xFp4Experts._forward_marlin` run without a single special case.

```
python serving/tools/tiny_muse/make_tiny.py --out $HOME/tiny-muse   # 3.0 GiB, ~10 s
python serving/tools/tiny_muse/verify_tiny.py $HOME/tiny-muse       # name/shape/dtype gate
bash   serving/tools/tiny_muse/launch_tiny.sh                       # judge flags at TP1
python serving/tools/tiny_muse/client.py --turns 3 --max-new-tokens 220
```

Built and verified on the dev box on 2026-10-27 (`verify_tiny: PASS`, 51 tensors,
3.00 GiB). **Not yet loaded by SGLang**: that needs the judge image (an H200 VM
or the node) — see `H200_COMMANDS.md`.

## Files

| file | what |
|---|---|
| `make_tiny.py` | writes `config.json`, `hf_quant_config.json`, `generation_config.json`, `draft_config.json`, `model.safetensors` |
| `st_io.py` | 130-line safetensors writer/reader (torch + numpy only; `safetensors` is not installed here) |
| `verify_tiny.py` | re-derives what the loader will ask for and fails on any missing/extra/wrong tensor |
| `launch_tiny.sh` | the judge's flags, TP1/EP1; `DFLASH=1` adds a drafter (needs `DRAFT=<model dir>`; no tiny drafter checkpoint is built yet) |
| `client.py` | multi-turn 220-token requests over `/generate` with `input_ids` |
| `local_probe.py` | what this GPU can do (device, missing deps, the Triton ops at serving shapes) |
| `local_moe_probe.py` | runs `problems/moe_w4a16/<cand>` here at T = 8/32/128/256 and times graph replays; `--board` uses the DF-off table, `--skip validate,mkw` stubs prepare stages, `--ep-offset 32` checks ids in `[32, 64)` |
| `H200_COMMANDS.md` | the exact single-H200-VM commands (not run yet) |
| `PROVENANCE.md` | where every config value came from, with sha256s |
| `ref/` | the three source JSONs, byte-identical |

## Deviations from the release, and why

| value | real | tiny | why it is safe / what it costs |
|---|---|---|---|
| `num_hidden_layers` | 62 | 2 (1 sliding + 1 full) | the port is per-layer; both layer types are present |
| `num_local_experts` | 256 (32 per GPU at EP8) | 32 | **the per-GPU shard is identical**: 32 experts × `[8192,2048]` + `[4096,2048]` NVFP4. Routing becomes top-8-of-32 instead of top-8-of-256 (denser); at EP1 `_expert_map is None`, so Marlin runs `is_ep=False` — the EP path is validated separately, see PORT_PLAN_moe.md §7 |
| `vocab_size` | 202048 | 8192 | embed + lm_head would be 6.6 GB of the 16 GB card; they touch no kernel we port |
| `max_position_embeddings` | 1048576 | 32768 | bounds the RoPE tables and the KV pool; `--context-length 32768` |
| `bos/eos/pad` | 200000/200001/200018 | 1/2/0 | must be < vocab_size; nothing else reads them |
| experts NVFP4 on **both** layers | layers 0 and 61 keep BF16 experts | both quantized | a BF16 expert stack at hidden 4096 is 5.4 GB; the BF16-expert path is not what we port |
| tokenizer | released | none (`--skip-tokenizer-init`) | the client sends `input_ids` |

Kept deliberately, because they are what the kernels see: `hidden_size 8192`,
`moe_hidden_size 4096`, `moe_intermediate_size 4096`, 128 q / 16 kv heads ×
head\_dim 64, top-8, `sliding_window 2048`, 46/16 sliding/full ratio per layer
type, FP32 router + `e_score_correction_bias`, `pre/post_expert_proj` 8192↔4096,
zero-centred norms, `qk_scale_factor`, `output_multiplier`, softcap 20.

Weight values are random but *well formed*: codes are random E2M1 nibbles, every
per-16 scale is exactly `1.0` (FP8 e4m3), every per-expert global and input scale
is `1.0` (so `w1_scale_2 == w3_scale_2`, which Marlin warns about otherwise),
norms store `0.0` (effective gain 1.0 via `gain_center`), the final norm stores
`1.0`, and residual gates store `3.0` (`sigmoid(3.0/0.3) ≈ 1`). The model
therefore produces finite, sane logits — it just says nonsense.

## What runs where (measured 2026-10-27)

| venue | what runs |
|---|---|
| **local sm_120** (RTX 5070 Ti, 15.5 GiB) | `make_tiny.py` + `verify_tiny.py`; our MoE kernel and the Triton glue **do** run (our kernels emulate wgmma with `mma.sync` off Hopper); SGLang itself does **not** — `sgl_kernel`, `flashinfer`, `flash-attn-4` are a cu13 stack that is not installed, and `auto` would pick the SM100+ FP4 MoE on sm_120 anyway (the judge's explicit `--moe-runner-backend marlin` is the only sane local choice) |
| **1×H200 VM, judge image** | the whole tiny model end-to-end at TP1/EP1, Marlin baseline included, FA3, CUDA graphs, `--enable-hierarchical-cache`; this is where the patch is actually exercised per-GPU |
| **8×H200 node via `okc serve check`** (from Nov 5, 3/day, c=16 only) | the real 816B model, the real drafter, the real scheduler: T = 128 per GPU. The first two checks are also the only full-model measurement we get |

`--skip-tokenizer-init` means the server returns ids, not text; `client.py`
prints TTFT / ITL / completion tokens instead. Every turn is forced to 220
tokens with `ignore_eos`, like the judge.

## Notes for the first VM run

* `launch_tiny.sh` keeps `--enable-hierarchical-cache`: whether the SWA pool
  engages for Muse is open question 5 in the recon, and the tiny model is the
  cheapest place to see the log line.
* `--mem-fraction-static 0.85` on 15.5 GiB leaves ~10 GB for KV; 2 layers ×
  16 kv heads × 64 × 1 B (FP8) = 4 KB/token, so 32 × 32K tokens fit.
* If the server dies during graph capture, the first thing to check is
  `--cuda-graph-max-bs-decode 32` with `T = 8·bs`: 32 requests → T = 256, which is
  the largest MoE batch the port must handle.
