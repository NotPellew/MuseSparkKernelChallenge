# Where every value comes from (tiny Muse Spark for SGLang 297e54fd)

Three kinds of input:
1. the released checkpoint's metadata, kept byte-identical in `ref/` (make_tiny.py refuses a changed file, sha256 below);
2. the SGLang source at `297e54fd105e974cdf401e5b4d20253a22c16f90` (v0.5.23), the commit the judge image
   `lmsysorg/sglang@sha256:f832b5c3…` is built from; all `file:line` below are under `python/sglang/` of that commit;
3. deliberate deviations, each listed with its reason in `make_tiny.py` (`*_DEVIATIONS`) and in section 5.

Written 2026-11-10 by the implementation sub-agent (Opus 5.5). The source lines were read from a shallow fetch of
297e54fd in dev-job `20261110T181733-tiny-muse-297e54fd-2a365705e4ac`.

## 1. Released metadata (`ref/`)

| file | sha256 | from |
|---|---|---|
| `meta-models_Muse-Spark-Open-816B-A42B-NVFP4_config.json` (48,677 B) | `439857095414fb030946020aea144b8d3545ce95b704893b341548db2e466567` | copied from `serving/tools/tiny_muse/ref/` (fetched 2026-10-27 from the public mirror); re-fetched 2026-11-10 from `meta-models/…/resolve/main/config.json`: identical |
| `meta-models_…_hf_quant_config.json` (244 B) | `3ea06a019a0c097e666442613b95a8a474c89160c2d79f78b85dc021f15a3083` | same; re-fetched 2026-11-10: identical |
| `meta-models_…_processor_config.json` (1,399 B) | `44e5753bc4bfccc3461e9550cdb0881391cf0d764eee9ce6e80a99f285bae789` | fetched 2026-11-10 from `meta-models/Muse-Spark-Open-816B-A42B-NVFP4/resolve/main/processor_config.json` |
| `RadixArk_Muse-Spark-Open-DFlash2_config.json` (1,423 B) | `2f88d111418b4018678b8a80ed0bdf83c14b0e395cd6cc163153bce4dd8ba0ae` | copied from `serving/tools/tiny_muse/ref/` |
| `RadixArk_Muse-Spark-Open-DFlash2_safetensors_header.json` (8,960 B) | `cc74b21a05823807fc34c099a12612a7f68812214f5aaa7d40d9b3583191016b` | copied from `serving/rehearsal_2026-10-30/ref/` (the released drafter's tensor names and shapes) |

Read on 2026-11-10 but not kept (data only, in the session scratchpad): the release's `tokenizer_config.json`
(364,712 B; the special-token ids in section 3), `model.safetensors.index.json` (230,613 B; the 2,360 released tensor
names, used to check every name in section 4), `special_tokens_map.json` and `generation_config.json`. The repo listing
(`/api/models/meta-models/…/tree/main`) shows the release ships these files plus `tokenizer.json` (28 MB),
`l4_200k_base`, `chat_template.jinja` and the weights; nothing else was downloaded, no weights.

## 2. Why the old tiny model no longer loads

| fact | file:line |
|---|---|
| the registry loads each model module's `EntryClass` only | `srt/models/registry.py:134-135` |
| the only Muse entry class is `MuseSparkForConditionalGeneration`; `MuseSpark1xForCausalLM` (old tiny's architecture) is gone | `srt/models/muse_spark_omni.py:474` (the text model `MuseSparkTextForCausalLM`, `srt/models/muse_spark.py:1249`, has no `EntryClass`) |
| Muse server defaults key on the same name | `srt/arg_groups/muse_spark_hook.py:14` |
| configs: `muse_spark` (omni), `muse_spark_text`, `muse_spark_vision`, `muse_spark_audio`, all registered | `srt/configs/muse_spark.py:6-7, 120-121, 173-174, 205-211, 253-259` |
| the omni model builds the text decoder from `text_config`, then NaViT, its adapter and projection, and the audio encoder (skipped only under `--language-only`, which the judge does not pass) | `srt/models/muse_spark_omni.py:150-219` |
| SWA / full layer ids come from `text_config.layer_types` for this architecture (so the old `hybrid_layer_pattern` key is dropped) | `srt/configs/model_config.py:2801-2811` |
| the multimodal processor is built even under `--skip-tokenizer-init`; it loads the HF processor from the model dir | `srt/managers/tokenizer_manager.py:612-634, 4050-4059`; `srt/utils/hf_transformers/processor.py` `get_processor` |
| the processor resolves these special tokens at startup (`<|soft_audio_*|>` optional) and reads `processor_config.json` | `srt/multimodal/processors/muse_spark_omni.py:430-460, 697-740` |
| a missing `chat_template.jinja` in a local dir only logs a warning | `srt/arg_groups/muse_spark_hook.py:69-111` |

## 3. Config values

`config.json` is the released file with these changes only (`make_tiny.py` `TEXT_/VISION_/AUDIO_/TOP_DEVIATIONS`):

| key | released | tiny | constraint (297e54fd) |
|---|---|---|---|
| `text_config.num_hidden_layers` | 62 | 2 | lists must have this many entries, `configs/muse_spark.py:93-95` |
| `text_config.layer_types` | 46 sliding + 16 full | `[sliding, full]` | `configs/muse_spark.py:96-97` |
| `text_config.layer_rope_theta` | 500000.0, 0 on full layers | `[500000.0, 0.0]` | |
| `text_config.mlp_layer_types` | 62 × sparse | `[sparse, sparse]` | `configs/muse_spark.py:98-99` |
| `text_config.num_local_experts` | 256 (32 per GPU at EP8) | 32 | EP divisibility `models/muse_spark.py:489-490`; the patch's per-rank contract (32, 4096, 4096, 8), `layers/moe/muse_spark_wgs/runner.py:9-11`, `packing.py:17`, `admission.py` `_check_shapes` |
| `text_config.vocab_size` | 202048 | 8192 | embed + lm_head would be 6.6 GB |
| `text_config.max_position_embeddings` | 1048576 | 32768 | with `--context-length 32768` |
| `text_config.bos/eos/pad_token_id` | 200000 / 200001 / 200018 | 0 / 1 / 18 | released id − 200000 (section 3a) |
| `vision_config.hidden_size / intermediate_size / num_attention_heads / num_hidden_layers / layer_types` | 1536 / 8960 / 16 / 50 / 50 entries | 32 / 64 / 2 / 1 / `[full_attention]` | `hidden % heads`, `muse_spark_navit.py:269-270`; head_dim % 4 for axial RoPE, `:59-60`; types `:383-386` |
| `vision_config` patch_size 14, patch_temporal 2, merge_size 2, pos_emb 32×32, rope axial, gelu | | **kept** | `processor_config.json` has the same geometry; NaViT `:369-395`, gelu / rope `:378-382` |
| `audio_config.num_hidden_layers / depths / hidden_sizes / patch_sizes` | 4 / [2,2,2,2] / [256…2048] / [16,6,5,4] | 1 / [1] / [16] / [1920] | equal lengths, `muse_spark_audio.py:92-98`; 1,920 samples per token kept (`processor_config.json` `samples_per_token`) |
| `audio_config.out_hidden_size` | 8192 | **kept** | must equal text hidden, `muse_spark_omni.py:218-219` |
| `out_hidden_size` | 6144 | 128 | = vision hidden × merge² , `muse_spark_omni.py:187-188`, `muse_spark_navit.py:389` |
| `projector_hidden_size` | 4096 | 64 | |
| `image_token_id / video_token_id / audio_token_id` | 200092 / 200091 / 200038 | 92 / 91 / 38 | `<|patch|>`, `<|video|>`, `<|audio|>` in the release's tokenizer_config |
| `quantization_config` | flat modelopt NVFP4, group 16, `exclude_modules` (4) + `modules_to_not_convert` (762) | same format; `exclude_modules` `[self_attn, lm_head]`; `modules_to_not_convert` = the same kinds of names for the tiny modules (39), **no experts entry** | read first, `configs/model_config.py:1727-1736`; flat format and precedence `ignore` > `modules_to_not_convert` > `exclude_modules`, `layers/quantization/modelopt_quant.py:1615-1656`; matching `layers/quantization/utils.py:48-60, 70-122`; per-layer use `models/muse_spark.py:160-166, 1094-1101` |
| everything else (hidden 8192, moe dims 4096, 128 / 16 heads × 64, top-8, window 2048, eps, softcap, multipliers, gelu projector) | | **kept** | |

`hf_quant_config.json` is the released nested file with `exclude_modules` `[self_attn, lm_head]` (the release adds
`layers.0.` and `layers.61.`). 297e54fd reads it only when `config.json` has no `quantization_config`
(`configs/model_config.py:1743-1822`); both select the same NVFP4 layers (verify_tiny checks it).

### 3a. Tokens

The release's tokenizer is a 202,048-id byte-level BPE whose 1,818 special tokens are ids 200000-201817. Tiny uses a
synthetic WordLevel `tokenizer.json` (8,192 ids, `tokenizer_class` PreTrainedTokenizerFast as released): every special
token the configs or the processor name sits at released id − 200000, the rest of 0-1817 are reserved specials,
1818-8191 are plain words `t<id>`, and id 3 is a WordLevel unknown token (the release has none).

| name | released id | tiny id | used by |
|---|---|---|---|
| `<|begin_of_text|>` / `<|end_of_text|>` / `<|finetune_right_pad|>` | 200000 / 200001 / 200018 | 0 / 1 / 18 | bos / eos / pad |
| `<|reserved_special_token_200002|>` | 200002 | 2 | drafter `mask_token_id` |
| `<|eot|>` | 200008 | 8 | second eos, `generation_config.json` |
| `<|audio|>` / `<|video|>` / `<|patch|>` | 200038 / 200091 / 200092 | 38 / 91 / 92 | audio / video / image token ids |
| `<|image_start|>` `<|image_end|>` `<|vid_start|>` `<|vid_end|>` `<|vid_frame_separator|>` `<|image|>` | 200080-200083, 200087, 200090 | 80-83, 87, 90 | processor |
| `<|soft_audio_start|>` / `<|soft_audio_end|>` | 201463 / 201464 | 1463 / 1464 | processor (optional) |

`client.py` draws prompt ids uniformly from 0-8191, so prompts contain special ids, as with the old tiny model (whose
bos / eos / pad were 1 / 2 / 0). Requests carry no media, and `ignore_eos` is set.

## 4. Tensors

Names are the release's (`model.safetensors.index.json`: the decoder names of layer 1, the 30 tower name patterns, all
present in the tiny file at tiny shapes; the drafter's from its released header).

| fact | file:line |
|---|---|
| decoder tensors load by exact name; `q/k/v/gate_proj → qkv_proj` are the only remaps; q/k rows are re-interleaved per head | `models/muse_spark.py:1523-1617` |
| skip list (`rotary_emb`, `num_tokens_per_expert`, `*.mlp.norm_weight`, `embed_norm.weight`, tied `lm_head`) | `configs/muse_spark.py:245-250` |
| packed-expert parameter names, shapes, dtypes: `gate_up_proj [E, 2I, H/2]` u8, `down_proj [E, H, I/2]` u8, FP8 scale per 16, `*_scale_2` and `*_input_scale` FP32 | `layers/muse_spark/muse_spark_nvfp4_moe.py:87-116` |
| expert stacks are checkpoint-wide `[E, …]`, narrowed per EP rank | `models/muse_spark.py:1367-1384` |
| router FP32 `[experts, hidden]` + `e_score_correction_bias` | `models/muse_spark.py:212-251, 513-515` |
| `pre_expert_proj` / `post_expert_proj` plain `nn.Linear` BF16 on CUDA; norms zero-centred (stored 0 → gain 1), post-expert norm under `.experts` | `models/muse_spark.py:534-541, 556-572, 610` |
| embedding norm has no weight | `models/muse_spark.py:1084-1086` |
| tower tensors load by exact name (unknown names raise `KeyError`); vision q/k re-interleaved with `(heads, 2, rows/heads/2)` | `models/muse_spark_omni.py:418-471` |
| NaViT: patch embedding `[hid, 3·p²·t]`, position table `[pos_h·pos_w, hid]`, `ln_pre` / `ln_post`, per layer `norm1/2`, `attn.{q,k,v,proj}` with bias, `mlp.fc1/fc2` with bias | `layers/muse_spark/muse_spark_navit.py:214-253, 256-310, 394-438`; `layers/attention/vision.py:1069+` (qkv_proj / proj) |
| adapter `fc1 [proj, out]`, `fc2 [proj, proj]`, no bias; projection `[text hidden, proj]` | `muse_spark_navit.py:313-352`; `muse_spark_omni.py:209-215` |
| audio: per stage `patch_embedder.proj` (bias) + `norm`, per block depthwise `conv [h, 1, k]` + bias, `norm`, `mlp.fc1/fc2` (bias); then `norm`, `proj` (bias), `post_proj_norm` | `layers/muse_spark/muse_spark_audio.py:15-127` |
| no loader reports a missing tensor (uninitialized memory would be served) | `models/muse_spark.py:1523-1617`, `muse_spark_omni.py:418-471`, `models/dflash.py:886+` (ignores unknown names) |
| drafter: hidden must be the target's (no lm_head; uses the target's), `selector_rank` required | `models/dflash.py:1264-1282` |

Values are random but well formed, as before: E2M1 codes uniform, every FP8 block scale 1.0, every global and input
scale 1.0, zero-centred norms 0.0, the final norm and tower norms 1.0, biases 0, residual gates 3.0.

## 5. Deviations from the release, and what they cost

| value | release | tiny | effect |
|---|---|---|---|
| decoder layers | 62 | 2 (1 sliding + 1 full) | the port is per layer; both attention kinds present |
| experts | 256 (32 per GPU) | 32, all local at EP1 | the per-rank shape is identical, so the patch's `_check_shapes` passes; its `_check_ep` then refuses ("the self-test needs experts outside the rank"), so every layer is stock by design (as with the old tiny model) |
| experts of layers 0 and 61 | BF16 | NVFP4 (both tiny layers) | a BF16 32-expert stack is 5.4 GB; the BF16 path is not what the patch changes |
| vocab | 202048 | 8192 | synthetic tokenizer, section 3a |
| towers | 50-layer NaViT, 4-stage audio | 1 layer / 1 stage, tiny widths | never run (no media); built and loaded through the real code |
| drafter (`--draft`) | 5 layers, 64/8 heads, MLP 28672 | 1 layer, 8/1 heads (one TP8 rank's), MLP 3584, reads layers [0, 1] | plumbing only, random weights |
| tokenizer / chat template | released | synthetic / none | `--skip-tokenizer-init` |

## 6. Checked by running (2026-11-10, MEASURED; logs in `rehearsal_20261110/`)

| fact | evidence |
|---|---|
| transformers 5.19.0 in the judge image registers no Muse Spark processor (only `muse_glimmer`), so `AutoProcessor` on a dir with the release's `processor_config.json` returns the tokenizer; SGLang logs "TokenizersBackend, reloading via get_tokenizer" and builds `MuseSpark1xOmniMultimodalProcessor` on it | `logs/cpu_probe.log`; `arms/r1_stock_a/server.log` (lines with "Processor tokenizer" and "Multimodal preprocess cache") |
| the config parses as `MuseSparkConfig`; all 8 required and both optional special tokens resolve | `logs/cpu_probe.log` |
| the server loads the tiny model as `MuseSparkForConditionalGeneration` with `quant=modelopt_fp4, quant_algo=NVFP4`, FP8 KV by default, hybrid SWA pools | `arms/a0_plain/server.log` "Load weight end", "Use fp8_e4m3 KV cache by default for Muse Spark" |
| `--hicache-size 1` splits into a full-layer host pool of 271,268 tokens (0.56 GB) and an SWA host pool of 217,014 tokens (0.44 GB) | `arms/r1_stock_a/server.log` "Allocating … host pool" |
| make_tiny is deterministic and platform-independent here: the PC (`.venv-judge`, torch 2.14.1) and the image's python write byte-identical files (8 md5s) | `logs/final_2a_nodraft_md5.txt`, `logs/img_build.log` |
| the drafter (`--draft`) loads with `--speculative-draft-attention-backend fa4` on sm_120 (fa4 has an sm120 kernel; the drafter's KV becomes BF16 for fa4) | `arms/d2_dflash_fa4_mem18/server.log` |
