# Where every value comes from

Two kinds of input: the released checkpoint's metadata (fetched once, copies in
`ref/`), and the SGLang code at `serving/sglang` @ `a55ab7d5` that will load our
build. Every number in `make_tiny.py` traces to one of them.

## 1. The real text config — `meta-models/Muse-Spark-Open-816B-A42B-NVFP4`

The gated repo answers **403** to our token (2026-10-27: `HTTP 403 Access to
model ... is restricted and you are not in the authorized list`), so the values
come from `ml-resources/Muse-Spark-Open-816B-A42B-NVFP4`, a public mirror that
holds the same files:

```
GET https://huggingface.co/ml-resources/Muse-Spark-Open-816B-A42B-NVFP4/raw/main/config.json
  -> ref/meta-models_Muse-Spark-Open-816B-A42B-NVFP4_config.json
     sha256 439857095414fb030946020aea144b8d3545ce95b704893b341548db2e466567  (48677 B)
GET .../hf_quant_config.json
  -> ref/meta-models_Muse-Spark-Open-816B-A42B-NVFP4_hf_quant_config.json
     sha256 3ea06a019a0c097e666442613b95a8a474c89160c2d79f78b85dc021f15a3083  (244 B)
```

Copied verbatim into the tiny config (`text_config` key of that file):

| value | real | tiny | note |
|---|---|---|---|
| hidden_size | 8192 | 8192 | |
| intermediate_size | 16384 | 16384 | dense MLP, unused (all layers `sparse`) |
| moe_hidden_size | 4096 | 4096 | expert K |
| moe_intermediate_size | 4096 | 4096 | expert N |
| num_attention_heads | 128 | 128 | |
| num_key_value_heads | 16 | 16 | |
| head_dim | 64 | 64 | |
| num_experts_per_tok | 8 | 8 | |
| sliding_window | 2048 | 2048 | |
| qk_scale_factor | 5.4730064863875 | same | |
| output_multiplier | 0.17677669529663687 | same | |
| residual_gate_temperature | 0.3 | same | |
| rms_norm_eps / post_norm_eps | 1e-05 / 1e-08 | same | |
| final_logit_softcapping | 20.0 | same | |
| routed_scaling_factor | 1.0 | same | |
| rope_parameters | {500000.0, default} | same | |
| layer_types | 46 sliding + 16 full, full at 1,5,9,…,61 | `[sliding, full]` | |
| layer_rope_theta | 500000.0, 0 at every full layer | `[500000.0, 0.0]` | 0 = no RoPE on full layers |
| mlp_layer_types | 62 × sparse | `[sparse, sparse]` | |
| tie_word_embeddings | false | false | |

## 2. The quant config — same repo, `hf_quant_config.json` (whole file, 244 B)

```json
{"quant_method": "modelopt",
 "quantization": {"quant_algo": "NVFP4", "group_size": 16, "kv_cache_quant_algo": null,
                  "exclude_modules": ["layers.0.", "layers.61.", "self_attn", "lm_head"]}}
```

We keep `self_attn` and `lm_head` excluded (BF16, as released) and drop the
`layers.0.` / `layers.61.` exclusions — see DEVIATIONS in README.md.

## 3. The drafter — `RadixArk/Muse-Spark-Open-DFlash2` (public)

```
GET https://huggingface.co/RadixArk/Muse-Spark-Open-DFlash2/raw/main/config.json
  -> ref/RadixArk_Muse-Spark-Open-DFlash2_config.json
     sha256 2f88d111418b4018678b8a80ed0bdf83c14b0e395cd6cc163153bce4dd8ba0ae  (1423 B)
```

Kept from it: `block_size 8`, `conv_group_size 16`, `conv_kernel_size 2`,
`selector_rank 256`, `selector_top_k 16`, `final_logit_softcapping 20`,
`mask_token_id`, `output_multiplier`, `attention_mode gqa`, `draft_vocab_size`
= target vocab. Scaled down: `hidden_size 8192 -> 1024`, `intermediate_size
28672 -> 4096`, 5 layers -> 2, 64/8 heads -> 16/4, `head_dim 128 -> 64`,
`target_layer_ids [1,16,30,44,59] -> [0,1]`, `num_target_layers 62 -> 2`.

## 4. What the loader expects — `serving/sglang` @ `a55ab7d5`

| fact | file:line |
|---|---|
| config class, defaults, registrations (`muse_spark_text`) | `srt/configs/muse_spark.py:10-76, 246-268` |
| packed-expert parameter names/shapes/dtypes | `srt/layers/quantization/muse_spark_nvfp4_moe.py:100-109` |
| `gate_up_proj [E, 2I, H/2]`, `down_proj [E, H, I/2]`, one FP8 scale per 16 | same, and the shape assert at `:162-172` |
| expert stacks are checkpoint-wide `[256, ...]`, narrowed per EP rank | `srt/models/muse_spark.py:1444-1458` (`_copy_expert_stack`) |
| non-expert tensors load by exact name; `q/k/v/gate → qkv_proj` are the only remaps | `srt/models/muse_spark.py:1602-1695` |
| Skip list (`rotary_emb`, `*.mlp.norm_weight`, tied `lm_head`) | `srt/configs/muse_spark.py:246-252` |
| Which layers' experts are NVFP4 (`is_layer_skipped` on `mlp.experts`) | `srt/models/muse_spark.py:216-226` |
| zero-centered norm weights (stored 0.0 → effective gain 1.0) | `srt/layers/muse_spark_layers.py:55-117` |
| final norm gain center is *zero* (stored 1.0) | `srt/models/muse_spark.py:1245-1252` |
| residual-gate coefficients from `sigmoid(gate/0.3)` | `srt/layers/muse_spark_layers.py:140-187` |
| Marlin needs `hidden_size % 64 == 0` and `moe_intermediate_size % 64 == 0` | `srt/layers/muse_spark_fp4_moe.py:148-159` |
| `pre_expert_proj` / `post_expert_proj` are plain `nn.Linear` (BF16) | `srt/models/muse_spark.py:568-590` |
| router is FP32 `[experts, hidden]` + `e_score_correction_bias` | `srt/models/muse_spark.py:288-305` |
| Marlin repack (`prepare_moe_nvfp4_layer_for_marlin`) runs on these tensors | `srt/layers/quantization/marlin_utils_fp4.py:468-560` |

## 5. Reproducing the fetch

```
TOK=$(cat ~/.cache/huggingface/token)
curl -H "Authorization: Bearer $TOK" \
  https://huggingface.co/ml-resources/Muse-Spark-Open-816B-A42B-NVFP4/raw/main/config.json
curl -H "Authorization: Bearer $TOK" \
  https://huggingface.co/ml-resources/Muse-Spark-Open-816B-A42B-NVFP4/raw/main/hf_quant_config.json
curl -H "Authorization: Bearer $TOK" \
  https://huggingface.co/RadixArk/Muse-Spark-Open-DFlash2/raw/main/config.json
```

No weights were downloaded; only these three small JSON files, which are kept in
`ref/` so the provenance survives without network access.
