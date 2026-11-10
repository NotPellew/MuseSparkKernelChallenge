#!/usr/bin/env python3
"""Build a tiny 2-layer Muse Spark Open checkpoint that SGLang 297e54fd (v0.5.23) loads unchanged.

    python3 serving/tools/tiny_muse_297e54fd/make_tiny.py --out /path/to/tiny-muse
    python3 serving/tools/tiny_muse_297e54fd/make_tiny.py --out /path/to/tiny-muse --draft   # + draft/ (DFLASH=1)

297e54fd only registers the released architecture, ``MuseSparkForConditionalGeneration``
(``srt/models/muse_spark_omni.py:474``): a text decoder plus a NaViT vision tower and a
waveform audio tower, with a multimodal processor that the tokenizer manager builds even
under ``--skip-tokenizer-init`` (``srt/managers/tokenizer_manager.py:612-628``). So this
build writes the released repository's file set, scaled down:

    config.json              the released omni config (ref/), with the DEVIATIONS below
    hf_quant_config.json     the released nested modelopt file, with the tiny exclude list
    generation_config.json   the released one, with the tiny special-token ids
    processor_config.json    the released one, byte-identical (ref/)
    tokenizer.json           a synthetic WordLevel tokenizer (8,192 ids), see TOKENIZER below
    tokenizer_config.json    PreTrainedTokenizerFast, as released
    special_tokens_map.json  bos / eos / pad, as released
    model.safetensors        random weights, real tensor names / shapes / dtypes
    draft/ (--draft only)    a tiny DFlash2 drafter (config.json + model.safetensors)

The MoE layers are exactly the old tiny model's: per-rank NVFP4 expert stacks of
32 x [8192, 2048] + 32 x [4096, 2048] (the shapes the M0e patch admits, admission.py
``_check_shapes``), so ``MuseSparkNvFp4FusedMoEMethod._process_weights_for_marlin`` runs on
them as on the 816B release. Every source value and line is in PROVENANCE.md.

Sizes: about 3.0 GiB on disk (+0.5 GiB with --draft); peak host RAM about 1 GB (one tensor
at a time; no safetensors / tokenizers dependency, see st_io.py).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from st_io import Writer  # noqa: E402

# --------------------------------------------------------------------------- the released files (ref/)
REF = os.path.join(HERE, "ref")
REAL_REPO = "meta-models_Muse-Spark-Open-816B-A42B-NVFP4"
REF_SHA256 = {
    f"{REAL_REPO}_config.json": "439857095414fb030946020aea144b8d3545ce95b704893b341548db2e466567",
    f"{REAL_REPO}_hf_quant_config.json": "3ea06a019a0c097e666442613b95a8a474c89160c2d79f78b85dc021f15a3083",
    f"{REAL_REPO}_processor_config.json": "44e5753bc4bfccc3461e9550cdb0881391cf0d764eee9ce6e80a99f285bae789",
    "RadixArk_Muse-Spark-Open-DFlash2_config.json": "2f88d111418b4018678b8a80ed0bdf83c14b0e395cd6cc163153bce4dd8ba0ae",
    "RadixArk_Muse-Spark-Open-DFlash2_safetensors_header.json": "cc74b21a05823807fc34c099a12612a7f68812214f5aaa7d40d9b3583191016b",
}


def ref_path(name: str) -> str:
    """A reference file, refused unless its bytes are the recorded ones."""
    path = os.path.join(REF, name)
    with open(path, "rb") as fh:
        got = hashlib.sha256(fh.read()).hexdigest()
    if got != REF_SHA256[name]:
        raise SystemExit(f"ref/{name}: sha256 {got} != recorded {REF_SHA256[name]}")
    return path


def load_ref(name: str) -> dict:
    with open(ref_path(name)) as fh:
        return json.load(fh)


# --------------------------------------------------------------------------- tokens
# Every special token the configs or the processor name, at (released id - 200000). The
# released ids are in the released tokenizer_config.json (added_tokens_decoder, ids
# 200000-201817, all special); the names the processor resolves are listed at
# srt/multimodal/processors/muse_spark_omni.py:707-720.
SPECIAL_BASE = 200000
N_SPECIAL = 1818  # released added tokens 200000..201817 -> tiny 0..1817
RELEASED_SPECIAL = {
    "<|begin_of_text|>": 200000,  # bos
    "<|end_of_text|>": 200001,  # eos
    "<|reserved_special_token_200002|>": 200002,  # the drafter's mask_token_id
    "<|eot|>": 200008,  # second eos in generation_config.json
    "<|finetune_right_pad|>": 200018,  # pad
    "<|audio|>": 200038,  # audio_token_id
    "<|image_start|>": 200080,
    "<|image_end|>": 200081,
    "<|vid_start|>": 200082,
    "<|vid_end|>": 200083,
    "<|vid_frame_separator|>": 200087,
    "<|image|>": 200090,
    "<|video|>": 200091,  # video_token_id
    "<|patch|>": 200092,  # image_token_id
    "<|soft_audio_start|>": 201463,
    "<|soft_audio_end|>": 201464,
}
TINY_ID = {name: real - SPECIAL_BASE for name, real in RELEASED_SPECIAL.items()}
UNK = "<|tiny_unk|>"  # WordLevel needs an unknown token; the release (byte-level BPE) has none
UNK_ID = 3  # an id the release leaves reserved (200003)


def tiny_id(real_id: int) -> int:
    if not SPECIAL_BASE <= real_id < SPECIAL_BASE + N_SPECIAL:
        raise SystemExit(f"special id {real_id} is outside the released special range")
    return real_id - SPECIAL_BASE


# --------------------------------------------------------------------------- config
# What this build changes from the released config.json, and why. Everything else is copied.
TEXT_DEVIATIONS = dict(
    num_hidden_layers=2,  # was 62: one sliding + one full layer (both layer kinds, per-layer port)
    layer_types=["sliding_attention", "full_attention"],
    layer_rope_theta=[500000.0, 0.0],  # 0.0 = no RoPE on full layers, as released
    mlp_layer_types=["sparse", "sparse"],
    num_local_experts=32,  # was 256 (32 per GPU under EP8): at EP1 the rank keeps all 32
    vocab_size=8192,  # was 202048: embed + lm_head would be 6.6 GB
    max_position_embeddings=32768,  # was 1048576: bounds the RoPE tables and the KV pool
    bos_token_id=tiny_id(200000),
    eos_token_id=tiny_id(200001),
    pad_token_id=tiny_id(200018),
)
# The towers never run (no request carries media), so they are the smallest the loader and
# the processor accept; the processor-facing geometry (patch 14, temporal 2, merge 2, the
# 32x32 position grid, 1,920 samples per audio token) is the released one.
VISION_DEVIATIONS = dict(
    hidden_size=32,  # was 1536; head_dim 16 (rope needs head_dim % 4 == 0, muse_spark_navit.py:59)
    intermediate_size=64,  # was 8960
    num_attention_heads=2,  # was 16
    num_hidden_layers=1,  # was 50
    layer_types=["full_attention"],  # one entry per layer (muse_spark_navit.py:383-386)
)
AUDIO_DEVIATIONS = dict(
    num_hidden_layers=1,  # was 4; stages must match (muse_spark_audio.py:92-98)
    depths=[1],  # was [2, 2, 2, 2]
    hidden_sizes=[16],  # was [256, 512, 1024, 2048]
    patch_sizes=[1920],  # was [16, 6, 5, 4]: same product, 1,920 samples per token
)
TOP_DEVIATIONS = dict(
    out_hidden_size=32 * 2 * 2,  # vision hidden x merge_size^2 (muse_spark_omni.py:187-188); was 6144
    projector_hidden_size=64,  # was 4096
    image_token_id=tiny_id(200092),
    video_token_id=tiny_id(200091),
    audio_token_id=tiny_id(200038),
)
# Released exclude lists: hf_quant_config.json ["layers.0.", "layers.61.", "self_attn", "lm_head"],
# config.json modules_to_not_convert (762 names: lm_head, every attention / pre / post projection,
# layers 0 and 61's experts, every tower linear). SGLang 297e54fd reads config.json's flat
# quantization_config first (configs/model_config.py:1727) and there modules_to_not_convert wins
# over exclude_modules (layers/quantization/modelopt_quant.py:1653-1656). Tiny keeps both layers'
# experts NVFP4 (a BF16 32-expert stack is 5.4 GB and is not the path the patch changes), so it
# lists the same kinds of names for its own modules, minus the experts.
EXCLUDE_MODULES = ["self_attn", "lm_head"]


def modules_to_not_convert(text: dict, vision: dict, audio: dict) -> list:
    names = ["lm_head"]
    for i in range(audio["num_hidden_layers"]):
        for b in range(audio["depths"][i]):
            names += [f"model.audio_tower.layers.{i}.conv_blocks.{b}.mlp.fc1",
                      f"model.audio_tower.layers.{i}.conv_blocks.{b}.mlp.fc2"]
        names.append(f"model.audio_tower.layers.{i}.patch_embedder.proj")
    names.append("model.audio_tower.proj")
    for i in range(text["num_hidden_layers"]):
        L = f"model.language_model.layers.{i}"
        names += [f"{L}.mlp.post_expert_proj", f"{L}.mlp.pre_expert_proj"]
        names += [f"{L}.self_attn.{p}" for p in ("gate_proj", "k_proj", "o_proj", "q_proj", "v_proj")]
    names += ["model.vision_adapter.fc1", "model.vision_adapter.fc2", "model.vision_projection"]
    for i in range(vision["num_hidden_layers"]):
        V = f"model.vision_tower.layers.{i}"
        names += [f"{V}.attn.{p}" for p in ("k_proj", "proj", "q_proj", "v_proj")]
        names += [f"{V}.mlp.fc1", f"{V}.mlp.fc2"]
    names.append("model.vision_tower.patch_embedder.patch_embedding")
    return sorted(names)


def full_config() -> dict:
    real = load_ref(f"{REAL_REPO}_config.json")
    cfg = copy.deepcopy(real)
    cfg["text_config"].update(copy.deepcopy(TEXT_DEVIATIONS))
    cfg["vision_config"].update(copy.deepcopy(VISION_DEVIATIONS))
    cfg["audio_config"].update(copy.deepcopy(AUDIO_DEVIATIONS))
    cfg.update(copy.deepcopy(TOP_DEVIATIONS))
    q = cfg["quantization_config"]
    q["exclude_modules"] = list(EXCLUDE_MODULES)
    q["modules_to_not_convert"] = modules_to_not_convert(cfg["text_config"], cfg["vision_config"], cfg["audio_config"])
    v = cfg["vision_config"]
    if cfg["out_hidden_size"] != v["hidden_size"] * v["merge_size"] ** 2:
        raise SystemExit("out_hidden_size must be vision hidden x merge_size^2")
    if cfg["audio_config"]["out_hidden_size"] != cfg["text_config"]["hidden_size"]:
        raise SystemExit("audio out_hidden_size must equal text hidden_size")
    return cfg


def quant_config() -> dict:
    real = load_ref(f"{REAL_REPO}_hf_quant_config.json")
    q = copy.deepcopy(real)
    q["quantization"]["exclude_modules"] = list(EXCLUDE_MODULES)
    return q


def generation_config(text: dict) -> dict:
    return {
        "bos_token_id": text["bos_token_id"],
        "eos_token_id": [tiny_id(200001), tiny_id(200008)],
        "pad_token_id": text["pad_token_id"],
        "max_length": text["max_position_embeddings"],
        "do_sample": True,
        "temperature": 1.0,
        "top_p": 1,
        "top_k": 64,
    }


# --------------------------------------------------------------------------- tokenizer
# TOKENIZER: the released tokenizer is a 202,048-id byte-level BPE (tokenizer.json, 28 MB) whose
# special tokens sit at 200000+. The tiny model has 8,192 ids, so it gets a synthetic WordLevel
# tokenizer with the same special-token names at (released id - 200000) and plain words "t<id>"
# above 1817. The server never tokenizes (--skip-tokenizer-init, the client sends input_ids); the
# processor only resolves the special names at startup.
def tokenizer_files(vocab_size: int) -> dict:
    names = {i: f"<|tiny_reserved_special_token_{i}|>" for i in range(N_SPECIAL)}
    for name, i in TINY_ID.items():
        names[i] = name
    names[UNK_ID] = UNK
    vocab = {names[i]: i for i in range(N_SPECIAL)}
    vocab.update({f"t{i}": i for i in range(N_SPECIAL, vocab_size)})
    if len(vocab) != vocab_size:
        raise SystemExit("tokenizer vocab is not the model vocab")
    added = [
        {"id": i, "content": names[i], "single_word": False, "lstrip": False, "rstrip": False,
         "normalized": False, "special": True}
        for i in range(N_SPECIAL)
    ]
    tok = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added,
        "normalizer": None,
        "pre_tokenizer": {"type": "WhitespaceSplit"},
        "post_processor": None,
        "decoder": None,
        "model": {"type": "WordLevel", "vocab": vocab, "unk_token": UNK},
    }
    tok_cfg = {
        "added_tokens_decoder": {str(a["id"]): {k: a[k] for k in ("content", "lstrip", "normalized", "rstrip",
                                                                   "single_word", "special")} for a in added},
        "bos_token": "<|begin_of_text|>",
        "add_bos_token": True,
        "clean_up_tokenization_spaces": False,
        "eos_token": "<|end_of_text|>",
        "extra_special_tokens": {},
        "pad_token": "<|finetune_right_pad|>",
        "unk_token": UNK,
        "model_max_length": 32768,
        "tokenizer_class": "PreTrainedTokenizerFast",
    }
    special_map = {"bos_token": "<|begin_of_text|>", "eos_token": "<|end_of_text|>",
                   "pad_token": "<|finetune_right_pad|>", "unk_token": UNK}
    return {"tokenizer.json": tok, "tokenizer_config.json": tok_cfg, "special_tokens_map.json": special_map}


# --------------------------------------------------------------------------- weights
def text_plan(cfg: dict):
    """Every decoder tensor the loader expects, with its released name, shape and dtype.

    Names are the released checkpoint's (model.safetensors.index.json); shapes / dtypes are what
    MuseSpark1xFp4Experts / MuseSparkNvFp4FusedMoEMethod.create_weights register and
    MuseSparkTextForCausalLM.load_weights consumes. The expert stacks are [E, ...] over all 32
    experts (EP1), which _copy_expert_stack copies whole.
    """
    H = cfg["hidden_size"]
    EH = cfg["moe_hidden_size"]
    I = cfg["moe_intermediate_size"]
    E = cfg["num_local_experts"]
    q = cfg["num_attention_heads"] * cfg["head_dim"]
    kv = cfg["num_key_value_heads"] * cfg["head_dim"]
    V = cfg["vocab_size"]
    p = "model.language_model"

    yield f"{p}.embed_tokens.weight", (V, H), torch.bfloat16, "embed"
    yield f"{p}.norm.weight", (H,), torch.bfloat16, "norm1"  # gain center 0 -> 1.0
    yield "lm_head.weight", (V, H), torch.bfloat16, "embed"

    for i in range(cfg["num_hidden_layers"]):
        L = f"{p}.layers.{i}"
        a = f"{L}.self_attn"
        for name, n in (("q_proj", q), ("k_proj", kv), ("v_proj", kv)):
            yield f"{a}.{name}.weight", (n, H), torch.bfloat16, "dense"
        yield f"{a}.gate_proj.weight", (q, H), torch.bfloat16, "dense"  # o-gate
        yield f"{a}.o_proj.weight", (H, q), torch.bfloat16, "dense"
        # Norms with zero_centered_gamma carry weight 0.0 for an effective gain 1.
        for name in ("input_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"):
            yield f"{L}.{name}.weight", (H,), torch.bfloat16, "zero"
        for name in ("post_attention_residual_gate", "post_feedforward_residual_gate"):
            yield f"{L}.{name}.gate", (H,), torch.bfloat16, "gate"
        m = f"{L}.mlp"
        yield f"{m}.gate.weight", (E, H), torch.float32, "router"
        yield f"{m}.gate.e_score_correction_bias", (E,), torch.float32, "zero"
        yield f"{m}.pre_expert_proj.weight", (EH, H), torch.bfloat16, "dense"
        yield f"{m}.post_expert_proj.weight", (H, EH), torch.bfloat16, "dense"
        yield f"{m}.pre_expert_norm.weight", (EH,), torch.bfloat16, "zero"
        yield f"{m}.experts.post_expert_norm.weight", (EH,), torch.bfloat16, "zero"
        x = f"{m}.experts"
        # modelopt serialized NVFP4: codes uint8 [E, N, K/2], one FP8 scale per 16 weights,
        # per-expert global + input scales.
        yield f"{x}.gate_up_proj", (E, 2 * I, EH // 2), torch.uint8, "codes"
        yield f"{x}.gate_up_proj_weight_scale", (E, 2 * I, EH // 16), torch.float8_e4m3fn, "one_fp8"
        yield f"{x}.gate_up_proj_weight_scale_2", (E, 2), torch.float32, "one"
        yield f"{x}.gate_up_proj_input_scale", (E, 2), torch.float32, "one"
        yield f"{x}.down_proj", (E, EH, I // 2), torch.uint8, "codes"
        yield f"{x}.down_proj_weight_scale", (E, EH, I // 16), torch.float8_e4m3fn, "one_fp8"
        yield f"{x}.down_proj_weight_scale_2", (E,), torch.float32, "one"
        yield f"{x}.down_proj_input_scale", (E,), torch.float32, "one"


def vision_plan(full: dict):
    """NaViT + adapter + projection, released names (BF16; loaded by muse_spark_omni.py:418-464)."""
    v = full["vision_config"]
    hid, inter = v["hidden_size"], v["intermediate_size"]
    patch_in = 3 * v["patch_size"] * v["patch_size"] * v["patch_temporal"]
    t = "model.vision_tower"
    bf = torch.bfloat16
    yield f"{t}.patch_embedder.patch_embedding.weight", (hid, patch_in), bf, "dense"
    yield f"{t}.patch_embedder.position_embedding_table.weight", (v["pos_emb_height"] * v["pos_emb_width"], hid), bf, "dense"
    for n in ("ln_pre", "ln_post"):
        yield f"{t}.{n}.weight", (hid,), bf, "norm1"
        yield f"{t}.{n}.bias", (hid,), bf, "zero"
    for i in range(v["num_hidden_layers"]):
        L = f"{t}.layers.{i}"
        for n in ("norm1", "norm2"):
            yield f"{L}.{n}.weight", (hid,), bf, "norm1"
            yield f"{L}.{n}.bias", (hid,), bf, "zero"
        for n in ("q_proj", "k_proj", "v_proj", "proj"):
            yield f"{L}.attn.{n}.weight", (hid, hid), bf, "dense"
            yield f"{L}.attn.{n}.bias", (hid,), bf, "zero"
        yield f"{L}.mlp.fc1.weight", (inter, hid), bf, "dense"
        yield f"{L}.mlp.fc1.bias", (inter,), bf, "zero"
        yield f"{L}.mlp.fc2.weight", (hid, inter), bf, "dense"
        yield f"{L}.mlp.fc2.bias", (hid,), bf, "zero"
    out, proj = full["out_hidden_size"], full["projector_hidden_size"]
    yield "model.vision_adapter.fc1.weight", (proj, out), bf, "dense"
    yield "model.vision_adapter.fc2.weight", (proj, proj), bf, "dense"
    yield "model.vision_projection.weight", (full["text_config"]["hidden_size"], proj), bf, "dense"


def audio_plan(full: dict):
    """The waveform encoder, released names (BF16; muse_spark_audio.py:87-127)."""
    a = full["audio_config"]
    bf = torch.bfloat16
    t = "model.audio_tower"
    stage_in = 1
    for i, (patch, hid, depth) in enumerate(zip(a["patch_sizes"], a["hidden_sizes"], a["depths"])):
        S = f"{t}.layers.{i}"
        yield f"{S}.patch_embedder.proj.weight", (hid, stage_in * patch), bf, "dense"
        yield f"{S}.patch_embedder.proj.bias", (hid,), bf, "zero"
        yield f"{S}.patch_embedder.norm.weight", (hid,), bf, "norm1"
        inter = int(hid * a["mlp_ratio"])
        for b in range(depth):
            B = f"{S}.conv_blocks.{b}"
            yield f"{B}.conv.weight", (hid, 1, a["conv_kernel_size"]), bf, "dense"  # depthwise Conv1d
            yield f"{B}.conv.bias", (hid,), bf, "zero"
            yield f"{B}.norm.weight", (hid,), bf, "norm1"
            yield f"{B}.mlp.fc1.weight", (inter, hid), bf, "dense"
            yield f"{B}.mlp.fc1.bias", (inter,), bf, "zero"
            yield f"{B}.mlp.fc2.weight", (hid, inter), bf, "dense"
            yield f"{B}.mlp.fc2.bias", (hid,), bf, "zero"
        stage_in = hid
    out = a["out_hidden_size"]
    yield f"{t}.norm.weight", (stage_in,), bf, "norm1"
    yield f"{t}.proj.weight", (out, stage_in), bf, "dense"
    yield f"{t}.proj.bias", (out,), bf, "zero"
    yield f"{t}.post_proj_norm.weight", (out,), bf, "norm1"


def model_plan(full: dict):
    yield from text_plan(full["text_config"])
    yield from vision_plan(full)
    yield from audio_plan(full)


# --------------------------------------------------------------------------- drafter (--draft)
# The released DFlash2 drafter (ref/RadixArk_...config.json), at one judge rank's attention / MLP
# shard (TP8: 64 -> 8 heads, 8 -> 1 kv heads, MLP 28672 -> 3584, as serving/rehearsal_2026-10-30/
# make_shard.py), one layer instead of 5, reading the tiny target's two layers. Its hidden size
# must stay the target's: it has no lm_head and uses the target's (srt/models/dflash.py:1280-1282).
DRAFT_DEVIATIONS = dict(
    num_attention_heads=8,
    num_key_value_heads=1,
    intermediate_size=3584,
    num_hidden_layers=1,
    layer_types=["sliding_attention"],
    max_window_layers=1,
)


def draft_config(full: dict) -> dict:
    text = full["text_config"]
    d = load_ref("RadixArk_Muse-Spark-Open-DFlash2_config.json")
    d.update(copy.deepcopy(DRAFT_DEVIATIONS))
    d.update(
        bos_token_id=text["bos_token_id"],
        eos_token_id=[tiny_id(e) for e in d["eos_token_id"]],
        pad_token_id=text["pad_token_id"],
        vocab_size=text["vocab_size"],
        draft_vocab_size=text["vocab_size"],
        max_position_embeddings=text["max_position_embeddings"],
        num_target_layers=text["num_hidden_layers"],
    )
    d["dflash_config"]["target_layer_ids"] = list(range(text["num_hidden_layers"]))
    d["dflash_config"]["mask_token_id"] = tiny_id(d["dflash_config"]["mask_token_id"])
    if d["hidden_size"] != text["hidden_size"]:
        raise SystemExit("the drafter's hidden size must be the target's")
    return d


def draft_plan(d: dict):
    """Released tensor names (ref/..._safetensors_header.json), tiny shapes, all BF16."""
    H, hd = d["hidden_size"], d["head_dim"]
    q, kv, I = d["num_attention_heads"] * hd, d["num_key_value_heads"] * hd, d["intermediate_size"]
    V, r = d["vocab_size"], d["dflash_config"]["selector_rank"]
    k = len(d["dflash_config"]["target_layer_ids"])
    bf = torch.bfloat16
    yield "candidate_selector.hidden_projection.weight", (r, H), bf, "dense"
    yield "candidate_selector.predecessor_codebook", (V, r), bf, "dense"
    yield "candidate_selector.successor_codebook", (V, r), bf, "dense"
    yield "fc.weight", (H, k * H), bf, "dense"
    yield "hidden_norm.weight", (H,), bf, "norm1"
    yield "norm.weight", (H,), bf, "norm1"
    groups = H // d["dflash_config"]["conv_group_size"]
    taps = d["dflash_config"]["conv_kernel_size"]
    for i in range(d["num_hidden_layers"]):
        L = f"layers.{i}"
        for c in ("attention_conv", "mlp_conv"):
            yield f"{L}.{c}.base_kernel", (2, taps, H), bf, "dense"
            yield f"{L}.{c}.kernel_projection.weight", (2 * taps * groups, H), bf, "dense"
        yield f"{L}.input_layernorm.weight", (H,), bf, "norm1"
        yield f"{L}.post_attention_layernorm.weight", (H,), bf, "norm1"
        yield f"{L}.mlp.gate_proj.weight", (I, H), bf, "dense"
        yield f"{L}.mlp.up_proj.weight", (I, H), bf, "dense"
        yield f"{L}.mlp.down_proj.weight", (H, I), bf, "dense"
        yield f"{L}.self_attn.q_proj.weight", (q, H), bf, "dense"
        yield f"{L}.self_attn.k_proj.weight", (kv, H), bf, "dense"
        yield f"{L}.self_attn.v_proj.weight", (kv, H), bf, "dense"
        yield f"{L}.self_attn.o_proj.weight", (H, q), bf, "dense"
        yield f"{L}.self_attn.q_norm.weight", (hd,), bf, "norm1"
        yield f"{L}.self_attn.k_norm.weight", (hd,), bf, "norm1"


def check_draft_names(d: dict) -> None:
    """The drafter's names are the released ones for its layer count."""
    hdr = load_ref("RadixArk_Muse-Spark-Open-DFlash2_safetensors_header.json")
    hdr.pop("__metadata__", None)
    released = {n for n in hdr if not n.startswith("layers.") or int(n.split(".")[1]) < d["num_hidden_layers"]}
    ours = {n for n, _, _, _ in draft_plan(d)}
    if ours != released:
        raise SystemExit(f"drafter names differ from the release: {sorted(ours ^ released)}")


# --------------------------------------------------------------------------- values
def _gen(kind: str, shape, seed: int, dtype: torch.dtype):
    g = torch.Generator(device="cpu").manual_seed(seed)

    def gen():
        if kind in ("embed", "dense"):
            return (torch.randn(shape, generator=g, dtype=torch.float32) * 0.02).to(dtype)
        if kind == "router":
            return torch.randn(shape, generator=g, dtype=torch.float32) * 0.02
        if kind == "norm1":
            return torch.ones(shape, dtype=dtype)
        if kind == "zero":
            return torch.zeros(shape, dtype=dtype)
        if kind == "gate":  # sigmoid(3.0/0.3) ~ 1: a near-identity residual gate
            return torch.full(shape, 3.0, dtype=dtype)
        if kind == "one":
            return torch.ones(shape, dtype=torch.float32)
        if kind == "one_fp8":
            return torch.ones(shape, dtype=torch.float32).to(torch.float8_e4m3fn)
        if kind == "codes":  # every byte is two valid E2M1 codes
            t = torch.empty(shape, dtype=torch.uint8)
            step = 1 << 24
            flat = t.view(-1)
            for s in range(0, flat.numel(), step):
                flat[s : s + step].random_(0, 256, generator=g)
            return t
        raise AssertionError(kind)

    return gen


def _write_json(path: str, obj) -> None:
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2)
        fh.write("\n")


def _write_weights(path: str, entries, seed: int) -> int:
    names = [e[0] for e in entries]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        raise SystemExit(f"duplicate tensor names in the plan: {dupes}")
    w = Writer()
    for i, (name, shape, dtype, kind) in enumerate(entries):
        w.add(name, shape, dtype, _gen(kind, shape, seed + i, dtype))
    t0 = time.time()
    w.save(path)
    print(f"wrote    {path}: {len(entries)} tensors, {w.total_bytes / 2**30:.2f} GiB in {time.time() - t0:.0f}s")
    return w.total_bytes


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="output directory (must be empty or absent)")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--draft", action="store_true", help="also write draft/, a tiny DFlash2 drafter")
    ap.add_argument("--dry-run", action="store_true", help="print the plan only")
    args = ap.parse_args(argv)

    full = full_config()
    entries = list(model_plan(full))
    d = draft_config(full) if args.draft else None
    if d is not None:
        check_draft_names(d)
    print(f"tensors  {len(entries)}")
    if args.dry_run:
        for name, shape, dtype, kind in entries + (list(draft_plan(d)) if d else []):
            print(f"  {name:72s} {str(tuple(shape)):24s} {str(dtype).replace('torch.', ''):14s} {kind}")
        return 0

    if os.path.exists(args.out) and os.listdir(args.out):
        raise SystemExit(f"{args.out} is not empty: build fresh")
    os.makedirs(args.out, exist_ok=True)
    _write_json(os.path.join(args.out, "config.json"), full)
    _write_json(os.path.join(args.out, "hf_quant_config.json"), quant_config())
    _write_json(os.path.join(args.out, "generation_config.json"), generation_config(full["text_config"]))
    shutil.copyfile(ref_path(f"{REAL_REPO}_processor_config.json"), os.path.join(args.out, "processor_config.json"))
    for name, obj in tokenizer_files(full["text_config"]["vocab_size"]).items():
        _write_json(os.path.join(args.out, name), obj)
    _write_weights(os.path.join(args.out, "model.safetensors"), entries, args.seed)
    if d is not None:
        os.makedirs(os.path.join(args.out, "draft"))
        _write_json(os.path.join(args.out, "draft", "config.json"), d)
        _write_weights(os.path.join(args.out, "draft", "model.safetensors"), list(draft_plan(d)), args.seed + 100000)
    return 0


if __name__ == "__main__":
    sys.exit(main())
