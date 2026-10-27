#!/usr/bin/env python3
"""Build a tiny 2-layer Muse Spark Open checkpoint that SGLang loads unchanged.

    python serving/tools/tiny_muse/make_tiny.py --out /path/to/tiny-muse

Writes, in the released checkpoint's own format:

    config.json            the text config (real per-layer dims, 2 layers)
    hf_quant_config.json   the modelopt NVFP4 block (as meta-models ships it)
    generation_config.json
    model.safetensors      random weights, real tensor names/shapes/dtypes
    draft_config.json      a candidate tiny DFlash2 drafter config (untested)

The point is that nothing in the loader changes: the Marlin branch of
``MuseSparkNvFp4FusedMoEMethod._process_weights_for_marlin`` and the model's
``load_weights`` run on these tensors exactly as they run on the 816B release.
Only the counts are small (see DEVIATIONS in README.md and PROVENANCE.md here).

Sizes: ~3.2 GB on disk, peak host RAM ~1 GB (one tensor at a time, no
safetensors dependency: see st_io.py).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from st_io import Writer  # noqa: E402

# --------------------------------------------------------------------------- config
# Real per-layer dims, from meta-models/Muse-Spark-Open-816B-A42B-NVFP4 config.json
# (text_config) and sglang/srt/configs/muse_spark.py defaults. Only the values in
# DEVIATIONS below differ from the release.
REAL = dict(
    attention_bias=False,
    attention_dropout=0.0,
    final_logit_softcapping=20.0,
    head_dim=64,
    hidden_act="silu",
    hidden_size=8192,
    intermediate_size=16384,
    moe_hidden_size=4096,
    moe_intermediate_size=4096,
    num_attention_heads=128,
    num_experts_per_tok=8,
    num_key_value_heads=16,
    output_multiplier=0.17677669529663687,
    post_norm_eps=1e-08,
    qk_scale_factor=5.4730064863875,
    residual_gate_temperature=0.3,
    rms_norm_eps=1e-05,
    routed_scaling_factor=1.0,
    sliding_window=2048,
    tie_word_embeddings=False,
    use_cache=True,
    vocab_size=202048,
    max_position_embeddings=1048576,
    rope_parameters={"rope_theta": 500000.0, "rope_type": "default"},
)

# What this build changes, and why (also in README.md; every value is deliberate).
DEVIATIONS = dict(
    num_hidden_layers=2,          # was 62; one sliding + one full layer
    num_local_experts=32,         # was 256 (32 per GPU under EP8) -> EP1 keeps 32 local
    vocab_size=8192,              # was 202048; embed+lm_head would be 6.6 GB at 202048
    max_position_embeddings=32768,  # was 1048576; bounds the RoPE tables and the KV pool
    bos_token_id=1,
    eos_token_id=2,
    pad_token_id=0,
)

LAYER_TYPES = ["sliding_attention", "full_attention"]
LAYER_ROPE_THETA = [500000.0, 0.0]   # 0.0 = no RoPE on full layers, as in the release
MLP_LAYER_TYPES = ["sparse", "sparse"]

# hf_quant_config.json: the release excludes layers.0./layers.61. (BF16 experts),
# self_attn and lm_head. We keep self_attn + lm_head BF16 and quantize both layers'
# experts: with 2 layers the release's layer-0 exclusion would leave a single
# quantized layer, and a BF16 expert stack at hidden 4096 is 5.4 GB here.
EXCLUDE_MODULES = ["self_attn", "lm_head"]


def text_config() -> dict:
    cfg = dict(REAL)
    cfg.update({k: v for k, v in DEVIATIONS.items() if k not in ("bos_token_id", "eos_token_id", "pad_token_id")})
    cfg.update(
        architectures=["MuseSpark1xForCausalLM"],
        model_type="muse_spark_text",  # registered in srt/configs/muse_spark.py
        bos_token_id=DEVIATIONS["bos_token_id"],
        eos_token_id=DEVIATIONS["eos_token_id"],
        pad_token_id=DEVIATIONS["pad_token_id"],
        dtype="bfloat16",
        initializer_range=0.02,
        layer_types=LAYER_TYPES,
        # SGLang's get_hybrid_layer_ids (configs/model_config.py) only maps layer_types for MuseSparkForConditionalGeneration;
        # the text-only MuseSpark1xForCausalLM falls through to its generic hybrid_layer_pattern fallback (1 = SWA, 0 = full).
        hybrid_layer_pattern=[1 if t == "sliding_attention" else 0 for t in LAYER_TYPES],
        layer_rope_theta=LAYER_ROPE_THETA,
        mlp_layer_types=MLP_LAYER_TYPES,
        num_shared_experts=0,
        transformers_version="5.18.0.dev0",
    )
    return cfg


def quant_config() -> dict:
    return {
        "quant_method": "modelopt",
        "quantization": {
            "quant_algo": "NVFP4",
            "group_size": 16,
            "kv_cache_quant_algo": None,
            "exclude_modules": list(EXCLUDE_MODULES),
        },
    }


def draft_config(target: dict) -> dict:
    """A candidate tiny DFlash2 drafter: plumbing only, not a performance model."""
    return {
        "architectures": ["DFlash2DraftModel"],
        "attention_bias": False,
        "attention_dropout": 0,
        "bos_token_id": target["bos_token_id"],
        "dflash_config": {
            "attention_mode": "gqa",
            "block_size": 8,
            "conv_group_size": 16,
            "conv_kernel_size": 2,
            "final_logit_softcapping": 20,
            "mask_token_id": target["eos_token_id"] + 1,
            "output_multiplier": target["output_multiplier"],
            "selector_rank": 256,
            "selector_top_k": 16,
            "target_layer_ids": [0, 1],
        },
        "draft_vocab_size": target["vocab_size"],
        "dtype": "bfloat16",
        "eos_token_id": [target["eos_token_id"]],
        "head_dim": 64,
        "hidden_act": "silu",
        "hidden_size": 1024,
        "initializer_range": 0.02,
        "intermediate_size": 4096,
        "is_causal": False,
        "layer_types": ["sliding_attention", "sliding_attention"],
        "max_position_embeddings": target["max_position_embeddings"],
        "max_window_layers": 2,
        "model_type": "qwen3",
        "num_attention_heads": 16,
        "num_hidden_layers": 2,
        "num_key_value_heads": 4,
        "num_target_layers": target["num_hidden_layers"],
        "pad_token_id": target["pad_token_id"],
        "rms_norm_eps": 1e-05,
        "rope_parameters": {"rope_theta": 500000, "rope_type": "default"},
        "rope_theta": 500000,
        "sliding_window": target["sliding_window"],
        "tie_word_embeddings": False,
        "use_cache": True,
        "use_sliding_window": True,
        "vocab_size": target["vocab_size"],
    }


# --------------------------------------------------------------------------- weights
def _plan(cfg: dict):
    """Every tensor the loader expects, with its real shape and dtype.

    Shapes/dtypes are the ones ``MuseSpark1xFp4Experts.create_weights`` registers
    and ``MuseSpark1xForCausalLM.load_weights`` consumes; the expert stacks are
    [E, ...] over all 32 experts (EP1), which ``_copy_expert_stack`` copies whole.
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
        yield f"{a}.gate_proj.weight", (q, H), torch.bfloat16, "dense"   # o-gate
        yield f"{a}.o_proj.weight", (H, q), torch.bfloat16, "dense"
        # Norms with zero_centered_gamma carry weight 0.0 for an effective gain 1.
        for name in ("input_layernorm", "pre_feedforward_layernorm",
                     "post_feedforward_layernorm"):
            yield f"{L}.{name}.weight", (H,), torch.bfloat16, "zero"
        for name in ("post_attention_residual_gate", "post_feedforward_residual_gate"):
            yield f"{L}.{name}.gate", (H,), torch.bfloat16, "gate"
        m = f"{L}.mlp"
        yield f"{m}.gate.weight", (E, H), torch.float32, "router"
        yield f"{m}.gate.e_score_correction_bias", (E,), torch.float32, "zero"
        yield f"{m}.pre_expert_proj.weight", (EH, H), torch.bfloat16, "dense"
        yield f"{m}.post_expert_proj.weight", (H, EH), torch.bfloat16, "dense"
        yield f"{m}.pre_expert_norm.weight", (EH,), torch.bfloat16, "zero"
        # the real checkpoint (and SGLang muse_spark.py:645) puts this norm under .experts
        yield f"{m}.experts.post_expert_norm.weight", (EH,), torch.bfloat16, "zero"
        x = f"{m}.experts"
        # modelopt serialized NVFP4: codes uint8 [E, N, K/2], one FP8 scale per 16
        # weights, per-expert global + input scales.
        yield f"{x}.gate_up_proj", (E, 2 * I, EH // 2), torch.uint8, "codes"
        yield f"{x}.gate_up_proj_weight_scale", (E, 2 * I, EH // 16), torch.float8_e4m3fn, "one_fp8"
        yield f"{x}.gate_up_proj_weight_scale_2", (E, 2), torch.float32, "one"
        yield f"{x}.gate_up_proj_input_scale", (E, 2), torch.float32, "one"
        yield f"{x}.down_proj", (E, EH, I // 2), torch.uint8, "codes"
        yield f"{x}.down_proj_weight_scale", (E, EH, I // 16), torch.float8_e4m3fn, "one_fp8"
        yield f"{x}.down_proj_weight_scale_2", (E,), torch.float32, "one"
        yield f"{x}.down_proj_input_scale", (E,), torch.float32, "one"


def _gen(kind: str, shape, seed: int, dtype: torch.dtype):
    g = torch.Generator(device="cpu").manual_seed(seed)
    n = 1
    for d in shape:
        n *= d

    def gen():
        if kind == "embed":
            return (torch.randn(shape, generator=g, dtype=torch.float32) * 0.02).to(dtype)
        if kind == "dense":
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

    return gen, n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--dry-run", action="store_true", help="print the plan only")
    args = ap.parse_args(argv)

    cfg = text_config()
    os.makedirs(args.out, exist_ok=True)

    entries = list(_plan(cfg))
    names = [e[0] for e in entries]
    dupes = {n for n in names if names.count(n) > 1}
    if dupes:
        raise SystemExit(f"duplicate tensor names in the plan: {sorted(dupes)}")

    w = Writer()
    for i, (name, shape, dtype, kind) in enumerate(entries):
        gen, n = _gen(kind, shape, args.seed + i, dtype)
        w.add(name, shape, dtype, gen)

    total = w.total_bytes
    print(f"tensors  {len(entries)}")
    print(f"bytes    {total/2**30:.2f} GiB")
    if args.dry_run:
        for name, shape, dtype, kind in entries:
            print(f"  {name:70s} {str(tuple(shape)):22s} {str(dtype).replace('torch.',''):12s} {kind}")
        return 0

    with open(os.path.join(args.out, "config.json"), "w") as fh:
        json.dump(cfg, fh, indent=2)
        fh.write("\n")
    with open(os.path.join(args.out, "hf_quant_config.json"), "w") as fh:
        json.dump(quant_config(), fh, indent=2)
        fh.write("\n")
    with open(os.path.join(args.out, "generation_config.json"), "w") as fh:
        json.dump(
            {
                "bos_token_id": cfg["bos_token_id"],
                "eos_token_id": [cfg["eos_token_id"]],
                "pad_token_id": cfg["pad_token_id"],
                "max_length": cfg["max_position_embeddings"],
                "do_sample": True,
                "temperature": 1.0,
                "top_p": 1,
                "top_k": 64,
            },
            fh,
            indent=2,
        )
        fh.write("\n")
    with open(os.path.join(args.out, "draft_config.json"), "w") as fh:
        json.dump(draft_config(cfg), fh, indent=2)
        fh.write("\n")

    t0 = time.time()
    w.save(os.path.join(args.out, "model.safetensors"))
    print(f"wrote    {os.path.join(args.out, 'model.safetensors')} "
          f"in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
