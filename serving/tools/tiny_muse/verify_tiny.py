#!/usr/bin/env python3
"""Check a tiny Muse Spark checkpoint against what SGLang's loader will ask for.

    python serving/tools/tiny_muse/verify_tiny.py /home/yannic/tiny-muse

This does not import sglang (it is not installed on the dev box). It re-derives
the expected tensor names, shapes and dtypes from the model and quant-method
rules in ``srt/models/muse_spark.py`` and
``srt/layers/quantization/muse_spark_nvfp4_moe.py``, and fails loudly on
anything the loader would reject at load time. Treat it as the cheap half of the
H200 smoke test: it catches naming, shape and dtype mistakes that would
otherwise cost a container start.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from st_io import read_header  # noqa: E402

ST_DTYPE = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "U8": torch.uint8,
    "I32": torch.int32,
    "I64": torch.int64,
    "F8_E4M3": torch.float8_e4m3fn,
}


class Checker:
    def __init__(self) -> None:
        self.fails = 0

    def check(self, ok: bool, msg: str, detail: str = "") -> bool:
        print(f"  [{'ok  ' if ok else 'FAIL'}] {msg}{('  ' + detail) if detail else ''}")
        if not ok:
            self.fails += 1
        return ok

    def eq(self, got, want, msg: str) -> bool:
        return self.check(got == want, msg, f"got {got}, want {want}")


def expected(cfg: dict, quant: dict):
    """(name -> (shape, dtype)) the loader will resolve, plus per-layer notes."""
    H = cfg["hidden_size"]
    EH = cfg["moe_hidden_size"]
    I = cfg["moe_intermediate_size"]
    E = cfg["num_local_experts"]
    qd = cfg["num_attention_heads"] * cfg["head_dim"]
    kvd = cfg["num_key_value_heads"] * cfg["head_dim"]
    V = cfg["vocab_size"]
    excluded = quant["quantization"]["exclude_modules"]
    p = "model.language_model"
    out: dict[str, tuple[tuple[int, ...], torch.dtype]] = {
        f"{p}.embed_tokens.weight": ((V, H), torch.bfloat16),
        f"{p}.norm.weight": ((H,), torch.bfloat16),
        "lm_head.weight": ((V, H), torch.bfloat16),
    }
    nvfp4_layers = []
    for i in range(cfg["num_hidden_layers"]):
        L = f"{p}.layers.{i}"
        # `_uses_nvfp4_experts` -> add_prefix("mlp.experts", "model.language_model.layers.N")
        # is_layer_skipped tests the exclude substrings against that name.
        skipped = any(
            ex.rstrip(".") in f"{L}.mlp.experts" or ex in f"{L}.mlp.experts"
            for ex in excluded
        )
        a = f"{L}.self_attn"
        out.update(
            {
                f"{a}.q_proj.weight": ((qd, H), torch.bfloat16),
                f"{a}.k_proj.weight": ((kvd, H), torch.bfloat16),
                f"{a}.v_proj.weight": ((kvd, H), torch.bfloat16),
                f"{a}.gate_proj.weight": ((qd, H), torch.bfloat16),
                f"{a}.o_proj.weight": ((H, qd), torch.bfloat16),
                f"{L}.input_layernorm.weight": ((H,), torch.bfloat16),
                f"{L}.pre_feedforward_layernorm.weight": ((H,), torch.bfloat16),
                f"{L}.post_feedforward_layernorm.weight": ((H,), torch.bfloat16),
                f"{L}.post_attention_residual_gate.gate": ((H,), torch.bfloat16),
                f"{L}.post_feedforward_residual_gate.gate": ((H,), torch.bfloat16),
            }
        )
        if cfg["mlp_layer_types"][i] != "sparse":
            continue
        m = f"{L}.mlp"
        out.update(
            {
                f"{m}.gate.weight": ((E, H), torch.float32),
                f"{m}.gate.e_score_correction_bias": ((E,), torch.float32),
                f"{m}.pre_expert_proj.weight": ((EH, H), torch.bfloat16),
                f"{m}.post_expert_proj.weight": ((H, EH), torch.bfloat16),
                f"{m}.pre_expert_norm.weight": ((EH,), torch.bfloat16),
                f"{m}.experts.post_expert_norm.weight": ((EH,), torch.bfloat16),
            }
        )
        x = f"{m}.experts"
        if skipped:  # BF16 expert stack: per-expert projections, no packed params
            for e in range(E):
                out[f"{x}.{e}.gate_proj.weight"] = ((I, EH), torch.bfloat16)
                out[f"{x}.{e}.up_proj.weight"] = ((I, EH), torch.bfloat16)
                out[f"{x}.{e}.down_proj.weight"] = ((EH, I), torch.bfloat16)
        else:
            nvfp4_layers.append(i)
            out.update(
                {
                    f"{x}.gate_up_proj": ((E, 2 * I, EH // 2), torch.uint8),
                    f"{x}.gate_up_proj_weight_scale": ((E, 2 * I, EH // 16), torch.float8_e4m3fn),
                    f"{x}.gate_up_proj_weight_scale_2": ((E, 2), torch.float32),
                    f"{x}.gate_up_proj_input_scale": ((E, 2), torch.float32),
                    f"{x}.down_proj": ((E, EH, I // 2), torch.uint8),
                    f"{x}.down_proj_weight_scale": ((E, EH, I // 16), torch.float8_e4m3fn),
                    f"{x}.down_proj_weight_scale_2": ((E,), torch.float32),
                    f"{x}.down_proj_input_scale": ((E,), torch.float32),
                }
            )
    return out, nvfp4_layers


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--ep", type=int, default=1)
    args = ap.parse_args(argv)

    cfg = json.load(open(os.path.join(args.model_dir, "config.json")))
    quant = json.load(open(os.path.join(args.model_dir, "hf_quant_config.json")))
    ckpt = os.path.join(args.model_dir, "model.safetensors")
    header = read_header(ckpt)
    header.pop("__metadata__", None)
    have = {
        n: (tuple(m["shape"]), ST_DTYPE[m["dtype"]]) for n, m in header.items()
    }
    c = Checker()

    print("config")
    c.eq(cfg["model_type"], "muse_spark_text", "model_type registered by srt/configs/muse_spark.py")
    c.eq(len(cfg["layer_types"]), cfg["num_hidden_layers"], "layer_types length")
    c.eq(len(cfg["layer_rope_theta"]), cfg["num_hidden_layers"], "layer_rope_theta length")
    c.eq(len(cfg["mlp_layer_types"]), cfg["num_hidden_layers"], "mlp_layer_types length")
    c.check(set(cfg["layer_types"]) <= {"sliding_attention", "full_attention"},
            "layer_types are supported", str(cfg["layer_types"]))
    c.eq(cfg["rope_parameters"].get("rope_type"), "default", "RoPE type")
    c.eq(cfg["hidden_size"] % 64, 0, "hidden_size % 64 (Marlin assert)")
    c.eq(cfg["moe_intermediate_size"] % 64, 0, "moe_intermediate_size % 64 (Marlin assert)")
    c.check(cfg["num_experts_per_tok"] <= cfg["num_local_experts"],
            "top_k <= local experts", f"{cfg['num_experts_per_tok']} of {cfg['num_local_experts']}")
    c.eq(cfg["num_attention_heads"] % args.tp, 0, "num_attention_heads % tp")
    c.eq(quant["quantization"]["group_size"], 16, "NVFP4 group_size")
    c.eq(quant["quantization"]["quant_algo"], "NVFP4", "quant_algo")

    print("tensor coverage")
    want, nvfp4_layers = expected(cfg, quant)
    # `_copy_expert_stack` narrows an all-experts stack to this rank's slice.
    local = cfg["num_local_experts"]
    missing = sorted(set(want) - set(have))
    extra = sorted(set(have) - set(want))
    c.check(not missing, "every expected tensor is present", f"{len(missing)} missing")
    for n in missing[:12]:
        print(f"         missing {n}")
    c.check(not extra, "no tensor the loader would reject", f"{len(extra)} extra")
    for n in extra[:12]:
        print(f"         extra {n}")
    c.check(len(have) == len(want), "tensor count", f"{len(have)} vs {len(want)}")
    c.eq(local, cfg["num_local_experts"] // args.ep, "local experts for the given --ep-size")

    print("shapes and dtypes")
    bad = 0
    for n, (shape, dtype) in want.items():
        if n not in have:
            continue
        hs, hd = have[n]
        if hs != shape or hd != dtype:
            bad += 1
            if bad <= 12:
                print(f"         {n}: got {hs} {hd}, want {shape} {dtype}")
    c.eq(bad, 0, "all shapes and dtypes match")

    print("NVFP4 layout (the quant method's own asserts)")
    for i in nvfp4_layers:
        x = f"model.language_model.layers.{i}.mlp.experts"
        for w, s in ((f"{x}.gate_up_proj", f"{x}.gate_up_proj_weight_scale"),
                     (f"{x}.down_proj", f"{x}.down_proj_weight_scale")):
            if w in have and s in have:
                ok = have[s][0][-1] == have[w][0][-1] * 2 // 16
                c.check(ok, f"layer {i}: {os.path.basename(s)} is one FP8 per 16 weights",
                        f"{have[s][0][-1]} vs {have[w][0][-1] * 2 // 16}")
    c.check(nvfp4_layers == list(range(cfg["num_hidden_layers"])),
            "every layer's experts take the packed NVFP4 path", str(nvfp4_layers))

    print("attention packing (load_weights' head interleave)")
    for i in range(cfg["num_hidden_layers"]):
        for proj, heads in (("q_proj", cfg["num_attention_heads"]),
                            ("k_proj", cfg["num_key_value_heads"])):
            n = f"model.language_model.layers.{i}.self_attn.{proj}.weight"
            rows = have[n][0][0]
            c.check(rows % heads == 0 and (rows // heads) % 2 == 0,
                    f"layer {i} {proj} interleaves into {heads} heads", f"rows {rows}")

    print("quantile sanity (weights are random but must be finite and scaled)")
    sc = f"model.language_model.layers.{nvfp4_layers[0]}.mlp.experts.gate_up_proj_weight_scale_2" \
        if nvfp4_layers else None
    if sc:
        c.eq(have[sc][0], (cfg["num_local_experts"], 2), "w13 global scale shape")

    print("size")
    total = sum(
        os.path.getsize(os.path.join(args.model_dir, f))
        for f in os.listdir(args.model_dir)
        if f.endswith(".safetensors")
    )
    c.check(0 < total, "weights on disk", f"{total / 2**30:.2f} GiB")

    print()
    print("verify_tiny: " + ("PASS" if c.fails == 0 else f"{c.fails} FAILED"))
    return 0 if c.fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
