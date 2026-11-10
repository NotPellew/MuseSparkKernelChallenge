#!/usr/bin/env python3
"""Check a tiny Muse Spark checkpoint against what SGLang 297e54fd's loader and processor will ask for.

    python3 -I serving/tools/tiny_muse_297e54fd/verify_tiny.py /path/to/tiny-muse

It does not import sglang or make_tiny. It re-derives the expected tensor names, shapes and dtypes
from the written config.json and from the rules of 297e54fd (file:line in the messages and in
PROVENANCE.md section 4), and fails on anything the loader, the processor or the M0e patch's
admission shape check would reject. The loaders do not report missing tensors (muse_spark.py:1523-1617,
muse_spark_omni.py:418-471 and dflash.py:886+ only reject unknown ones), so the coverage check here is
the only place a missing tensor shows up before a server serves uninitialized memory.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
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
BF16, F32, U8, FP8 = torch.bfloat16, torch.float32, torch.uint8, torch.float8_e4m3fn

# The M0e patch's kernel contract per EP rank (layers/moe/muse_spark_wgs/runner.py:9-11, packing.py:17;
# admission.py _check_shapes): (local experts, hidden, inter, top_k).
PATCH_RANK_SHAPE = (32, 4096, 4096, 8)
# Names the processor resolves at startup (multimodal/processors/muse_spark_omni.py:707-720).
PROCESSOR_REQUIRED = ["<|image_start|>", "<|image_end|>", "<|patch|>", "<|vid_start|>", "<|vid_end|>",
                      "<|vid_frame_separator|>", "<|video|>", "<|audio|>"]
PROCESSOR_OPTIONAL = ["<|soft_audio_start|>", "<|soft_audio_end|>"]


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


def module_path_match(ignored: str, prefix: str) -> bool:
    """layers/quantization/utils.py:48-60, same rule."""
    ignored, prefix = ignored.rstrip("."), prefix.rstrip(".")
    return ignored == prefix or prefix.startswith(ignored + ".") or ("." + ignored + ".") in ("." + prefix + ".")


def experts_skipped(prefix: str, ignored: list) -> bool:
    """is_layer_skipped for an experts prefix (layers/quantization/utils.py:106-122)."""
    hit = any(module_path_match(i, prefix) for i in ignored)
    return hit or any(prefix in i for i in ignored if "experts" in i)


def flat_exclude_list(q: dict) -> list:
    """ModelOptFp4Config.from_config, flat format (modelopt_quant.py:1653-1656)."""
    return q.get("ignore", q.get("modules_to_not_convert", q.get("exclude_modules", [])))


def expected_text(t: dict, ignored: list):
    H, EH, I, E = t["hidden_size"], t["moe_hidden_size"], t["moe_intermediate_size"], t["num_local_experts"]
    qd, kvd, V = t["num_attention_heads"] * t["head_dim"], t["num_key_value_heads"] * t["head_dim"], t["vocab_size"]
    p = "model.language_model"
    out = {f"{p}.embed_tokens.weight": ((V, H), BF16), f"{p}.norm.weight": ((H,), BF16)}
    if not t.get("tie_word_embeddings", False):
        out["lm_head.weight"] = ((V, H), BF16)
    nvfp4 = []
    for i in range(t["num_hidden_layers"]):
        L = f"{p}.layers.{i}"
        a = f"{L}.self_attn"
        out.update({
            f"{a}.q_proj.weight": ((qd, H), BF16), f"{a}.k_proj.weight": ((kvd, H), BF16),
            f"{a}.v_proj.weight": ((kvd, H), BF16), f"{a}.gate_proj.weight": ((qd, H), BF16),
            f"{a}.o_proj.weight": ((H, qd), BF16),
            f"{L}.input_layernorm.weight": ((H,), BF16), f"{L}.pre_feedforward_layernorm.weight": ((H,), BF16),
            f"{L}.post_feedforward_layernorm.weight": ((H,), BF16),
            f"{L}.post_attention_residual_gate.gate": ((H,), BF16),
            f"{L}.post_feedforward_residual_gate.gate": ((H,), BF16),
        })
        if t["mlp_layer_types"][i] != "sparse":
            continue
        m = f"{L}.mlp"
        out.update({
            f"{m}.gate.weight": ((E, H), F32), f"{m}.gate.e_score_correction_bias": ((E,), F32),
            f"{m}.pre_expert_proj.weight": ((EH, H), BF16), f"{m}.post_expert_proj.weight": ((H, EH), BF16),
            f"{m}.pre_expert_norm.weight": ((EH,), BF16), f"{m}.experts.post_expert_norm.weight": ((EH,), BF16),
        })
        x = f"{m}.experts"
        if experts_skipped(x, ignored):  # BF16 stacked experts (released layers 0 and 61)
            out[f"{x}.gate_up_proj"] = ((E, 2 * I, EH), BF16)
            out[f"{x}.down_proj"] = ((E, EH, I), BF16)
            continue
        nvfp4.append(i)
        out.update({
            f"{x}.gate_up_proj": ((E, 2 * I, EH // 2), U8),
            f"{x}.gate_up_proj_weight_scale": ((E, 2 * I, EH // 16), FP8),
            f"{x}.gate_up_proj_weight_scale_2": ((E, 2), F32),
            f"{x}.gate_up_proj_input_scale": ((E, 2), F32),
            f"{x}.down_proj": ((E, EH, I // 2), U8),
            f"{x}.down_proj_weight_scale": ((E, EH, I // 16), FP8),
            f"{x}.down_proj_weight_scale_2": ((E,), F32),
            f"{x}.down_proj_input_scale": ((E,), F32),
        })
    return out, nvfp4


def expected_towers(cfg: dict):
    v, a = cfg["vision_config"], cfg["audio_config"]
    hid, inter = v["hidden_size"], v["intermediate_size"]
    t = "model.vision_tower"
    out = {
        f"{t}.patch_embedder.patch_embedding.weight": ((hid, 3 * v["patch_size"] ** 2 * v["patch_temporal"]), BF16),
        f"{t}.patch_embedder.position_embedding_table.weight": ((v["pos_emb_height"] * v["pos_emb_width"], hid), BF16),
    }
    for n in ("ln_pre", "ln_post"):
        out[f"{t}.{n}.weight"] = ((hid,), BF16)
        out[f"{t}.{n}.bias"] = ((hid,), BF16)
    for i in range(v["num_hidden_layers"]):
        L = f"{t}.layers.{i}"
        for n in ("norm1", "norm2"):
            out[f"{L}.{n}.weight"] = ((hid,), BF16)
            out[f"{L}.{n}.bias"] = ((hid,), BF16)
        for n in ("q_proj", "k_proj", "v_proj", "proj"):
            out[f"{L}.attn.{n}.weight"] = ((hid, hid), BF16)
            out[f"{L}.attn.{n}.bias"] = ((hid,), BF16)
        out.update({f"{L}.mlp.fc1.weight": ((inter, hid), BF16), f"{L}.mlp.fc1.bias": ((inter,), BF16),
                    f"{L}.mlp.fc2.weight": ((hid, inter), BF16), f"{L}.mlp.fc2.bias": ((hid,), BF16)})
    po, ph = cfg["out_hidden_size"], cfg["projector_hidden_size"]
    out.update({"model.vision_adapter.fc1.weight": ((ph, po), BF16), "model.vision_adapter.fc2.weight": ((ph, ph), BF16),
                "model.vision_projection.weight": ((cfg["text_config"]["hidden_size"], ph), BF16)})
    s_in = 1
    for i, (patch, h, depth) in enumerate(zip(a["patch_sizes"], a["hidden_sizes"], a["depths"])):
        S = f"model.audio_tower.layers.{i}"
        out.update({f"{S}.patch_embedder.proj.weight": ((h, s_in * patch), BF16),
                    f"{S}.patch_embedder.proj.bias": ((h,), BF16), f"{S}.patch_embedder.norm.weight": ((h,), BF16)})
        m = int(h * a["mlp_ratio"])
        for b in range(depth):
            B = f"{S}.conv_blocks.{b}"
            out.update({f"{B}.conv.weight": ((h, 1, a["conv_kernel_size"]), BF16), f"{B}.conv.bias": ((h,), BF16),
                        f"{B}.norm.weight": ((h,), BF16), f"{B}.mlp.fc1.weight": ((m, h), BF16),
                        f"{B}.mlp.fc1.bias": ((m,), BF16), f"{B}.mlp.fc2.weight": ((h, m), BF16),
                        f"{B}.mlp.fc2.bias": ((h,), BF16)})
        s_in = h
    o = a["out_hidden_size"]
    out.update({"model.audio_tower.norm.weight": ((s_in,), BF16), "model.audio_tower.proj.weight": ((o, s_in), BF16),
                "model.audio_tower.proj.bias": ((o,), BF16), "model.audio_tower.post_proj_norm.weight": ((o,), BF16)})
    return out


def expected_draft(d: dict, header_names: set):
    H, hd = d["hidden_size"], d["head_dim"]
    q, kv, I = d["num_attention_heads"] * hd, d["num_key_value_heads"] * hd, d["intermediate_size"]
    V, r = d["vocab_size"], d["dflash_config"]["selector_rank"]
    k = len(d["dflash_config"]["target_layer_ids"])
    g, taps = H // d["dflash_config"]["conv_group_size"], d["dflash_config"]["conv_kernel_size"]
    out = {"candidate_selector.hidden_projection.weight": (r, H), "candidate_selector.predecessor_codebook": (V, r),
           "candidate_selector.successor_codebook": (V, r), "fc.weight": (H, k * H), "hidden_norm.weight": (H,),
           "norm.weight": (H,)}
    for i in range(d["num_hidden_layers"]):
        L = f"layers.{i}"
        for c in ("attention_conv", "mlp_conv"):
            out[f"{L}.{c}.base_kernel"] = (2, taps, H)
            out[f"{L}.{c}.kernel_projection.weight"] = (2 * taps * g, H)
        out.update({f"{L}.input_layernorm.weight": (H,), f"{L}.post_attention_layernorm.weight": (H,),
                    f"{L}.mlp.gate_proj.weight": (I, H), f"{L}.mlp.up_proj.weight": (I, H),
                    f"{L}.mlp.down_proj.weight": (H, I), f"{L}.self_attn.q_proj.weight": (q, H),
                    f"{L}.self_attn.k_proj.weight": (kv, H), f"{L}.self_attn.v_proj.weight": (kv, H),
                    f"{L}.self_attn.o_proj.weight": (H, q), f"{L}.self_attn.q_norm.weight": (hd,),
                    f"{L}.self_attn.k_norm.weight": (hd,)})
    released = {n for n in header_names if not n.startswith("layers.") or int(n.split(".")[1]) < d["num_hidden_layers"]}
    return {n: (s, BF16) for n, s in out.items()}, released


def compare(c: Checker, want: dict, have: dict, label: str) -> None:
    missing, extra = sorted(set(want) - set(have)), sorted(set(have) - set(want))
    c.check(not missing, f"{label}: every expected tensor is present", f"{len(missing)} missing")
    for n in missing[:12]:
        print(f"         missing {n}")
    c.check(not extra, f"{label}: no tensor the loader would reject or ignore", f"{len(extra)} extra")
    for n in extra[:12]:
        print(f"         extra {n}")
    bad = 0
    for n, (shape, dtype) in want.items():
        if n in have and have[n] != (shape, dtype):
            bad += 1
            if bad <= 12:
                print(f"         {n}: got {have[n]}, want {(shape, dtype)}")
    c.eq(bad, 0, f"{label}: all shapes and dtypes match")


def load_have(path: str) -> dict:
    header = read_header(path)
    header.pop("__metadata__", None)
    return {n: (tuple(m["shape"]), ST_DTYPE[m["dtype"]]) for n, m in header.items()}


def container_ok(c: Checker, path: str, label: str) -> None:
    """The data section is exactly the tensors, back to back (a truncated or padded write fails here)."""
    import struct

    header = read_header(path)
    header.pop("__metadata__", None)
    with open(path, "rb") as fh:
        (n,) = struct.unpack("<Q", fh.read(8))
    spans = sorted(tuple(m["data_offsets"]) for m in header.values())
    sizes_ok = all(
        e - b == math.prod(m["shape"]) * torch.empty(0, dtype=ST_DTYPE[m["dtype"]]).element_size()
        for m in header.values() for b, e in [tuple(m["data_offsets"])]
    )
    contiguous = all(spans[i][1] == spans[i + 1][0] for i in range(len(spans) - 1)) and spans[0][0] == 0
    c.check(sizes_ok and contiguous and 8 + n + spans[-1][1] == os.path.getsize(path),
            f"{label}: safetensors data section is complete and contiguous")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    args = ap.parse_args(argv)
    D = args.model_dir
    rd = lambda n: json.load(open(os.path.join(D, n)))  # noqa: E731
    cfg = rd("config.json")
    t, v, a = cfg["text_config"], cfg["vision_config"], cfg["audio_config"]
    c = Checker()

    print("architecture (registry loads EntryClass only: models/registry.py:134)")
    c.eq(cfg.get("architectures"), ["MuseSparkForConditionalGeneration"], "architectures (muse_spark_omni.py:474)")
    c.eq(cfg.get("model_type"), "muse_spark", "model_type (configs/muse_spark.py:206)")
    c.eq(t.get("model_type"), "muse_spark_text", "text model_type (configs/muse_spark.py:7)")
    c.eq(v.get("model_type"), "muse_spark_vision", "vision model_type (configs/muse_spark.py:121)")
    c.eq(a.get("model_type"), "muse_spark_audio", "audio model_type (configs/muse_spark.py:174)")

    print("text config (configs/muse_spark.py:93-105)")
    n = t["num_hidden_layers"]
    for k in ("layer_types", "layer_rope_theta", "mlp_layer_types"):
        c.eq(len(t[k]), n, f"{k} has num_hidden_layers entries")
    c.check(set(t["layer_types"]) <= {"sliding_attention", "full_attention"}, "layer_types supported", str(t["layer_types"]))
    c.check({"sliding_attention", "full_attention"} <= set(t["layer_types"]), "both attention kinds present")
    c.check(set(t["mlp_layer_types"]) <= {"sparse", "dense"}, "mlp_layer_types supported")
    c.eq(t["rope_parameters"].get("rope_type", "default"), "default", "RoPE type")
    c.check(not t["attention_bias"] and t["hidden_act"] == "silu" and not t["num_shared_experts"],
            "bias-free attention, silu, routed experts only")
    c.eq(t["hidden_size"] % 64, 0, "hidden_size % 64 (Marlin)")
    c.eq(t["moe_intermediate_size"] % 64, 0, "moe_intermediate_size % 64 (Marlin)")
    c.check(t["num_experts_per_tok"] <= t["num_local_experts"], "top_k <= experts")
    c.eq((t["num_local_experts"], t["moe_hidden_size"], t["moe_intermediate_size"], t["num_experts_per_tok"]),
         PATCH_RANK_SHAPE, "per-rank experts at EP1 = the patch's kernel contract (32, 4096, 4096, 8)")
    c.eq(t["sliding_window"], 2048, "sliding_window as released")

    print("towers (muse_spark_navit.py:378-390, muse_spark_audio.py:92-100, muse_spark_omni.py:187-219)")
    c.eq(v["hidden_act"], "gelu", "vision hidden_act")
    c.check(v["rope_parameters"]["rope_type"] in ("default", "axial"), "vision rope_type")
    c.eq(len(v["layer_types"]), v["num_hidden_layers"], "vision layer_types length")
    c.check(set(v["layer_types"]) <= {"window_attention", "full_attention"}, "vision layer_types supported")
    c.eq(v["hidden_size"] % v["num_attention_heads"], 0, "vision hidden % heads")
    c.eq((v["hidden_size"] // v["num_attention_heads"]) % 4, 0, "vision head_dim % 4 (axial rope)")
    c.eq(cfg["out_hidden_size"], v["hidden_size"] * v["merge_size"] ** 2, "out_hidden_size = vision hidden x merge^2")
    c.eq(cfg["projector_hidden_act"], "gelu", "projector_hidden_act")
    c.check(len(a["patch_sizes"]) == len(a["hidden_sizes"]) == len(a["depths"]) == a["num_hidden_layers"],
            "audio stage lists have num_hidden_layers entries")
    c.eq(a["hidden_act"], "gelu", "audio hidden_act")
    c.eq(a["out_hidden_size"], t["hidden_size"], "audio out_hidden_size = text hidden")

    print("quantization (configs/model_config.py:1727 reads config.json first; modelopt_quant.py:1615-1656)")
    q = cfg["quantization_config"]
    c.eq((q.get("quant_method"), q.get("quant_algo"), q.get("group_size")), ("modelopt", "NVFP4", 16),
         "config.json quantization_config: modelopt NVFP4, group 16")
    ignored = flat_exclude_list(q)
    hq = rd("hf_quant_config.json")["quantization"]
    c.eq((hq["quant_algo"], hq["group_size"]), ("NVFP4", 16), "hf_quant_config.json: NVFP4, group 16")
    c.eq([experts_skipped(f"model.language_model.layers.{i}.mlp.experts", hq["exclude_modules"]) for i in range(n)],
         [experts_skipped(f"model.language_model.layers.{i}.mlp.experts", ignored) for i in range(n)],
         "both quant files select the same NVFP4 layers")

    print("tokens and processor (multimodal/processors/muse_spark_omni.py:697-740)")
    tok = rd("tokenizer.json")
    vocab = tok["model"]["vocab"]
    ids = sorted(vocab.values())
    c.eq(ids, list(range(t["vocab_size"])), "tokenizer ids are exactly 0..vocab_size-1")
    c.eq([a_["id"] for a_ in tok["added_tokens"]],
         [vocab.get(a_["content"]) for a_ in tok["added_tokens"]], "added tokens agree with the vocab")
    for name in PROCESSOR_REQUIRED + PROCESSOR_OPTIONAL:
        c.check(name in vocab, f"tokenizer defines {name}")
    c.eq(cfg["image_token_id"], vocab.get("<|patch|>"), "image_token_id is <|patch|> (released 200092)")
    c.eq(cfg["video_token_id"], vocab.get("<|video|>"), "video_token_id is <|video|> (released 200091)")
    c.eq(cfg["audio_token_id"], vocab.get("<|audio|>"), "audio_token_id is <|audio|> (released 200038)")
    tc, gc = rd("tokenizer_config.json"), rd("generation_config.json")
    c.eq((vocab.get(tc["bos_token"]), vocab.get(tc["eos_token"]), vocab.get(tc["pad_token"])),
         (t["bos_token_id"], t["eos_token_id"], t["pad_token_id"]), "tokenizer bos/eos/pad = text config ids")
    c.eq(gc["bos_token_id"], t["bos_token_id"], "generation_config bos")
    c.check(t["eos_token_id"] in gc["eos_token_id"], "generation_config eos includes the text eos")
    c.check(all(0 <= x < t["vocab_size"] for x in [t["bos_token_id"], t["pad_token_id"], *gc["eos_token_id"]]),
            "special ids < vocab_size")
    pc = rd("processor_config.json")
    c.eq((pc["image_processor"]["patch_size"], pc["image_processor"]["merge_size"],
          pc["image_processor"]["temporal_patch_size"]), (v["patch_size"], v["merge_size"], v["patch_temporal"]),
         "processor image geometry = vision config")
    c.eq(pc["feature_extractor"]["samples_per_token"], math.prod(a["patch_sizes"]),
         "processor samples_per_token = audio patch product")

    print("tensor coverage, shapes and dtypes (model.safetensors)")
    have = load_have(os.path.join(D, "model.safetensors"))
    container_ok(c, os.path.join(D, "model.safetensors"), "target")
    want_text, nvfp4 = expected_text(t, ignored)
    want = dict(want_text)
    want.update(expected_towers(cfg))
    compare(c, want, have, "target")
    c.eq(nvfp4, list(range(n)), "every layer's experts take the packed NVFP4 path")
    for i in nvfp4:
        x = f"model.language_model.layers.{i}.mlp.experts"
        for w_, s_ in ((f"{x}.gate_up_proj", f"{x}.gate_up_proj_weight_scale"), (f"{x}.down_proj", f"{x}.down_proj_weight_scale")):
            if w_ in have and s_ in have:
                c.eq(have[s_][0][-1], have[w_][0][-1] * 2 // 16, f"layer {i}: {s_.rsplit('.', 1)[1]} is one FP8 per 16 weights")
    for i in range(n):
        for proj, heads in (("q_proj", t["num_attention_heads"]), ("k_proj", t["num_key_value_heads"])):
            rows = have.get(f"model.language_model.layers.{i}.self_attn.{proj}.weight", ((0,), None))[0][0]
            c.check(rows % heads == 0 and (rows // heads) % 2 == 0, f"layer {i} {proj} interleaves into {heads} heads")
    for proj in ("q_proj", "k_proj"):
        for i in range(v["num_hidden_layers"]):
            rows = have.get(f"model.vision_tower.layers.{i}.attn.{proj}.weight", ((0,), None))[0][0]
            c.check(rows % v["num_attention_heads"] == 0 and (rows // v["num_attention_heads"]) % 2 == 0,
                    f"vision layer {i} {proj} reshapes to (heads, 2, -1) (muse_spark_omni.py:441-451)")

    ddir = os.path.join(D, "draft")
    if os.path.isdir(ddir):
        print("drafter (draft/: models/dflash.py)")
        d = json.load(open(os.path.join(ddir, "config.json")))
        c.eq(d["architectures"], ["DFlash2DraftModel"], "drafter architecture")
        c.eq(d["hidden_size"], t["hidden_size"], "drafter hidden = target hidden (it uses the target lm_head)")
        c.eq((d["vocab_size"], d["draft_vocab_size"]), (t["vocab_size"], t["vocab_size"]), "drafter vocab = target vocab")
        c.check(all(0 <= x < t["num_hidden_layers"] for x in d["dflash_config"]["target_layer_ids"]),
                "target_layer_ids inside the target", str(d["dflash_config"]["target_layer_ids"]))
        c.eq(d["num_target_layers"], t["num_hidden_layers"], "num_target_layers")
        c.check(0 <= d["dflash_config"]["mask_token_id"] < t["vocab_size"], "mask_token_id < vocab")
        c.check(d["dflash_config"].get("selector_rank", 0) > 0, "selector_rank set (dflash.py:1270-1273)")
        hdr = json.load(open(os.path.join(HERE, "ref", "RadixArk_Muse-Spark-Open-DFlash2_safetensors_header.json")))
        hdr.pop("__metadata__", None)
        dwant, released = expected_draft(d, set(hdr))
        c.check(set(dwant) == released, "drafter names = the released header's for its layer count")
        compare(c, dwant, load_have(os.path.join(ddir, "model.safetensors")), "drafter")
        container_ok(c, os.path.join(ddir, "model.safetensors"), "drafter")

    print("size")
    total = sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(D) for f in fs if f.endswith(".safetensors"))
    c.check(total > 0, "weights on disk", f"{total / 2**30:.2f} GiB")
    print()
    print("verify_tiny: " + ("PASS" if c.fails == 0 else f"{c.fails} FAILED"))
    return 0 if c.fails == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
