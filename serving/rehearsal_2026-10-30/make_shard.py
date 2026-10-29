#!/usr/bin/env python3
"""Build the rehearsal checkpoints: one judge GPU's share of Muse Spark Open, served at TP1/EP1 on one H200.

    python3 serving/rehearsal_2026-10-30/make_shard.py --out /okc_cache/rh/shard62 --layers 62   # ~72 GB, real depth
    python3 serving/rehearsal_2026-10-30/make_shard.py --out /okc_cache/rh/shard2  --layers 2    # ~3.6 GB, determinism

Each output dir holds the target (config.json, hf_quant_config.json, generation_config.json, model.safetensors) and
draft/ (a DFlash2 drafter: config.json + model.safetensors). Random but well-formed weights.

"One rank" = every tensor at the shape ONE GPU holds under the judge's --tp-size 8 --ep-size 8:
  * attention heads 128 -> 16, kv heads 16 -> 2 (TP8 column/row shards: q/gate [1024, 8192], o [8192, 1024]);
  * 32 experts (one EP8 shard of 256), NVFP4, with real-format scales: E4M3 block scales 0x58..0x7E, global scales
    ~1e-5..4e-5 and gate/up columns that differ (ratio 0.45..7.08, as measured on real late layers);
  * pre/post_expert_proj, router, norms: replicated, real shapes;
  * the drafter at its TP8 shard too: 64 -> 8 heads, 8 -> 1 kv heads, MLP 28672 -> 3584; fc / conv / selector
    replicated, real shapes (names and replicated shapes from the released header, ref/*_safetensors_header.json).
Deviations that cannot be avoided on one GPU (see README.md "what this can and cannot tell"):
  * vocab stays 202048 (the selector codebooks are [vocab, 256]), so embed / lm_head are 8x one rank's shard;
  * routing is top-8 of these 32 experts: 8 local routes per token instead of ~1 under EP8;
  * no all-reduce / all-gather; random weights, so the drafter's acceptance is ~0 (1 token per verify step).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools", "tiny_muse"))
import make_tiny  # noqa: E402
from st_io import Writer  # noqa: E402

REAL_CFG = os.path.join(HERE, "..", "tools", "tiny_muse", "ref", "meta-models_Muse-Spark-Open-816B-A42B-NVFP4_config.json")
REAL_DRAFT_CFG = os.path.join(HERE, "..", "tools", "tiny_muse", "ref", "RadixArk_Muse-Spark-Open-DFlash2_config.json")
TP = 8


class Pool:
    """Random bytes / bf16 values served as slices of one pool at pseudo-random offsets (memcpy speed; the
    values only need to be random-looking and well formed, not independent)."""

    def __init__(self, seed: int, mb: int = 64):
        g = torch.Generator().manual_seed(seed)
        self.n = mb << 20
        self.u8 = torch.randint(0, 256, (2 * self.n,), dtype=torch.uint8, generator=g)
        self.bf = torch.empty(2 * self.n, dtype=torch.bfloat16)
        for i in range(0, self.n, 1 << 22):
            self.bf[i:i + (1 << 22)] = (torch.randn(1 << 22, generator=g) * 0.02).to(torch.bfloat16)
        self.bf[self.n:] = self.bf[:self.n]
        self.sf = torch.randint(0x58, 0x7F, (2 * self.n,), dtype=torch.uint8, generator=g)
        self.k = 0

    def _take(self, src: torch.Tensor, numel: int) -> torch.Tensor:
        out = torch.empty(numel, dtype=src.dtype)
        done = 0
        while done < numel:
            self.k = (self.k * 1103515245 + 12345) % (2**31)
            off = self.k % self.n
            m = min(numel - done, self.n)
            out[done:done + m] = src[off:off + m]
            done += m
        return out

    def codes(self, shape):
        return self._take(self.u8, math.prod(shape)).view(shape)

    def dense(self, shape):
        return self._take(self.bf, math.prod(shape)).view(shape)

    def scales(self, shape):
        return self._take(self.sf, math.prod(shape)).view(torch.float8_e4m3fn).view(shape)


def target_config(layers: int) -> dict:
    real = json.load(open(REAL_CFG))
    rt = real.get("text_config", real)
    cfg = make_tiny.text_config()
    cfg.update(
        num_hidden_layers=layers,
        num_attention_heads=make_tiny.REAL["num_attention_heads"] // TP,
        num_key_value_heads=make_tiny.REAL["num_key_value_heads"] // TP,
        vocab_size=make_tiny.REAL["vocab_size"],
        max_position_embeddings=make_tiny.REAL["max_position_embeddings"],
        bos_token_id=rt["bos_token_id"], eos_token_id=rt["eos_token_id"], pad_token_id=rt["pad_token_id"],
    )
    if layers == len(rt["layer_types"]):
        types, theta = list(rt["layer_types"]), list(rt["layer_rope_theta"])
    else:  # short build: one sliding + one full, as tiny_muse
        types, theta = (["sliding_attention", "full_attention"] * layers)[:layers], ([500000.0, 0.0] * layers)[:layers]
    cfg.update(layer_types=types, layer_rope_theta=theta, mlp_layer_types=["sparse"] * layers,
               hybrid_layer_pattern=[1 if t == "sliding_attention" else 0 for t in types])
    return cfg


def draft_config(target: dict) -> dict:
    d = json.load(open(REAL_DRAFT_CFG))
    d["num_attention_heads"] //= TP
    d["num_key_value_heads"] //= TP
    d["intermediate_size"] //= TP
    if target["num_hidden_layers"] < 60:  # the released ids [1, 16, 30, 44, 59] need the real depth
        n = target["num_hidden_layers"]
        d["dflash_config"]["target_layer_ids"] = list(range(n))
    d["num_target_layers"] = target["num_hidden_layers"]
    return d


def target_plan(cfg: dict, pool: Pool, gen: torch.Generator):
    for name, shape, dtype, kind in make_tiny._plan(cfg):
        if kind in ("embed", "dense"):
            yield name, shape, dtype, (lambda s=shape: pool.dense(s))
        elif kind == "codes":
            yield name, shape, dtype, (lambda s=shape: pool.codes(s))
        elif kind == "one_fp8":  # real-format block scales: positive normal E4M3, 16 .. 448
            yield name, shape, dtype, (lambda s=shape: pool.scales(s))
        elif name.endswith("gate_up_proj_weight_scale_2"):
            gate = torch.empty(shape[0]).uniform_(1e-5, 4e-5, generator=gen)
            ratio = torch.exp(torch.empty(shape[0]).uniform_(math.log(0.45), math.log(7.08), generator=gen))
            v = torch.stack((gate, gate * ratio), 1).contiguous()
            yield name, shape, dtype, (lambda v=v: v)
        elif name.endswith("down_proj_weight_scale_2"):
            v = torch.empty(shape[0]).uniform_(1e-5, 8e-5, generator=gen)
            yield name, shape, dtype, (lambda v=v: v)
        else:
            g, _ = make_tiny._gen(kind, shape, 1234, dtype)
            yield name, shape, dtype, g


def draft_plan(d: dict, pool: Pool):
    H, hd = d["hidden_size"], d["head_dim"]
    q, kv, I = d["num_attention_heads"] * hd, d["num_key_value_heads"] * hd, d["intermediate_size"]
    V, r = d["vocab_size"], d["dflash_config"]["selector_rank"]
    k = len(d["dflash_config"]["target_layer_ids"])
    ones = lambda s: (lambda: torch.ones(s, dtype=torch.bfloat16))  # noqa: E731
    dense = lambda s: (lambda: pool.dense(s))  # noqa: E731
    yield "candidate_selector.hidden_projection.weight", (r, H), dense((r, H))
    yield "candidate_selector.predecessor_codebook", (V, r), dense((V, r))
    yield "candidate_selector.successor_codebook", (V, r), dense((V, r))
    yield "fc.weight", (H, k * H), dense((H, k * H))
    yield "hidden_norm.weight", (H,), ones((H,))
    yield "norm.weight", (H,), ones((H,))
    groups = H // d["dflash_config"]["conv_group_size"]
    taps = d["dflash_config"]["conv_kernel_size"]
    for i in range(d["num_hidden_layers"]):
        L = f"layers.{i}"
        for c in ("attention_conv", "mlp_conv"):
            yield f"{L}.{c}.base_kernel", (2, taps, H), dense((2, taps, H))
            yield f"{L}.{c}.kernel_projection.weight", (2 * taps * groups, H), dense((2 * taps * groups, H))
        yield f"{L}.input_layernorm.weight", (H,), ones((H,))
        yield f"{L}.post_attention_layernorm.weight", (H,), ones((H,))
        yield f"{L}.mlp.gate_proj.weight", (I, H), dense((I, H))
        yield f"{L}.mlp.up_proj.weight", (I, H), dense((I, H))
        yield f"{L}.mlp.down_proj.weight", (H, I), dense((H, I))
        yield f"{L}.self_attn.q_proj.weight", (q, H), dense((q, H))
        yield f"{L}.self_attn.k_proj.weight", (kv, H), dense((kv, H))
        yield f"{L}.self_attn.v_proj.weight", (kv, H), dense((kv, H))
        yield f"{L}.self_attn.o_proj.weight", (H, q), dense((H, q))
        yield f"{L}.self_attn.q_norm.weight", (hd,), ones((hd,))
        yield f"{L}.self_attn.k_norm.weight", (hd,), ones((hd,))


def check_draft_against_release(d: dict) -> None:
    """Names must be the released ones; replicated tensors keep the released shapes, TP-sharded ones are /8."""
    hdr = json.load(open(os.path.join(HERE, "ref", "RadixArk_Muse-Spark-Open-DFlash2_safetensors_header.json")))
    hdr.pop("__metadata__", None)
    ours = {n: tuple(s) for n, s, _ in draft_plan(d, None)}
    assert set(ours) == set(hdr), (set(ours) ^ set(hdr))
    sharded = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    for n, s in ours.items():
        real = tuple(hdr[n]["shape"])
        if any(f".{p}." in n for p in sharded):
            assert math.prod(s) * TP == math.prod(real), (n, s, real)
        elif d["num_target_layers"] >= 60:
            assert s == real, (n, s, real)


def write(out: str, cfg: dict, plan, label: str) -> None:
    os.makedirs(out, exist_ok=True)
    w = Writer()
    n = 0
    for name, shape, dtype, g in plan:
        w.add(name, shape, dtype, g)
        n += 1
    t0 = time.time()
    w.save(os.path.join(out, "model.safetensors"))
    with open(os.path.join(out, "config.json"), "w") as fh:
        json.dump(cfg, fh, indent=2)
        fh.write("\n")
    print(f"{label}: {n} tensors, {w.total_bytes / 2**30:.2f} GiB, wrote in {time.time() - t0:.0f}s -> {out}", flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", type=int, default=62)
    ap.add_argument("--seed", type=int, default=20261030)
    ap.add_argument("--check-only", action="store_true", help="validate the plans against the release, write nothing")
    args = ap.parse_args(argv)
    cfg = target_config(args.layers)
    d = draft_config(cfg)
    check_draft_against_release(draft_config(target_config(62)))
    if args.check_only:
        tb = sum(math.prod(s) * (1 if dt in (torch.uint8, torch.float8_e4m3fn) else 2 if dt == torch.bfloat16 else 4)
                 for _, s, dt, _ in make_tiny._plan(cfg))
        db = sum(math.prod(s) * 2 for _, s, _ in draft_plan(d, None))
        print(f"plan ok: target {args.layers} layers {tb / 2**30:.2f} GiB, draft {db / 2**30:.2f} GiB "
              f"(heads {cfg['num_attention_heads']}/{cfg['num_key_value_heads']}, draft heads {d['num_attention_heads']}/"
              f"{d['num_key_value_heads']} mlp {d['intermediate_size']}, target_layer_ids {d['dflash_config']['target_layer_ids']})")
        return 0
    pool = Pool(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    write(args.out, cfg, target_plan(cfg, pool, gen), "target")
    with open(os.path.join(args.out, "hf_quant_config.json"), "w") as fh:
        json.dump(make_tiny.quant_config(), fh, indent=2)
        fh.write("\n")
    with open(os.path.join(args.out, "generation_config.json"), "w") as fh:
        json.dump({"bos_token_id": cfg["bos_token_id"], "eos_token_id": [cfg["eos_token_id"]],
                   "pad_token_id": cfg["pad_token_id"], "do_sample": False}, fh, indent=2)
        fh.write("\n")
    write(os.path.join(args.out, "draft"), d, ((n, s, torch.bfloat16, g) for n, s, g in draft_plan(d, pool)), "draft")
    with open(os.path.join(args.out, "DONE"), "w") as fh:
        fh.write(f"layers={args.layers} seed={args.seed}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
