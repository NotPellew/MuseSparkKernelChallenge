"""Run one isolated arm of the Muse Spark expert-operation benchmark."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch

HIDDEN, LOCAL, GLOBAL, TOP_K, LO = 4096, 32, 256, 8, 64
SHAPES = (1, 8, 32, 128, 256, 1024, 8192, 16384)
ARMS = ("wgs", "wgs-aa", "marlin", "humming")
LAYOUTS = {
    "wgs": "wgs_prmt",
    "wgs-aa": "wgs_prmt",
    "marlin": "marlin",
    "humming": "humming_indexed",
}


def make_weights(fmt="prmt"):
    gen = torch.Generator(device="cuda").manual_seed(1729)

    def projection(rows):
        codes = torch.randint(
            0,
            256,
            (LOCAL, rows, HIDDEN // 2),
            device="cuda",
            dtype=torch.uint8,
            generator=gen,
        )
        scale = torch.randint(
            0x40 if fmt == "sc6" else 0x38,
            0x48,
            (LOCAL, rows, HIDDEN // 16),
            device="cuda",
            dtype=torch.uint8,
            generator=gen,
        )
        if fmt == "lut":
            scale.flatten()[::97] = 0x05
        return codes, scale.view(torch.float8_e4m3fn)

    w13, s13 = projection(2 * HIDDEN)
    w2, s2 = projection(HIDDEN)
    return SimpleNamespace(
        gate_up_proj=w13,
        gate_up_proj_weight_scale=s13,
        down_proj=w2,
        down_proj_weight_scale=s2,
        gate_up_proj_weight_scale_2=torch.full((LOCAL, 2), 2.0**-9, device="cuda"),
        down_proj_weight_scale_2=torch.full((LOCAL,), 2.0**-9, device="cuda"),
        norm_weight=torch.full((HIDDEN,), -0.1875, device="cuda", dtype=torch.bfloat16),
    )


def make_batch(t, dense=False):
    gen = torch.Generator(device="cuda").manual_seed(2000 + t)
    x = torch.randn((t, HIDDEN), device="cuda", generator=gen).bfloat16()
    row = torch.arange(t, device="cuda")[:, None]
    slot = torch.arange(TOP_K, device="cuda")[None, :]
    local = LO + (row * 5 + slot * 11) % LOCAL
    outside = (LO + LOCAL + (row * 5 + slot * 17) % (GLOBAL - LOCAL)) % GLOBAL
    # One local route per token on average; the local slot rotates.
    ids = (
        local
        if dense
        else torch.where(slot == row % TOP_K, LO + row * 5 % LOCAL, outside)
    )
    scores = torch.rand((t, TOP_K), device="cuda", generator=gen) + 0.1
    return x, ids.int().contiguous(), scores / scores.sum(-1, keepdim=True)


def packed_weights(raw):
    from sglang.kernels.ops.moe.muse_spark_wgs.packing import pack_weights

    return pack_weights(
        raw.gate_up_proj,
        raw.gate_up_proj_weight_scale,
        raw.down_proj,
        raw.down_proj_weight_scale,
        raw.gate_up_proj_weight_scale_2[:, 0].contiguous(),
        raw.down_proj_weight_scale_2,
        raw.norm_weight,
    )


def prepare(arm):
    raw = make_weights()
    if arm in ("wgs", "wgs-aa"):
        from sglang.kernels.ops.moe.muse_spark_wgs.runner import allocate_workspace
        from sglang.kernels.selector import get_kernel

        packed = packed_weights(raw)
        assert packed.scale_format.value == "prmt"
        workspace = allocate_workspace(packed.gate_up.device)
        forward = get_kernel("moe.muse_spark_wgs")
        assert forward.__module__ == "sglang.kernels.ops.moe.muse_spark_wgs.runner"
        return lambda x, ids, tw: forward(x, ids, tw, packed, workspace, LO)

    from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import MuseSpark1xFp4Experts
    from sglang.srt.layers.muse_spark.muse_spark_layers import (
        MuseSpark1xRMSNormWithInputScale,
    )

    layer = MuseSpark1xFp4Experts.__new__(MuseSpark1xFp4Experts)
    torch.nn.Module.__init__(layer)
    layer.params_dtype = torch.bfloat16
    layer.hidden_size = layer.intermediate_size_per_partition = HIDDEN
    layer.num_local_experts, layer.global_num_experts = LOCAL, GLOBAL
    layer._expert_map = torch.full((GLOBAL,), -1, device="cuda", dtype=torch.int32)
    layer._expert_map[LO : LO + LOCAL] = torch.arange(
        LOCAL, device="cuda", dtype=torch.int32
    )
    norm = MuseSpark1xRMSNormWithInputScale(HIDDEN, eps=1e-8).to(
        device="cuda", dtype=torch.bfloat16
    )
    norm.weight.copy_(1 + raw.norm_weight)
    layer.set_post_expert_norm(norm)
    assert layer._post_expert_norm_weight_first and layer._post_expert_norm_eps == 1e-8
    if arm == "marlin":
        from sglang.srt.layers.quantization.marlin_utils_fp4 import (
            prepare_moe_nvfp4_layer_for_marlin,
        )

        layer.moe_runner_config = SimpleNamespace(is_gated=True)
        for name, tensor in (
            ("w13_weight", raw.gate_up_proj),
            ("w13_weight_scale", raw.gate_up_proj_weight_scale),
            ("w13_weight_scale_2", raw.gate_up_proj_weight_scale_2[:, 0].contiguous()),
            ("w2_weight", raw.down_proj),
            ("w2_weight_scale", raw.down_proj_weight_scale),
            ("w2_weight_scale_2", raw.down_proj_weight_scale_2),
        ):
            setattr(layer, name, torch.nn.Parameter(tensor, requires_grad=False))
        prepare_moe_nvfp4_layer_for_marlin(layer, group_size=16)
        assert (
            layer.w13_weight.dtype == torch.int32
            and layer.w2_weight.dtype == torch.int32
        )
        return lambda x, ids, tw: layer._forward_marlin(x, tw, ids, norm)

    from sglang.srt.layers.muse_spark.muse_spark_humming_moe import (
        prepare_humming_experts,
    )

    for name, tensor in vars(raw).items():
        if name != "norm_weight":
            setattr(layer, name, torch.nn.Parameter(tensor, requires_grad=False))
    layer.use_humming = True
    layer.humming_tuning = prepare_humming_experts(layer)
    assert set(layer.humming_tuning.tables) == {"w13", "w2"}
    return lambda x, ids, tw: layer._forward_w4a16(x, tw, ids, norm)


def capture(forward, batch):
    out = forward(*batch)
    torch.cuda.synchronize()
    assert out.shape == batch[0].shape and out.dtype == torch.bfloat16
    assert bool(torch.isfinite(out).all() and out.abs().amax() > 0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = forward(*batch)
    graph.replay()
    torch.cuda.synchronize()
    return graph, out


def digest(batch):
    sha = hashlib.sha256()
    for tensor in batch:
        sha.update(tensor.contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return sha.hexdigest()


def timing(graph, replays):
    samples = []
    for _ in range(9):
        a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        a.record()
        for _ in range(replays):
            graph.replay()
        b.record()
        b.synchronize()
        samples.append(1e3 * a.elapsed_time(b) / replays)
    return samples


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", choices=ARMS)
    ap.add_argument("mode", choices=("warm", "time", "profile"))
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (
        9,
        0,
    )
    assert "H200" in torch.cuda.get_device_name()
    forward = prepare(args.arm)

    first = make_batch(1)
    assert bool(torch.isfinite(forward(*first)).all())
    no_local = forward(first[0], torch.full_like(first[1], -1), first[2])
    assert bool((no_local == 0).all())
    layout = LAYOUTS[args.arm]
    print(f"[path] {args.arm} {layout}", flush=True)

    batches = []
    try:
        if args.mode == "profile":
            # Prepare every variant before opening the capture range.
            for t in SHAPES:
                batch = make_batch(t)
                graph, out = capture(forward, batch)
                batches.append((t, graph, out))
            torch.cuda.profiler.start()

        records = {}
        for t in SHAPES:
            if args.mode == "profile":
                _, graph, _ = batches[SHAPES.index(t)]
                torch.cuda.nvtx.range_push(f"shape:{t}")
                for _ in range(3):
                    graph.replay()
                torch.cuda.synchronize()
                torch.cuda.nvtx.range_pop()
                continue

            batch = make_batch(t)
            graph, out = capture(forward, batch)
            if args.mode == "time":
                replays = 200 if t <= 256 else 20 if t <= 1024 else 5
                records[t] = {"digest": digest(batch), "us": timing(graph, replays)}
            else:
                sample = torch.linspace(0, t - 1, min(t, 8), device="cuda").long()
                records[t] = {
                    "digest": digest(batch),
                    "rows": out.index_select(0, sample).float().cpu().tolist(),
                    "weight": batch[2][sample, (sample % TOP_K)].cpu().tolist(),
                }
            del graph, out
        if args.mode != "profile":
            args.output.write_text(
                json.dumps({"arm": args.arm, "path": layout, "shapes": records})
            )
    finally:
        if args.mode == "profile" and batches:
            torch.cuda.profiler.stop()


if __name__ == "__main__":
    main()
