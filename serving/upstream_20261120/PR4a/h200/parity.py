"""Compare PR 4a against the sealed G chunk loop on the same H200."""

import argparse
import json
from pathlib import Path

import torch

from bench import LO, make_batch, make_weights, packed_weights
from score import SHAPES, SOAK_WIDTHS


def compare(got, expected, label):
    differing = int((got.view(torch.int16) != expected.view(torch.int16)).sum())
    print(json.dumps({"case": label, "differing_bf16_values": differing}), flush=True)
    if differing or not bool(torch.isfinite(expected).all()):
        raise ValueError(f"bitwise replay gate failed for {label}")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("original_moe_dir", type=Path)
    args = parser.parse_args()
    from sglang.kernels.ops.moe.muse_spark_wgs.runner import allocate_workspace
    from sglang.kernels.selector import get_kernel
    from sglang.srt.layers.moe.muse_spark_wgs import admission as old_admission
    from sglang.srt.layers.moe.muse_spark_wgs import build as old_build
    from sglang.srt.layers.moe.muse_spark_wgs import packing as old_packing
    from sglang.srt.layers.moe.muse_spark_wgs import runner as old_runner
    from sglang.test.kernels.muse_spark_wgs import replay_mismatches

    assert (
        Path(old_runner.__file__)
        .resolve()
        .is_relative_to(args.original_moe_dir.resolve())
    )
    op = get_kernel("moe.muse_spark_wgs")
    for fmt in ("lut", "prmt", "sc6"):
        raw = make_weights(fmt)
        packed = packed_weights(raw)
        old_banks = old_packing.build_banks(raw, sc6=fmt == "sc6")
        for old, new in zip(old_banks, (packed.gate_up, packed.down), strict=True):
            assert torch.equal(old, new), f"{fmt}: packed bank bytes"
        assert packed.scale_format.value == fmt
        defines = old_build.kernel_defines(prmt=fmt != "lut", sc6=fmt == "sc6")
        # Compile the original CUDA with its original build flags. The production
        # child orchestration and admission code do not participate.
        ext = old_build._ext(defines)
        old = old_runner.FastMoe(
            weights=old_admission._weight_slots(
                raw, banks=old_banks, norm_w=raw.norm_weight
            ),
            local_start=LO,
            defines=defines,
            ext=ext,
            post_expert_norm=None,
            device=raw.gate_up_proj.device,
        )
        workspace = allocate_workspace(old.device, scale_format=packed.scale_format)

        def forward(x, ids, tw):
            return op(x, ids, tw, packed, workspace=workspace, local_start=LO)

        for t in sorted({*SHAPES, 384, 385}):
            batch = make_batch(t, dense=t in (8, 384, 385, 1024))
            x, ids, tw = batch
            want = old_runner.run(old, x=x, ids=ids, tw=tw)
            want_repeat = old_runner.run(old, x=x, ids=ids, tw=tw)
            compare(want_repeat, want, f"{fmt}/{t}/G-repeat")
            compare(forward(*batch), want, f"{fmt}/{t}/eager")
            replays = 2000 if t in SOAK_WIDTHS else 5
            differing = replay_mismatches(forward, batch, want, replays=replays)
            print(
                json.dumps(
                    {
                        "case": f"{fmt}/{t}/replay",
                        "replays_checked": replays,
                        "differing_bf16_values": differing,
                    }
                ),
                flush=True,
            )
            if differing:
                raise ValueError(f"bitwise replay accumulation failed for {fmt}/{t}")

    print("G_CHUNK_PARITY PASS", flush=True)


if __name__ == "__main__":
    # Expose the extracted, sealed G package only in this comparison process.
    import sys

    from sglang.srt.layers import moe

    moe.__path__.append(str(Path(sys.argv[1]).resolve()))
    main()
