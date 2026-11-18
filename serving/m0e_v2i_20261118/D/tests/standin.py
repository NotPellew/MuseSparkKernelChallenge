import triton
import triton.language as tl


@triton.jit
def _grouped_gain(owners, tokens, x, workspace, weight, WEIGHTED: tl.constexpr, TILES: tl.constexpr, HIDDEN: tl.constexpr, BLOCK: tl.constexpr):
    end = tl.load(owners + TILES) * 64 * HIDDEN
    for start in range(tl.program_id(0) * BLOCK, end, tl.num_programs(0) * BLOCK):
        index = start + tl.arange(0, BLOCK)
        row = index // HIDDEN
        gain = 1.0 + tl.load(owners + row // 64).to(tl.float32) / 64.0
        token = tl.load(tokens + row)
        value = tl.load(x + token * HIDDEN + index % HIDDEN).to(tl.float32)
        if WEIGHTED:
            value *= tl.load(weight + index % HIDDEN).to(tl.float32)
        tl.store(workspace + index, value * gain)


def wgs_grouped_forward(self, w, owners, tokens, x, workspace, intermediate, *args):
    import torch

    tiles, sms = args[-2:]
    assert len(w) == 5 and x.shape[1] == 4096 and x.shape[0] > 0
    assert len(owners) == tiles + 1 and tokens.numel() == tiles * 64
    assert owners.dtype == tokens.dtype == torch.int32
    assert workspace.shape == intermediate.shape == (tiles * 64, 4096)
    assert workspace.dtype == torch.float32 and intermediate.dtype == torch.bfloat16
    if len(args) == 3:
        assert args[0].dtype == torch.float32 and args[0].is_contiguous()
    else:
        assert len(args) == 2
    _grouped_gain[(4 * sms,)](owners, tokens, x, workspace, w[4], getattr(self, "weighted", False), tiles, 4096, 256)
    # Keep the device-written count for later validation outside capture.
    self.launches.append({"grouped": True, "count": owners[-1:].clone() if getattr(self, "record_counts", False) else None})
