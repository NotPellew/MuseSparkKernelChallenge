"""Grouped extension ABI, for the release-image capture and allocator tests.

Use the device-produced tile ownership and token map. Write B's real route
workspace in those rows; the production finalize reads it via the real pos map.
The arithmetic here is the inherited stand-in's expert gain, not an SM90 GEMM.
"""
def wgs_grouped_forward(self, w, owners, tokens, x, workspace, intermediate, partials, tiles, sms):
    import torch

    assert len(w) == 5 and x.shape[1] == 4096 and x.shape[0] > 0
    assert len(owners) == tiles + 1 and tokens.numel() == tiles * 64
    assert tokens.dtype == owners.dtype == torch.int32
    assert intermediate.dtype == torch.bfloat16 and workspace.dtype == torch.float32
    assert intermediate.shape == workspace.shape == (tiles * 64, 4096)
    assert partials.dtype == torch.float32 and partials.is_contiguous()
    used = int(owners[-1])
    assert 0 <= used <= tiles and bool(((owners[:used] >= 0) & (owners[:used] < 32)).all())
    for tile in range(0, used, 8):
        stop = min(tile + 8, used)
        rows = slice(tile * 64, stop * 64)
        gain = (1 + owners[tile:stop].float() / 64).repeat_interleave(64)
        workspace[rows] = x[tokens[rows].long()].float() * gain[:, None]
    self.launches.append({"jobs": [64] * used, "grouped": True, "tiles": used})
