"""Exercise the measurement wrapper and numerical comparator on a CUDA graph with a tiny extension stand-in."""
import torch

import probe
import spec


class BaselineExt:
    def wgs_grouped_forward(self, _, owners, tokens, x, out, intermediate, partials, tile_capacity, grid):
        torch.add(x, 1, out=out)


class CandidateExt:
    def wgs_grouped_forward(self, _, owners, tokens, x, out, intermediate, tile_capacity, grid):
        torch.add(x, 1, out=out)


class Fast:
    def __init__(self, ext):
        self.ext = ext


if __name__ == "__main__":
    x = torch.arange(4096 * 8, device="cuda", dtype=torch.float32).view(4096,8)
    out = torch.empty_like(x)
    owners = torch.tensor([5,32,32,1],device="cuda",dtype=torch.int32)
    for ext, scratch in ((BaselineExt(), (None,)), (CandidateExt(), ())):
        fast = Fast(ext)
        args = (None, owners, None, x, out, None, *scratch, 3, 1)
        x.zero_()
        with probe.observe(fast,torch,owners=True) as observed:
            fast.ext.wgs_grouped_forward(*args)
        spec.require(observed.grouped == [4096] and not observed.legacy and observed.read_owners() == [[5]], "actual observed path")
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fast.ext.wgs_grouped_forward(*args)
        x.fill_(3.)
        wall, event = probe.now_us(g.replay,torch)
        pairs = probe.v28.pair_stats(out.to(torch.bfloat16),torch.full_like(x,4.).to(torch.bfloat16))
        spec.require(wall > 0 and event > 0 and pairs["num"] == 0 and pairs["nonfinite_a"] == 0, "graph outcome")
        print("WRAPPER_ABI_OK", type(ext).__name__)
    # Drive the exact queue+device-validator code. One deliberately corrupted
    # post-replay output must increment only that alternating input's counter.
    import contextlib
    import soak
    ins=[(torch.full((12,8),float(i),device="cuda"),
          torch.full((12,1),i+1,device="cuda",dtype=torch.int32),
          torch.full((12,1),float(i+2),device="cuda")) for i in range(3)]
    def fwd(v,dst):
        dst.copy_(v[0]*v[2]+v[1])
    refs=[v[0]*v[2]+v[1] for v in ins]
    for corrupt in (None,7):
        row=soak.queued(fwd,ins,refs,refs,contextlib.nullcontext,[[1e-7]*4]*3,n=12,corrupt_at=corrupt)
        spec.require(row["seen"]==[4]*3 and row["nonfinite_calls"]==[0]*3,"roster")
        spec.require(row["out_of_band_calls"]==([0,0,0] if corrupt is None else [0,1,0]),"replay-only corruption")
    print("SOAK_STUB_OK 12 clean and 12 planted")
    print("STUB_GPU_OK", torch.cuda.get_device_name(), "wall_us", wall, "event_us", event)

