import os
import sys
from pathlib import Path

import torch

os.environ["O11_SKIP_LAB"] = "1"
ROOT = Path(__file__).resolve().parents[4]
LAYER = ROOT / "problems" / "decode_layer"
sys.path.insert(0, str(LAYER))
import local_check as lc
import reference


def make_ids(kind, device):
    t = torch.arange(256, device=device)
    ids = torch.full((256, 8), -1, dtype=torch.int32, device=device)
    if kind == "all_hot":
        ids[:] = torch.arange(8, dtype=torch.int32, device=device)
    elif kind == "all_cold":
        ids[:, 0] = t // 32
    elif kind == "threshold":
        ids[:32, 0] = 0
        ids[:33, 1] = 1
    elif kind == "mixed":
        ids[:, :4] = torch.arange(4, dtype=torch.int32, device=device)
        ids[:16, 4:] = torch.arange(8, 12, dtype=torch.int32, device=device)
    elif kind == "no_local":
        pass
    elif kind == "duplicates":
        ids[:, 0] = 0
        ids[:, 1] = 0
        ids[:20, 2] = 1
        ids[:20, 3] = 1
    else:
        raise ValueError(kind)
    return ids


def main():
    mod = lc.load_module(str(LAYER / "cand_o11a_frozen.py"))
    weights = reference.generate_weights(reference.WEIGHTS_SEED)
    state = mod.prepare({k: v.clone() for k, v in weights.items()})
    st = state["ms"]
    kw = st["kw"][256]
    dev = st["norm_w"].device
    worst = 0.0
    for i, kind in enumerate(("all_hot", "all_cold", "threshold", "mixed", "no_local", "duplicates")):
        g = torch.Generator(device=dev).manual_seed(7100 + i)
        x = (torch.randn((256, 4096), generator=g, device=dev) * 0.5).to(torch.bfloat16)
        ids = make_ids(kind, dev)
        tw = torch.rand((256, 8), generator=g, device=dev).float().contiguous()
        st["rdy"].zero_()
        ref = mod._ms_fused2(x, ids, tw, st, mod._ms_pick(st, 256), 0, mod.LOCAL_EXPERTS)
        got = mod._ms_kw_fused(x, ids, tw, st, kw, 0, mod.LOCAL_EXPERTS)
        torch.cuda.synchronize()
        err = mod._rel(got, ref)
        left = int(st["rdy"].abs().sum())
        good = err < 1e-3 and left == 0 and bool(torch.isfinite(got).all())
        assert good, (kind, err, left)
        worst = max(worst, err)
        print(f"PATTERN OK {kind}: rel={err:.3e} rdy={left}", flush=True)
        if kind in ("all_hot", "threshold", "mixed"):
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                mod._ms_kw_fused(x, ids, tw, st, kw, 0, mod.LOCAL_EXPERTS)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                replay = mod._ms_kw_fused(x, ids, tw, st, kw, 0, mod.LOCAL_EXPERTS)
            for _ in range(10):
                graph.replay()
                torch.cuda.synchronize()
                assert mod._rel(replay, got) < 1e-3 and int(st["rdy"].abs().sum()) == 0
            del graph
            print(f"PATTERN GRAPH OK {kind}: 10 replays, rdy=0", flush=True)
    print(f"MKW_PATTERNS_OK worst={worst:.3e}", flush=True)


if __name__ == "__main__":
    main()
