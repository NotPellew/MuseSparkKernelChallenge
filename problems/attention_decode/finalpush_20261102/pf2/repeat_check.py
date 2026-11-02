"""Run-to-run spread of identical binaries: N runs of pf and N of pf2 (same input) on the shapes where one pf/pf2
pair differed in local_pf2.py part 1. Prints the distinct output hashes per side and their overlap.
Usage: python repeat_check.py <cand_hard3_pf.py> <cand_hard3_pf2.py> <workdir> [N]
"""
import hashlib
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "local_exact"))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
import harness_ad as H  # noqa: E402
import reference  # noqa: E402
from local_e2e import local_copy  # noqa: E402

SHAPES = [(6, "batch 4, ctx 80000, heads tp8, layer full, spread mixed, dist soft"),
          (10, "batch 16, ctx 80000, heads tp8, layer sliding, page 1, spread agentic, dist soft")]


def main():
    pf_path, pf2_path, workdir = sys.argv[1:4]
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    mods = {t: H.load_module(local_copy(p, workdir, t)) for t, p in (("pf", pf_path), ("pf2", pf2_path))}
    for idx, shape in SHAPES:
        kw = H.parse(shape)
        outs = {"pf": [], "pf2": []}
        for r in range(n):
            for t in ("pf", "pf2"):   # interleaved
                data = reference.generate_input(seed=9000 + idx, **kw)
                out = mods[t].kernel_fn(data)
                torch.cuda.synchronize()
                outs[t].append(out.float().clone())
                del data, out
        h = {t: [hashlib.sha256(o.cpu().numpy().tobytes()).hexdigest()[:12] for o in outs[t]] for t in outs}
        d_pf = max((outs["pf"][i] - outs["pf"][0]).abs().max().item() for i in range(n))
        d_x = max((outs["pf2"][i] - outs["pf"][0]).abs().max().item() for i in range(n))
        shared = set(h["pf"]) & set(h["pf2"])
        print(f"{shape}\n    pf  distinct {len(set(h['pf']))}/{n}: {sorted(set(h['pf']))}\n"
              f"    pf2 distinct {len(set(h['pf2']))}/{n}: {sorted(set(h['pf2']))}\n"
              f"    hashes seen on both: {len(shared)}; max|pf_i - pf_0| {d_pf:.3e}; max|pf2_i - pf_0| {d_x:.3e}",
              flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
