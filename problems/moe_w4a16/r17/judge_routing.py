"""Local experts / pairs / per-expert counts of the judge's inputs for given (job, bs, seed) lines (stdin)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import reference
for line in sys.stdin:
    job, bs, seed, sp = line.split()
    d = reference.generate_input(int(bs), "ep8", seed=int(seed))
    ids = d["topk_ids"]
    loc = ids[(ids >= 0) & (ids < 32)]
    cnt = torch.bincount(loc, minlength=32)
    nz = sorted([int(c) for c in cnt if c > 0], reverse=True)
    print(job, bs, sp, "experts", len(nz), "pairs", int(loc.numel()), "max", nz[0] if nz else 0, nz[:12], flush=True)
