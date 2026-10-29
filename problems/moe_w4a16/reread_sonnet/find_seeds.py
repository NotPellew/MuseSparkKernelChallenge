#!/usr/bin/env python3
"""On the box (CUDA generator: a seed's routing depends on the GPU): split-expert routings for the reread A/B.
bs16 (MID build, an expert > 8 tokens is split into ceil(n/8) jobs), bs128 / bs256 (WGS, > 64 tokens -> ceil(n/64) jobs).
Prints SPLIT_INFO lines and, last, AB_SEEDS_SPLIT=16:s,128:s,128:s,128:s,256:s,256:s,256:s with the extra-job targets
bs16 {1}, bs128 {1, 1, 2}, bs256 {1, 2, 3} (first seed from BASE + bs * 1000 reaching each target; falls back to any >= 1).
  python3 problems/moe_w4a16/reread_sonnet/find_seeds.py [base=7000]"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import reference  # noqa: E402

JUDGE = {16: 8498681131784361766, 128: 8498750377324535095, 256: 8498773459171259540}
CHUNK = {16: 8, 128: 64, 256: 64}
TARGETS = {16: (1,), 128: (1, 1, 2), 256: (1, 2, 3)}


def stats(bs, seed):
    d = reference.generate_input(bs, "ep8", seed=seed, dist="normal", device="cuda")
    ids = d["topk_ids"]
    c = torch.bincount(ids[(ids >= 0) & (ids < 32)].long(), minlength=32)
    ch = CHUNK[bs]
    extra = int(((c + ch - 1) // ch - 1).clamp(min=0).sum())
    return int((c > 0).sum()), extra, int(c.max())


def main():
    base = int(sys.argv[1]) if len(sys.argv) > 1 else 7000
    for bs, sd in JUDGE.items():
        e, x, m = stats(bs, sd)
        print(f"SPLIT_INFO judge bs{bs} seed {sd}: experts {e} extra-jobs {x} max-count {m}", flush=True)
    for bs, sd in ((16, 4258), (128, 4370), (256, 4498)):
        e, x, m = stats(bs, sd)
        print(f"SPLIT_INFO vj_ab-default bs{bs} seed {sd}: experts {e} extra-jobs {x} max-count {m}", flush=True)
    picks = []
    for bs, targets in TARGETS.items():
        used = set()
        for want in targets:
            sd, tries = base + bs * 1000, 0
            while tries < 8000:
                if sd not in used:
                    e, x, m = stats(bs, sd)
                    if x >= want:
                        used.add(sd)
                        print(f"SPLIT_INFO pick bs{bs} seed {sd}: experts {e} extra-jobs {x} max-count {m} (target >= {want})", flush=True)
                        picks.append(f"{bs}:{sd}")
                        break
                sd += 1
                tries += 1
    print("AB_SEEDS_SPLIT=" + ",".join(picks), flush=True)


if __name__ == "__main__":
    main()
