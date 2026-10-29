#!/usr/bin/env python3
"""On the box (CUDA generator: a seed's routing depends on the GPU, so find seeds where they are timed): the split-expert
(> 64-token) counts of the judge's case seeds at bs128 / 256, and the first seeds from BASE whose bs128 / bs256 routing has
split experts. Prints SPLIT_INFO lines and, last, the AB_SEEDS entries: AB_SEEDS_SPLIT=128:s,128:s,256:s,256:s
  python3 problems/moe_w4a16/bs256/find_split_seeds.py [per_bs=2] [base=7000]"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "..", "dev", "tools"))
import reference  # noqa: E402

JUDGE = {128: 8498750377324535095, 256: 8498773459171259540}


def stats(bs, seed):
    d = reference.generate_input(bs, "ep8", seed=seed, dist="normal", device="cuda")
    ids = d["topk_ids"]
    c = torch.bincount(ids[(ids >= 0) & (ids < 32)].long(), minlength=32)
    extra = int(((c + 63) // 64 - 1).clamp(min=0).sum())
    return int((c > 0).sum()), extra, int(c.max())


def main():
    per_bs = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    base = int(sys.argv[2]) if len(sys.argv) > 2 else 7000
    for bs, sd in JUDGE.items():
        e, x, m = stats(bs, sd)
        print(f"SPLIT_INFO judge bs{bs} seed {sd}: experts {e} extra-chunks {x} max-count {m}", flush=True)
    for bs, sd in ((128, 4370), (256, 4498)):
        e, x, m = stats(bs, sd)
        print(f"SPLIT_INFO vj_ab-default bs{bs} seed {sd}: experts {e} extra-chunks {x} max-count {m}", flush=True)
    picks = []
    for bs in (128, 256):
        got, sd = 0, base + bs * 1000
        while got < per_bs and sd < base + bs * 1000 + 5000:
            e, x, m = stats(bs, sd)
            if x >= 1:
                print(f"SPLIT_INFO pick bs{bs} seed {sd}: experts {e} extra-chunks {x} max-count {m}", flush=True)
                picks.append(f"{bs}:{sd}")
                got += 1
            sd += 1
    print("AB_SEEDS_SPLIT=" + ",".join(picks), flush=True)


if __name__ == "__main__":
    main()
