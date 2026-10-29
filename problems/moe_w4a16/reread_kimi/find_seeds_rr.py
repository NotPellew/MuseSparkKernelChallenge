#!/usr/bin/env python3
import pathlib
import sys

import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import reference


def extra_chunks(ids, chunk):
    local = ids[(ids >= 0) & (ids < 32)].long()
    counts = torch.bincount(local, minlength=32)
    return int(((counts + chunk - 1) // chunk - 1).clamp(min=0).sum())


def main():
    picks = []
    for bs, chunk in ((16, 8), (128, 64), (256, 64)):
        found = 0
        for seed in range(7000 + bs * 1000, 7000 + bs * 1000 + 5000):
            data = reference.generate_input(bs, "ep8", seed=seed, dist="normal", device="cuda")
            extra = extra_chunks(data["topk_ids"], chunk)
            if extra:
                picks.append(f"{bs}:{seed}")
                print(f"RR_SPLIT bs{bs} seed {seed} extra {extra}", flush=True)
                found += 1
                if found == 2:
                    break
        if found != 2:
            raise RuntimeError(f"not enough split seeds at bs{bs}")
    print("AB_SEEDS_SPLIT=" + ",".join(picks), flush=True)


if __name__ == "__main__":
    main()
