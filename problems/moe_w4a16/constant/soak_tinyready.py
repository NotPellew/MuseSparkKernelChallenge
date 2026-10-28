#!/usr/bin/env python3
import os
import sys

import torch

PROB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROB)
import vjeux_soak_mag as soak


def counter_ok(state):
    sc = state["scratch"][0]
    if int(sc[:2].abs().sum()) or int(sc[520:520 + 128].abs().sum()):
        return False
    done_as = state["scratch"][1].view(torch.int32)[3072 * 4096 + 2 * 160 * 4 * 4096 + 2 * 160 * 4:]
    return int(done_as.abs().sum()) == 0


soak.counter_ok = counter_ok

if __name__ == "__main__":
    soak.main()
