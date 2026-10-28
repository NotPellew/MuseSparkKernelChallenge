#!/usr/bin/env python3
import os
import sys

PROB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROB)
import vjeux_soak_mag as soak


def counter_ok(state):
    sc = state["scratch"][0]
    return int(sc[:2].abs().sum()) == 0


soak.counter_ok = counter_ok

if __name__ == "__main__":
    soak.main()
