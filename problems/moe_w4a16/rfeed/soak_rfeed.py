"""Run vjeux_soak with base, MMAX=32/FT32, and MMAX=384/FT32 counter checks."""
import os
import sys

PROB = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROB)
import torch  # noqa: E402
import vjeux_soak as soak  # noqa: E402

_BASE_COUNTER_OK = soak.counter_ok


def counter_ok(state):
    if not _BASE_COUNTER_OK(state):
        return False
    sc = state["scratch"][1].view(torch.int32)
    for emax in (256, 3072):
        done_as = sc[emax * 4096 + 2 * 160 * 4 * 2048 + 2 * 160 * 4:]
        if int(done_as.abs().sum()) != 0:
            return False
    return True


soak.counter_ok = counter_ok

if __name__ == "__main__":
    soak.main()
