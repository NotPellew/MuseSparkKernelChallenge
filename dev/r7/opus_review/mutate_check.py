"""Mutation test of the review checkers: corrupt one plane byte / code nibble / record value / record column and
confirm exact_check's own decoder AND the real-kernel one-hot sweep both detect it (else the checker is vacuous)."""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exact_check as ec  # noqa: E402
import reference  # noqa: E402


def main():
    mod = ec.load(sys.argv[1])
    mod._set_smem_caps()
    assert mod._lzk_build() is not None
    w = reference.generate_weights(5151)["pooler"]
    n, k = w.shape
    orig = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    base, _ = mod._lzk_encode(w)
    muts = []
    e = dict(base, wz=base["wz"].clone())
    e["wz"].view(torch.uint8)[12345 * 16 + 3] ^= 0x01  # low plane byte (mantissa lsb)
    muts.append(("low byte bit", e))
    e = dict(base, wz=base["wz"].clone())
    off = (7 * 128 + 5) * 96 * 16 + 64 * 16 + 17 * 16 + 6  # rb 7, chunk 5, code plane, lane 17, byte 6
    e["wz"].view(torch.uint8)[off] ^= 0x80  # sign bit of a high-nibble code
    muts.append(("code sign bit", e))
    e = dict(base, rec=base["rec"].clone())
    rb = int(torch.nonzero(e["rec"][:, 2 * 64 + 16]).flatten()[3])
    e["rec"][rb, 64] ^= 0x00010000  # record value lsb of the bf16
    muts.append(("record value", e))
    e = dict(base, rec=base["rec"].clone())
    e["rec"][rb, 0] ^= 1  # record column parity
    muts.append(("record column", e))
    allok = True
    for nm, e in muts:
        _, dec, probs = ec.my_decode(e, n, k)
        d_bad = int((dec != orig).sum())
        res = []
        for m, cfg in ((8, (0, 1, 0, 0)), (32, (39, 2, 1, 0))):
            nb, first = ec.onehot_sweep(mod, e, w, "pooler", m, cfg)
            res.append(f"var{cfg[0]} m{m}: {nb} bad")
            allok &= nb > 0
        allok &= d_bad > 0 or bool(probs)
        print(f"[mut] {nm}: own decoder {d_bad} elems differ {probs[:2]} | kernel sweep " + ", ".join(res), flush=True)
    print(f"MUTATE {'DETECTED ALL' if allok else 'MISSED SOME'}", flush=True)


if __name__ == "__main__":
    main()
