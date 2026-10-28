"""Pairing tests for abstat_v2_1 (KernelLab 2026-10-28). Simulates ab_block_v2 blocks: alternated capture order gives a
shared per-block order swing (+s on AB-order blocks, -s on BA-order, the same in AB_i and AA_i, as measured in 0469:
~+/-1.2 % at b1, ~0 at b16/b32), independent per-process noise, and optionally a real effect on one shape.
usage: python3 dev/research/abstat_v2_1_pairtest.py"""
import random, statistics as st, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from abstat_v2_1 import analyse  # noqa: E402

rng = random.Random(11)
SH = [f"b1_{i}" for i in range(4)] + [f"b16_{i}" for i in range(8)]


def mk(nblk, swing, one=None, reps=40, meta=True, drop=None):
    out = []
    for i in range(1, nblk + 1):
        if drop and i in drop:
            continue
        order = "AB" if i % 2 else "BA"
        proc = rng.gauss(0, 0.004)
        blk = {}
        for s in SH:
            sw = (swing if s.startswith("b1_") else 0.0) * (1 if order == "AB" else -1)
            e = one[1] if one and s == one[0] else 1.0
            base = 100 * (1 + rng.gauss(0, 0.005))
            A = [base * (1 + rng.gauss(0, 0.02)) for _ in range(reps)]
            B = [base * (1 + sw + proc) * e * (1 + rng.gauss(0, 0.02)) for _ in range(reps)]
            blk[s] = {"A": A, "B": B}
        if meta:
            blk["_meta"] = {"idx": i, "order": order}
        out.append(blk)
    return out


def run(label, n, swing, one, sims=30, **kw):
    hp = hw = fpp = fpw = hs = fps = 0
    for _ in range(sims):
        doc = {"blocks": mk(n, swing, one, **kw), "aa": {"blocks": mk(n, swing, None, **kw)}}
        rs = analyse(doc, boot=200)
        rp = analyse(doc, boot=200, test="paired")
        rw = analyse(doc, boot=200, no_pair=True)
        if one:
            hs += rs["shapes"][one[0]]["verdict"] == ("REAL WIN" if one[1] < 1 else "REAL LOSS")
            hp += rp["shapes"][one[0]]["verdict"] == ("REAL WIN" if one[1] < 1 else "REAL LOSS")
            hw += rw["shapes"][one[0]]["verdict"] == ("REAL WIN" if one[1] < 1 else "REAL LOSS")
        fps += any(v["verdict"].startswith("REAL") for k, v in rs["shapes"].items() if not one or k != one[0])
        fpp += any(v["verdict"].startswith("REAL") for k, v in rp["shapes"].items() if not one or k != one[0])
        fpw += any(v["verdict"].startswith("REAL") for k, v in rw["shapes"].items() if not one or k != one[0])
        mode = rs["shapes"][SH[0]]["mode"]
    print(f"{label:<40} strat: hit {hs}/{sims} fp {fps}/{sims}   paired: hit {hp}/{sims} fp {fpp}/{sims}   welch: hit {hw}/{sims} fp {fpw}/{sims}   [{mode}]")
    return hs, hp, hw, fps, fpp, fpw


ok = True
_, _, _, fps, fpp, fpw = run("null, swing 1.2 %, 6+6 blocks", 6, 0.012, None, sims=60)
ok &= fps <= 7 and fpp <= 7
hs, hp, hw, _, _, _ = run("1.2 % win on b1_0, swing 1.2 %, 6+6", 6, 0.012, ("b1_0", 0.988))
ok &= hs >= hw and hp >= hw
run("1.2 % win on b1_0, no swing, 6+6", 6, 0.0, ("b1_0", 0.988))
run("1.2 % win on b16_0 (no swing), 6+6", 6, 0.012, ("b16_0", 0.988))
run("1.2 % win on b1_0, swing 1.2 %, 10+10", 10, 0.012, ("b1_0", 0.988))
# missing block 3 in A/B only: pairing by idx must still pair 1,2,4,5,6 correctly
doc = {"blocks": mk(6, 0.012, None, drop={3}), "aa": {"blocks": mk(6, 0.012, None)}}
r = analyse(doc, boot=200, test="paired")
print("dropped AB block 3 ->", r["pairing"]["how"], r["pairing"]["pairs"])
ok &= [p[0] for p in r["pairing"]["pairs"]] == [0, 1, 2, 3, 4] and [p[1] for p in r["pairing"]["pairs"]] == [0, 1, 3, 4, 5]
# no meta -> Welch fallback
doc = {"blocks": mk(6, 0.012, None, meta=False), "aa": {"blocks": mk(6, 0.012, None, meta=False)}}
r = analyse(doc, boot=200)
print("no meta ->", r["shapes"][SH[0]]["mode"], "|", r["pairing"]["how"])
ok &= r["shapes"][SH[0]]["mode"].startswith("per-shape")
r = analyse(doc, boot=200, assume_paired=True, test="paired")
ok &= r["shapes"][SH[0]]["mode"].startswith("paired")
print("pairtest", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
