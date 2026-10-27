"""Freeze an in-prepare sweep log into a TUNE=False candidate.

usage: python dev/tough/freeze.py <check.log>[,<later.log>...] <src_cand.py> <out_cand.py> [--margin 0.15] [--keep 3]
Several logs: per shape, the last log that has the shape decides (check-2 harvest lines override check-1 lines).
Per (layer, bucket): preference list = sweep winners that beat the incumbent by >= margin us (best first,
up to --keep, so a die with fewer co-resident clusters falls back to a runner-up); shapes with no such winner
stay on the incumbent (TUNED_V2). Non-wstream winners (cublas_t, addmm, cublas, two_mm, hpc) are frozen too.
"""
import argparse
import re

H200_ONE_PER_SM = 233472 // 2 + 4096  # WS_ONE_PER_SM as computed on the H200 (228 KB smem per SM)
WRE = re.compile(r"^([WX])(\d+)x(\d+)k(\d+)n(\d+)w(\d+)(e?)(p?)(l?)(g\d)?(d?)$")


def mt_of(m, bn=None):
    return 8 if m <= 8 else 16 if m <= 16 else 32 if m <= 32 else 64


def parse_choice(tok, m):
    w = WRE.match(tok)
    if w:
        bn, s, kbs, nst, wk = (int(w.group(i)) for i in range(2, 7))
        fl = (1 if w.group(7) else 0) | (2 if w.group(8) else 0) | (8 if w.group(9) else 0)
        if w.group(10):
            fl |= {"g2": 0x10, "g4": 0x20, "g8": 0x30}[w.group(10)]
        mins = 0 if w.group(11) else H200_ONE_PER_SM
        return ("ws", (128 if w.group(1) == "X" else mt_of(m), bn, s, kbs, nst, wk, fl, mins))
    t = re.match(r"^T(\d+)/(\d+)/(\d+)/s(\d+)/st(\d+)(e?)(a?)(M?)$", tok)
    if t:
        if not t.group(8):
            return None  # plain Triton = the incumbent (TUNED_V2)
        bn, bm, bk, split, ns = (int(t.group(i)) for i in range(1, 6))
        return ("skinny_ms", (bn, bm, bk, split, 4, ns, 1 if t.group(6) else 0, 1 if t.group(7) else 0))
    return (tok,)


def parse_log(path):
    rows = {}
    for line in open(path):
        mm = re.match(r"^(qkv_gate|o|pooler|unpooler|router) m(\d+) inc=(\S+) n=(\d+) \| (.*)$", line.strip())
        if not mm:
            continue
        layer, m, inc = mm.group(1), int(mm.group(2)), float(mm.group(3))
        top = []
        for tok in mm.group(5).split():
            t, c = tok.split(":", 1)
            top.append((float(t), c))
        rows[(layer, m)] = (inc, top)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--margin", type=float, default=0.15)
    ap.add_argument("--keep", type=int, default=3)
    args = ap.parse_args()
    rows = {}
    for path in args.log.split(","):
        rows.update(parse_log(path))
    frozen, report = {}, []
    for (layer, m), (inc, top) in sorted(rows.items()):
        prefs = []
        for t, c in top:
            if not (t <= inc - args.margin):
                continue
            ch = parse_choice(c, m)
            if ch is not None and ch not in prefs:
                prefs.append(ch)
        prefs = prefs[: args.keep]
        if prefs:
            frozen[(layer, m)] = prefs
        best = top[0] if top else (float("nan"), "?")
        report.append(f"{layer:<9} m{m:<4} inc={inc:6.2f} best={best[0]:6.2f} {best[1]:<26} "
                      f"{'FREEZE ' + str(len(prefs)) if prefs else 'incumbent'}")
    src = open(args.src).read()
    body = "TUNED_WS: dict = {\n" + "".join(f"    {k!r}: {v!r},\n" for k, v in sorted(frozen.items())) + "}"
    src, k = re.subn(r"TUNED_WS: dict = \{.*?\n\}", lambda _: body, src, count=1, flags=re.S)
    if k != 1:
        src, k = re.subn(r"TUNED_WS: dict = \{\}", lambda _: body, src, count=1)
    assert k == 1, "TUNED_WS anchor not found"
    src, k = re.subn(r"^TUNE = True", "TUNE = False", src, count=1, flags=re.M)
    assert k == 1 or "TUNE = False" in src
    src = re.sub(r"^HARVEST = True", "HARVEST = False", src, count=1, flags=re.M)
    open(args.out, "w").write(src)
    print("\n".join(report))
    print(f"froze {len(frozen)} shapes -> {args.out}")


if __name__ == "__main__":
    main()
