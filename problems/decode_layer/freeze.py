"""Freeze a check's in-prepare sweep winners into a TUNE=False candidate. Not a submission.

usage: python freeze.py <cand.py> <profiles/<cand>.<job>.log> <out.py>
Parses the "[plans] ..." line the candidate printed on the judge and writes DEFAULT_PLANS from it."""
import re
import sys


def parse_choice(tok):
    if tok == "cublas":
        return ("cublas",)
    kind = "skinny"
    if tok.startswith("F"):
        kind, tok = "skinny_fused", tok[1:]
    parts = tok.split("/")
    bn, bm, bk = int(parts[0]), int(parts[1]), int(parts[2])
    split = int(parts[3][1:])
    nw = int(parts[4][1:])
    ns = int(parts[5][2:])
    ev = int("ef" in parts[6:])
    at = int("at" in parts[6:])
    return (kind, (bn, bm, bk, split, nw, ns, ev, at))


MODES = {"a": "auto", "f": "fa3", "k": "k1"}


def parse_plan(text):
    kv = dict(item.split("=", 1) for item in text.split())
    p = {
        "qkv": parse_choice(kv["qkv"]), "o": parse_choice(kv["o"]), "pooler": parse_choice(kv["pool"]),
        "unpooler": parse_choice(kv["unp"]), "router": parse_choice(kv["rt"]), "pdl": kv["pdl"] == "1",
        "align": "fused" if kv["al"] == "f" else "sglang",
        "gate_side_sliding": kv["gs"][0] == "1", "gate_side_full": kv["gs"][1] == "1", "pf": int(kv["pf"]),
    }
    if "at" in kv:
        p["attn_sliding"], p["attn_full"] = MODES[kv["at"][0]], MODES[kv["at"][1]]
    if "fb" in kv:
        p["fuse_boundary"] = kv["fb"] == "1"
    if "moe" in kv:
        p["moe"] = kv["moe"]
    return p


def main():
    cand, log, out = sys.argv[1:4]
    line = next(l for l in open(log) if l.startswith("[plans] "))
    plans = {}
    for chunk in line[len("[plans] "):].strip().split("; "):
        b, rest = chunk.split(": ", 1)
        plans[int(b)] = parse_plan(rest)
    src = open(cand).read()
    a = src.index("DEFAULT_PLANS: dict = {")
    b = src.index("\n}\n", a) + 3
    body = "DEFAULT_PLANS: dict = {  # frozen from " + log.split("/")[-1] + "\n"
    for k in sorted(plans):
        body += f"    {k}: {plans[k]!r},\n"
    body += "}\n"
    src = src[:a] + body + src[b:]
    src = re.sub(r"^TUNE = True$", "TUNE = False", src, flags=re.M)
    assert "TUNE = False" in src
    open(out, "w").write(src)
    for k in sorted(plans):
        print(k, plans[k])


if __name__ == "__main__":
    main()
