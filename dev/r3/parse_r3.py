"""Parse rk / tmap choices from a check log's '[table+r3]' line (cand_r3a has no [rk-table] line).
usage: python parse_r3.py <log>   -> prints the {(layer, bucket): choice} dict of rk/tmap entries"""
import re
import sys

LAY = {"rou": "router", "qkv": "qkv_gate", "poo": "pooler", "unp": "unpooler", "o": "o"}


def parse_choice(f):
    m = re.fullmatch(r"R(\d+):(\d+)x(\d+)c(\d+)a(\d+)(e?)(N?)(P?)", f)
    if m:
        return ("rk", (int(m[1]), int(m[4]), int(m[5]), 1 if m[6] else 0, 0 if m[7] else 1, 0))
    m = re.fullmatch(r"PD(\d+)/(\d+)/(\d+)/s(\d+)/w(\d+)/st(\d+)(S?)a", f)
    if m:
        return ("tmap", (int(m[1]), int(m[2]), int(m[3]), int(m[4]), int(m[5]), int(m[6]), 1 if m[7] else 0, 1))
    return None


def parse_log(path):
    line = [l for l in open(path) if l.startswith("[table+r3] ")][-1]
    out = {}
    for item in line[len("[table+r3] "):].strip().split("; "):
        key, f = item.split(":", 1)
        mm = re.fullmatch(r"([a-z]+?)(\d+)", key)
        c = parse_choice(f)
        if c is not None:
            out[(LAY[mm[1]], int(mm[2]))] = c
    return out


if __name__ == "__main__":
    print(repr(parse_log(sys.argv[1])))
