"""Parse a check log's '[table+]' (or '[table]') line into frozen table entries. usage: python parse_table.py <log> [tag]"""
import re
import sys

LAYERS = {"o": "o", "poo": "pooler", "qkv": "qkv_gate", "rou": "router", "unp": "unpooler"}


def parse_choice(s):
    m = re.fullmatch(r"L(\d+):(\d+)x(\d+)d(\d+)(e?)(P?)", s)
    if m:
        return ("lsk", (int(m[1]), int(m[3]), int(bool(m[5])), int(bool(m[6]))))
    m = re.fullmatch(r"K(\d+)/(\d+)/(\d+)/([sG])(\d+)/w(\d+)/st(\d+)(e?)([AR])", s)
    if m:
        return ("sk", (int(m[1]), int(m[2]), int(m[3]), int(m[5]), int(m[6]), int(m[7]), int(bool(m[8])),
                       int(m[9] == "A"), int(m[4] == "G")))
    m = re.fullmatch(r"D(\d+)/(\d+)/(\d+)/s(\d+)/w(\d+)/st(\d+)(S?)(a?)", s)
    if m:
        return ("tma", (int(m[1]), int(m[2]), int(m[3]), int(m[4]), int(m[5]), int(m[6]), int(bool(m[7])),
                        int(bool(m[8]))))
    m = re.fullmatch(r"T(\d+)/(\d+)/(\d+)/s(\d+)/st(\d+)(e?)(a?)", s)
    if m:
        return ("skinny", (int(m[1]), int(m[2]), int(m[3]), int(m[4]), 4, int(m[5]), int(bool(m[6])), int(bool(m[7]))))
    if s in ("cublas", "cublas_t", "addmm", "tg", "fp32", "hpc", "two_mm"):
        return (s,)
    raise ValueError(s)


def parse_line(line):
    out = {}
    for item in line.split("] ", 1)[1].strip().split("; "):
        key, val = item.split(":", 1)
        m = re.fullmatch(r"([a-z]+)(\d+)", key)
        out[(LAYERS[m[1]], int(m[2]))] = parse_choice(val)
    return out


if __name__ == "__main__":
    tag = sys.argv[2] if len(sys.argv) > 2 else "[table+]"
    lines = [l for l in open(sys.argv[1]) if l.startswith(tag)]
    t = parse_line(lines[-1])
    for k in sorted(t):
        print(f"    {k!r}: {t[k]!r},")
