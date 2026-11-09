"""Compare the per-kernel SASS of two sass_build.py output dirs.

usage: python3 -B sass_compare.py <before dir> <after dir> <out.json> [--map OLD=NEW ...]

Per build label and per kernel: the instruction stream of `cuobjdump -sass` (every instruction line with its
encoding words; the /*addr*/ prefixes are dropped, which only number the lines) and the kernel's resource line from
`cuobjdump -res-usage`. The only normalisation is the --map list: each OLD symbol string (a mangled kernel name the
renames change) is replaced by NEW in the BEFORE text, nothing else; the report lists every pair used and how many
times it matched. Every before kernel is compared with the after kernel of its (normalised) name, so two before
kernels can map onto one after kernel (each is compared in full); a kernel left unpaired on either side is a
difference.
"""

import hashlib
import json
import re
import sys
from pathlib import Path

ADDR = re.compile(r"^\s+/\*[0-9a-f]{4,}\*/\s*")
ENC = re.compile(r"^\s+/\* 0x[0-9a-f]{16} \*/\s*$")
FUNC = re.compile(r"^\s*Function : (\S+)")


def kernels(sass_text):
    """{name: [instruction or encoding line]} from one cuobjdump -sass listing."""
    out, cur = {}, None
    for ln in sass_text.splitlines():
        m = FUNC.match(ln)
        if m:
            cur = m.group(1)
            out[cur] = []
            continue
        if cur is None:
            continue
        if ADDR.match(ln):
            out[cur].append(ADDR.sub("", ln).rstrip())
        elif ENC.match(ln):
            out[cur].append(ln.strip())
    return out


def resources(res_text):
    out = {}
    lines = res_text.splitlines()
    for i, ln in enumerate(lines):
        m = re.match(r"^\s*Function (\S+):\s*$", ln)
        if m and i + 1 < len(lines):
            out[m.group(1)] = lines[i + 1].strip()
    return out


def main():
    before, after, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    pairs = []
    if "--map" in sys.argv:
        for kv in sys.argv[sys.argv.index("--map") + 1:]:
            if kv.startswith("--"):
                break
            old, new = kv.split("=", 1)
            pairs.append((old, new))
    report = {"map": [{"old": o, "new": n, "matches": 0} for o, n in pairs], "builds": []}
    labels = sorted(p.stem for p in before.glob("*.sass"))
    if "--labels" in sys.argv:  # v2: compare only these builds (the one-build tree has no small builds)
        keep = set(sys.argv[sys.argv.index("--labels") + 1].split(","))
        labels = [x for x in labels if x in keep]
    all_same = True
    for label in labels:
        btxt = (before / f"{label}.sass").read_text()
        brtxt = (before / f"{label}.res").read_text()
        for k, (o, n) in enumerate(pairs):
            report["map"][k]["matches"] += btxt.count(o) + brtxt.count(o)
            btxt = btxt.replace(o, n)
            brtxt = brtxt.replace(o, n)
        apath = after / f"{label}.sass"
        if not apath.exists():
            report["builds"].append({"label": label, "result": "MISSING after"})
            all_same = False
            continue
        braw = (before / f"{label}.sass").read_text()
        bk_orig, ak = kernels(braw), kernels(apath.read_text())
        br_orig, ar = resources((before / f"{label}.res").read_text()), resources((after / f"{label}.res").read_text())
        def norm(x):
            for o, n in pairs:
                x = x.replace(o, n)
            return x
        entries = [(orig, norm(orig), [norm(ln) for ln in lines], norm(br_orig.get(orig, ""))) for orig, lines in bk_orig.items()]
        row = {"label": label, "kernels": []}
        paired = set()
        for orig, name, b, bres in sorted(entries):
            a = ak.get(name)
            paired.add(name)
            br, ar_ = {name: bres}, ar
            ent = {"kernel": name, "before_kernel": orig}
            if b is None or a is None:
                ent["result"] = "UNPAIRED (only in " + ("after" if b is None else "before") + ")"
                all_same = False
            else:
                ent["instructions"] = sum(1 for x in a if not x.startswith("/*"))
                ent["sha256_before"] = hashlib.sha256("\n".join(b).encode()).hexdigest()
                ent["sha256_after"] = hashlib.sha256("\n".join(a).encode()).hexdigest()
                ent["res_before"], ent["res_after"] = bres, ar.get(name)
                same = b == a and bres == ar.get(name)
                ent["result"] = "IDENTICAL" if same else "DIFFERENT"
                if not same:
                    all_same = False
                    diffs = [i for i in range(min(len(a), len(b))) if a[i] != b[i]]
                    ent["first_diffs"] = [(i, b[i], a[i]) for i in diffs[:5]]
                    ent["len_before"], ent["len_after"] = len(b), len(a)
            row["kernels"].append(ent)
        for name in sorted(set(ak) - paired):
            row["kernels"].append({"kernel": name, "result": "UNPAIRED (only in after)"})
            all_same = False
        report["builds"].append(row)
    report["verdict"] = "SASS_IDENTICAL" if all_same and labels else "SASS_DIFFERENT"
    out.write_text(json.dumps(report, indent=1))
    for row in report["builds"]:
        for ent in row.get("kernels", []):
            print(f"{row['label']:11s} {ent['kernel']:60s} {ent['result']} {ent.get('instructions', '')}")
    for m in report["map"]:
        print(f"map {m['old']} -> {m['new']}: {m['matches']} matches")
    print(report["verdict"])


if __name__ == "__main__":
    main()
