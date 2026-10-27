import os
import re
import subprocess
import sys

so = sys.argv[1]
out = subprocess.run(["cuobjdump", "-sass", so], check=True, capture_output=True, text=True).stdout
funcs = re.split(r"\n\s+Function : ", out)
insn_re = re.compile(r"/\*[0-9a-fA-F]{4,}\*/")
direct_re = re.compile(r"\bLDG\.E\.128(?:\.STRONG\.GPU|\.CONSTANT)?\b")
bad = 0
counts = {"K1": 0, "K2": 0, "K3": 0}
for func in funcs[1:]:
    name = func.split("\n", 1)[0].strip()
    lines = [line for line in func.split("\n") if insn_re.search(line)]
    acq = [i for i, line in enumerate(lines) if "ACQBULK" in line]
    if "moe_combine" in name:
        if "ILb1E" not in name:
            continue
        kind = "K3"
        loads = [(i, line.strip()) for i, line in enumerate(lines)
                 if "LDG.E.128" in line or "LD.E.128" in line]
        pre = [(i, text) for i, text in loads if not acq or i < acq[0]]
        # One 16-byte norm-weight load is independent and is allowed before the wait.
        independent = 1 if len(loads) >= 16 else 0
        suspicious = pre[independent:] if len(pre) >= independent else pre[:0]
        bad += len(suspicious)
        counts[kind] += 1
        print(f"{kind} ACQ={acq[:1]} vec128={len(loads)} pre={len(pre)} independent_pre<={independent} "
              f"dependent_pre={len(suspicious)} {name[:110]}", flush=True)
        for _, text in suspicious[:8]:
            print("  SUSPECT " + text, flush=True)
        continue
    mm = re.search(r"moe_gemmILi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELb(\d)ELi(\d+)ELb(\d)ELb(\d)E", name)
    if not mm:
        continue
    nw, ks, rb, nt8, dsse, gated, minb, sfgen, adapt = mm.groups()
    kind = "K1" if gated == "1" else "K2"
    counts[kind] += 1
    loads = [(i, direct_re.search(line).group(0), line.strip()) for i, line in enumerate(lines)
             if direct_re.search(line)]
    xr = int(dsse) // 1024
    cpa = int(dsse) % 64 >= 16
    if xr:
        assert not cpa
        loads += [(i, "LDGSTS", line.strip()) for i, line in enumerate(lines) if "LDGSTS" in line]
    pre = [(i, k, text) for i, k, text in loads if not acq or i < acq[0]]
    nc = any(k.endswith("CONSTANT") for _, k, _ in loads)
    if kind == "K2":
        bad += len(pre) + int(nc)
    print(f"{kind} <{nw},{ks},{rb},{nt8},{dsse},{gated},{minb},{sfgen},{adapt}> "
          f"ACQ={acq[:1]} xloads={len(loads)} pre={len(pre)} nc={nc} kinds={sorted(set(k for _, k, _ in loads))}",
          flush=True)
    for _, _, text in pre[:8]:
        print("  PRE " + text, flush=True)
print(f"AUDIT counts={counts} dependent_pre_or_K2_nc={bad} globaltimer={'GLOBALTIMER' in out.upper()}", flush=True)
if not all(counts.values()) or bad or "GLOBALTIMER" in out.upper():
    sys.exit(1)
