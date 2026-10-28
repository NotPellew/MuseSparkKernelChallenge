"""np2d vs np2de on the judge toolchain (CUDA 13.0): did removing the empty asm("" ::: "memory") let any shared-memory
stage load move past a stage release? For every kernel function of the two fresh builds: identical SASS -> nothing
moved. Otherwise split the function at every release-type instruction (SYNCS.ARRIVE*, BAR.SYNC / BAR.ARV, WARPSYNC)
and compare the number of LDS / LDSM in each segment: a load that crossed a release changes two segment counts.
usage: python3 arrive_check.py <dirA (np2d)> <dirB (np2de)>"""
import glob
import os
import re
import subprocess
import sys

ANON = re.compile(r"_GLOBAL__N__[0-9a-f]{8}_")
REL = re.compile(r"\b(SYNCS\.ARRIVE\S*|BAR\.SYNC\S*|BAR\.ARV\S*|WARPSYNC\S*)")
LD = re.compile(r"\b(LDS\S*|LDSM\S*)\b")


def funcs(d):
    out = {}
    for so in glob.glob(os.path.join(d, "ext", "**", "*.so"), recursive=True):
        ext = re.sub(r"^np2[a-z]*_", "", os.path.basename(os.path.dirname(so)))
        txt = subprocess.run(["cuobjdump", "-sass", so], capture_output=True, text=True).stdout
        fn, ins = None, []
        for line in txt.splitlines():
            m = re.match(r"\s*Function : (\S+)", line)
            if m:
                if fn:
                    out[(ext, fn)] = ins
                fn, ins = ANON.sub("", m.group(1)), []
                continue
            m = re.match(r"\s*/\*[0-9a-f]{4,}\*/\s+(.*?);", line)
            if fn and m:
                ins.append(re.sub(r"\s+", " ", m.group(1)).strip())
        if fn:
            out[(ext, fn)] = ins
    return out


def segs(ins):
    out, n = [], 0
    for x in ins:
        if LD.search(x):
            n += 1
        if REL.search(x):
            out.append(n)
            n = 0
    out.append(n)
    return out


A, B = funcs(sys.argv[1]), funcs(sys.argv[2])
same = diff = 0
moved = []
for k in sorted(set(A) & set(B)):
    a, b = A[k], B[k]
    if a == b:
        same += 1
        continue
    diff += 1
    sa, sb = segs(a), segs(b)
    if sa != sb:
        moved.append((k, len(sa), len(sb), [i for i, (x, y) in enumerate(zip(sa, sb)) if x != y][:8]))
    print(f"differs: {k[0][:36]:36s} {k[1][:80]}  ins {len(a)} -> {len(b)}  release segments equal: {sa == sb}", flush=True)
print(f"functions compared: {same + diff} ({same} identical SASS, {diff} different); "
      f"load-count changes across releases: {len(moved)}; only in A: {len(set(A) - set(B))}, only in B: {len(set(B) - set(A))}")
for k, la, lb, idx in moved:
    print(f"  CHECK {k[0][:36]} {k[1][:80]} segments {la} vs {lb}, first differing segments {idx}")
print("ARRIVE CHECK", "OK (no stage load crossed a release)" if not moved else "INSPECT the listed functions")
