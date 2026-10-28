"""Count proxy-fence machine instructions per extension in two fresh builds (np2b_build_sass.py dirs): MEMBAR.ALL.CTA and
FENCE.VIEW.ASYNC.S (the lowering of fence.proxy.async.shared::cta), per kernel function, A vs B.
usage: python3 fence_count.py <dirA> <dirB>"""
import glob, os, re, subprocess, sys
ANON = re.compile(r"_GLOBAL__N__[0-9a-f]{8}_")


def counts(d):
    out = {}
    for so in glob.glob(os.path.join(d, "ext", "**", "*.so"), recursive=True):
        ext = re.sub(r"^np2[bc]_", "", os.path.basename(os.path.dirname(so)))
        txt = subprocess.run(["cuobjdump", "-sass", so], capture_output=True, text=True).stdout
        fn = None
        for line in txt.splitlines():
            m = re.match(r"\s*Function : (\S+)", line)
            if m:
                fn = ANON.sub("", m.group(1))[:90]
                continue
            if fn and ("FENCE.VIEW.ASYNC.S" in line or "MEMBAR.ALL.CTA" in line):
                k = (ext[:40], fn, "FENCE.VIEW.ASYNC.S" if "FENCE.VIEW" in line else "MEMBAR.ALL.CTA")
                out[k] = out.get(k, 0) + 1
    return out


A, B = counts(sys.argv[1]), counts(sys.argv[2])
tot = {}
for k in sorted(set(A) | set(B)):
    a, b = A.get(k, 0), B.get(k, 0)
    tot.setdefault((k[0], k[2]), [0, 0])
    tot[(k[0], k[2])][0] += a
    tot[(k[0], k[2])][1] += b
    if a != b:
        print(f"{k[0]:40s} {k[2]:20s} A {a:3d} B {b:3d}  {k[1]}")
print("--- totals per extension (A / B):")
for (e, kind), (a, b) in sorted(tot.items()):
    print(f"{e:40s} {kind:20s} {a:4d} / {b:4d}")
print("FENCE COUNT DONE")
