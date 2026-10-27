"""CPU-only: build the board module (cand's _build_ext, the variants its prepare compiles) of two candidate files for
sm_90a and compare the SASS of every compiled function (addresses stripped). Used for r20 fb: the PT-branch fence edit
must leave every compiled board kernel bit-identical (no compiled variant sets PT).
usage: OKC_NOLOCK=1 dev/gpurun .venv-judge/bin/python r20/rev/board_sass_diff.py <a.py> <b.py>"""
import glob
import os
import re
import subprocess
import sys

CUO = os.environ.get("CUDA_HOME", "/usr/local/cuda-13.4") + "/bin/cuobjdump"
HERE = os.path.dirname(os.path.abspath(__file__))


def build(path):
    code = (
        "import importlib.util, os, sys, glob\n"
        f"sys.path.insert(0, {os.path.dirname(os.path.dirname(HERE))!r})\n"
        "os.environ['MOE_ARCH'] = '9.0'\n"
        f"spec = importlib.util.spec_from_file_location('cand', {path!r})\n"
        "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
        "m._build_ext()\n"
        "print('EXTNAME', m._EXT.__name__)\n")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    name = [l.split()[1] for l in r.stdout.splitlines() if l.startswith("EXTNAME")]
    if not name:
        sys.exit("build failed for %s:\n%s" % (path, r.stderr[-3000:]))
    so = glob.glob(f"/tmp/{name[0]}/*.so")
    return name[0], so[0]


def sass(so):
    txt = subprocess.run([CUO, "-sass", so], capture_output=True, text=True).stdout
    funcs, cur = {}, None
    for line in txt.splitlines():
        m = re.match(r"\s*Function : (\S+)", line)
        if m:
            cur = m.group(1)
            funcs[cur] = []
            continue
        if cur and re.search(r"/\*[0-9a-f]{4}\*/", line):
            ins = re.sub(r"/\*[0-9a-f]{4,}\*/", "", line.split(";")[0]).strip()
            funcs[cur].append(re.sub(r"\s+", " ", ins))
    return funcs


def main():
    a, b = sys.argv[1], sys.argv[2]
    (na, sa), (nb, sb) = build(a), build(b)
    fa, fb = sass(sa), sass(sb)
    print(f"{a}: {na} {len(fa)} functions; {b}: {nb} {len(fb)} functions")
    same = diff = 0
    for k in sorted(set(fa) | set(fb)):
        if fa.get(k) == fb.get(k):
            same += 1
        else:
            diff += 1
            print("DIFF", k[:120], len(fa.get(k, [])), len(fb.get(k, [])))
    print(f"identical {same}, different {diff}")
    print("BOARD SASS IDENTICAL" if diff == 0 and same > 0 else "BOARD SASS DIFFERS")


if __name__ == "__main__":
    main()
