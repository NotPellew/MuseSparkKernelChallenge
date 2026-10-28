"""Compare the compiled kernels of two fresh builds (np2b_build_sass.py): every CUDA extension .so (torch) and every
Triton cubin. Per extension: cuobjdump -sass, split per function, sha256 of each function's SASS; plus sha256 of each
embedded cubin (cuobjdump -xelf all). Extensions are matched by name with the candidate prefix (np2_ / np2b_) removed.
Kernels in an anonymous namespace are named after a hash of the source file's path (_GLOBAL__N__<8 hex>_), which
differs between build directories (np2_ / np2b_ names); that tag is normalized in names and SASS text before hashing.
usage: python3 sass_compare.py <dirA> <dirB> [out.json]"""
import glob, hashlib, json, os, re, subprocess, sys, tempfile


def sofiles(d):
    out = {}
    for so in glob.glob(os.path.join(d, "ext", "**", "*.so"), recursive=True):
        name = os.path.basename(os.path.dirname(so))
        out[re.sub(r"^np2[a-z]*_", "", name)] = so
    return out


ANON = re.compile(r"_GLOBAL__N__[0-9a-f]{8}_")   # anonymous-namespace tag: a hash of the .cu file's build path


def sass(so):
    txt = subprocess.run(["cuobjdump", "-sass", so], capture_output=True, text=True).stdout
    raw = txt
    txt = ANON.sub("_GLOBAL__N__<path>_", txt)
    sass.anon_tags = sorted(set(ANON.findall(raw)))
    funcs, cur, buf = {}, None, []
    for line in txt.splitlines():
        mm = re.match(r"\s*Function : (\S+)", line)
        if mm:
            if cur:
                funcs[cur] = hashlib.sha256("\n".join(buf).encode()).hexdigest()
            cur, buf = mm.group(1), []
        elif cur:
            buf.append(line)
    if cur:
        funcs[cur] = hashlib.sha256("\n".join(buf).encode()).hexdigest()
    return funcs


def cubins(so):
    with tempfile.TemporaryDirectory() as t:
        subprocess.run(["cuobjdump", "-xelf", "all", os.path.abspath(so)], cwd=t, capture_output=True)
        return sorted(hashlib.sha256(open(os.path.join(t, f), "rb").read()).hexdigest() for f in os.listdir(t))


def triton(d):
    """(function, SASS sha256) of every Triton cubin: a cubin's bytes also carry the source file path (line info)."""
    out = []
    for f in glob.glob(os.path.join(d, "triton", "**", "*.cubin"), recursive=True):
        out.extend(sass(f).items())
    return sorted(out)


a, b = sys.argv[1], sys.argv[2]
A, B = sofiles(a), sofiles(b)
res = {"common": {}, "only_a": sorted(set(A) - set(B)), "only_b": sorted(set(B) - set(A))}
allsame = True
for k in sorted(set(A) & set(B)):
    sa, sb = sass(A[k]), sass(B[k])
    ca, cb = cubins(A[k]), cubins(B[k])
    same_sass = sa == sb
    allsame &= same_sass
    res["common"][k] = {"functions": len(sa), "sass_identical": same_sass, "cubin_identical": ca == cb,
                        "sass_sha_of_all": hashlib.sha256(json.dumps(sa, sort_keys=True).encode()).hexdigest()}
    print(f"{k:60s} funcs {len(sa):3d}  SASS {'==' if same_sass else 'DIFF'}  cubin {'==' if ca == cb else 'differ'}", flush=True)
    if not same_sass:
        for f in sorted(set(sa) | set(sb)):
            if sa.get(f) != sb.get(f):
                print("   differs:", f[:120], flush=True)
ta, tb = triton(a), triton(b)
res["triton"] = {"a": len(ta), "b": len(tb), "identical_set": ta == tb}
print(f"triton kernels (SASS): A {len(ta)} B {len(tb)} identical set {ta == tb}", flush=True)
print("only in A:", res["only_a"], flush=True)
print("only in B:", res["only_b"], flush=True)
if len(sys.argv) > 3:
    json.dump(res, open(sys.argv[3], "w"), indent=1)
print("SASS COMPARE", "ALL COMMON EXTENSIONS IDENTICAL" if allsame and set(B) <= set(A) else "DIFFERENCES", flush=True)
