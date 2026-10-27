import subprocess, re, sys
CU="/usr/local/cuda-13.4/bin/cuobjdump"
def funcs(so):
    out = subprocess.run([CU, "-sass", so], capture_output=True, text=True).stdout
    d = {}; cur=None
    for ln in out.splitlines():
        m = re.match(r'\s*Function : (\S+)', ln)
        if m: cur=m.group(1); d[cur]=[]; continue
        if cur and re.search(r'/\*[0-9a-f]{4,}\*/', ln):
            # strip addresses and encodings, keep instruction text
            ins = re.sub(r'/\*[0-9a-f]+\*/', '', ln).strip()
            ins = re.sub(r'\s*/\* 0x[0-9a-f]+ \*/', '', ins).strip()
            if ins: d[cur].append(ins)
    return d
def res(so):
    out = subprocess.run([CU, "-res-usage", so], capture_output=True, text=True).stdout
    d={}; cur=None
    for ln in out.splitlines():
        m = re.match(r'\s*Function (\S+):', ln)
        if m: cur=m.group(1); continue
        if cur and 'REG:' in ln: d[cur]=re.sub(r'CONSTANT\[2\]:\d+','',ln.strip()); cur=None
    return d
E="/tmp/fix_o9i/ext"
so=lambda n: f"{E}/fx_{n}/fx_{n}.so"
comb = {"comb_csl2": ["sep_c1a","sep_sl2"], "comb_swv": ["sep_sl","sep_wv8","sep_wv9"]}
tot=0; bad=0
for c, seps in comb.items():
    cf, cr = funcs(so(c)), res(so(c))
    sepf={}; sepr={}
    for s in seps:
        sepf.update(funcs(so(s))); sepr.update(res(so(s)))
    print(c, "kernels comb", len(cf), "sep", len(sepf), "same set", set(cf)==set(sepf))
    for k in sorted(sepf):
        same = cf.get(k)==sepf[k]; rsame = cr.get(k)==sepr.get(k)
        tot+=1; bad += (not same) or (not rsame)
        print(("IDENT " if same else "DIFF  ")+("RES= " if rsame else "RES! ")+f"{len(sepf[k]):5d} {k}")
        if not rsame: print("   comb", cr.get(k), "\n   sep ", sepr.get(k))
# C1 sm_90 vs sm_90a
a, b = funcs(so("sep_c1")), funcs(so("sep_c1a"))
ra, rb = res(so("sep_c1")), res(so("sep_c1a"))
for k in sorted(a):
    print("c1 sm90 vs sm90a", "IDENT" if a[k]==b.get(k) else "DIFF", "RES=" if ra[k]==rb.get(k) else "RES!", k)
    tot+=1; bad += (a[k]!=b.get(k)) or (ra[k]!=rb.get(k))
print("TOTAL", tot, "BAD", bad)
