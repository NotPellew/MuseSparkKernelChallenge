import sys, subprocess, re, collections
so, pat = sys.argv[1], sys.argv[2]
sass = subprocess.run(["/usr/local/cuda-13.4/bin/cuobjdump", "-sass", so], capture_output=True, text=True).stdout
for f in re.split(r"\n\s+Function : ", sass)[1:]:
    name = f.split("\n", 1)[0]
    dem = subprocess.run(["c++filt", name], capture_output=True, text=True).stdout.strip()
    if "moe_gemm" not in dem or pat not in dem: continue
    lines = [l for l in f.split("\n") if re.search(r"/\*[0-9a-f]{4}\*/", l)]
    hm = [i for i, l in enumerate(lines) if "HMMA" in l]
    cl = []
    for i in hm:
        if cl and i - cl[-1][1] <= 120: cl[-1][1] = i
        else: cl.append([i, i])
    for a, b in cl:
        h = collections.Counter()
        for l in lines[a - 30:b + 30]:
            m = re.search(r"\*/\s+(@!?U?P\w+\s+)?([A-Z0-9_]+)(\.[A-Z0-9_.]+)?", l)
            if m: h[m.group(2)] += 1
        print(re.search(r"moe_gemm<(.*?)>", dem).group(1), f"cluster {a}-{b} ({b-a} instr, {sum(1 for x in hm if a<=x<=b)} HMMA)")
        print("   ", sorted(h.items(), key=lambda x: -x[1])[:25])
