"""For each moe_gemm kernel: LDL/STL positions vs HMMA (how many LDL/STL lie between the first and last HMMA of a
HMMA cluster = inside the MMA loop bodies)."""
import sys, subprocess, re
so = sys.argv[1]; pat = sys.argv[2] if len(sys.argv) > 2 else ""
sass = subprocess.run(["/usr/local/cuda-13.4/bin/cuobjdump", "-sass", so], capture_output=True, text=True).stdout
funcs = re.split(r"\n\s+Function : ", sass)
for f in funcs[1:]:
    name = f.split("\n", 1)[0]
    dem = subprocess.run(["c++filt", name], capture_output=True, text=True).stdout.strip()
    if "moe_gemm" not in dem or pat not in dem: continue
    lines = [l for l in f.split("\n") if re.search(r"/\*[0-9a-f]{4}\*/", l)]
    hm = [i for i, l in enumerate(lines) if "HMMA" in l]
    sp = [(i, "LDL" if "LDL" in l else "STL") for i, l in enumerate(lines) if "LDL" in l or "STL" in l]
    # HMMA clusters: gaps > 120 instructions split clusters
    cl = []
    for i in hm:
        if cl and i - cl[-1][1] <= 120: cl[-1][1] = i
        else: cl.append([i, i])
    inside = [(i, t) for i, t in sp if any(a <= i <= b for a, b in cl)]
    print(re.search(r"moe_gemm<(.*?)>", dem).group(1), "| HMMA clusters", [(a, b, sum(1 for h in hm if a <= h <= b)) for a, b in cl],
          "| spill ops inside clusters", inside, "| total", len(sp))
