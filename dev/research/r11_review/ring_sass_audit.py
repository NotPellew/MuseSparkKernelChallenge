import re
import subprocess
import sys

out = subprocess.run(["cuobjdump", "-sass", sys.argv[1]], check=True, capture_output=True, text=True).stdout
bad = 0
seen = 0
for func in re.split(r"\n\s+Function : ", out)[1:]:
    name = func.split("\n", 1)[0].strip()
    mm = re.search(r"moe_gemmILi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELi(\d+)ELb(\d)E", name)
    if not mm or int(mm.group(5)) // 1024 < 2:
        continue
    seen += 1
    lines = [line.strip() for line in func.split("\n") if re.search(r"/\*[0-9a-fA-F]{4,}\*/", line)]
    named = [i for i, line in enumerate(lines)
             if re.search(r"\bBAR\.SYNC(?:\.\w+)*\s+(?:R\d+|(?:0x)?[1-9])", line)]
    waits = [i for i, line in enumerate(lines) if "DEPBAR" in line and "LDGDEPBAR" not in line]
    copies = [i for i, line in enumerate(lines) if "LDGSTS" in line]
    reads = [i for i, line in enumerate(lines) if "LDS.128" in line]
    previous = -1
    for bar in named:
        prior_waits = [i for i in waits if previous < i < bar]
        if not prior_waits:
            bad += 1
            print("MISSING WAIT BEFORE NAMED BAR", name[:100], lines[bar], flush=True)
            continue
        wait = prior_waits[-1]
        if any(wait < i < bar for i in reads):
            bad += 1
            print("VECTOR SHARED READ BETWEEN WAIT AND NAMED BAR", name[:100], flush=True)
        if lines[wait].startswith("@"):
            bad += 1
            print("PREDICATED WAIT", lines[wait], flush=True)
        previous = bar
    print("XR", mm.groups(), "named_bars", len(named), "waits", len(waits), "copies", len(copies), "vec_reads", len(reads), flush=True)
print("RING SASS SUMMARY kernels", seen, "errors", bad, flush=True)
sys.exit(1 if bad or seen == 0 else 0)
