#!/usr/bin/env bash
# print SASS around an offset of one kernel in a torch-extension .so built on this box. usage: h200_sass_at.sh <so-glob> <func-substr> <hex-offset>
set -u
SO=$(ls -t $1 2>/dev/null | head -1); echo "so: $SO"
/usr/local/cuda/bin/cuobjdump -sass "$SO" > /tmp/sass_at.txt
python3 - "$2" "$3" <<'PY'
import re, sys
s = open('/tmp/sass_at.txt').read(); key, off = sys.argv[1], int(sys.argv[2], 16)
for f in re.split(r"\n\s+Function : ", s)[1:]:
    name = f.split("\n", 1)[0]
    if key not in name: continue
    print("==", name[:90])
    ins = [(int(a, 16), t.strip()) for a, t in re.findall(r"/\*([0-9a-f]{4,})\*/\s+([^;]*);", f)]
    for i, (a, t) in enumerate(ins):
        if off - 0x100 <= a <= off + 0x40: print(hex(a), ("<<<" if a == off else "   "), t[:120])
PY
