"""Which kernel-argument fields does the compiled code read? (constant bank 0 offsets in the SASS, MEASURED)

usage: python3 -B params_read.py <sass dir> <out.json>

On sm_90 the kernel's argument struct starts at c[0x0][0x210]. The field list below is muse_wgs::Params in declaration
order (wgs_common.cuh; the unused_* arrays expanded to the old field names they replace). Every c[0x0][X] operand in
each build's SASS is mapped to the field whose bytes contain X; offsets below 0x210 are driver constants.
"""
import json
import re
import sys
from pathlib import Path

FIELDS = [("wA", 8), ("sA", 8), ("gsA", 8), ("wB", 8), ("sB", 8), ("gsB", 8), ("lut", 8), ("normw", 8), ("wAf", 8),
          ("wBf", 8), ("wAu", 8), ("wBu", 8), ("wAn", 8), ("wBn", 8), ("wAs", 8), ("wBs", 8), ("xA", 8), ("xB", 8),
          ("xready", 8), ("doneAs", 8), ("mfl", 8), ("zero", 4), ("x", 8), ("topk_ids", 8), ("topk_w", 8), ("M", 4),
          ("lo", 4), ("nloc", 4), ("ctr", 8), ("doneA", 8), ("inter", 8), ("ybuf", 8), ("ss", 8), ("ss1", 8),
          ("out", 8), ("dbg", 8)]
UNUSED_NAMES = {"wA", "sA", "wB", "sB", "lut", "wAf", "wBf", "wAu", "wBu", "wAn", "wBn", "ctr", "doneA", "inter", "dbg"}
off, layout = 0x210, []
for name, size in FIELDS:
    off = (off + size - 1) // size * size
    layout.append((off, off + size, name))
    off += size
d = Path(sys.argv[1])
res = {"end_offset": hex(off), "builds": {}}
for f in sorted(d.glob("*.sass")):
    offs = {int(m.group(1), 16) for m in re.finditer(r"c\[0x0\]\[0x([0-9a-f]+)\]", f.read_text())}
    read = sorted({n for a, b, n in layout for o in offs if a <= o < b})
    res["builds"][f.stem] = {"fields_read": read, "unused_fields_read": sorted(set(read) & UNUSED_NAMES)}
res["never_read"] = [n for _, _, n in layout if all(n not in v["fields_read"] for v in res["builds"].values())]
res["verdict"] = "no unused_* field is read" if all(not v["unused_fields_read"] for v in res["builds"].values()) else "AN UNUSED FIELD IS READ"
Path(sys.argv[2]).write_text(json.dumps(res, indent=1))
print(json.dumps({"end": res["end_offset"], "never_read": res["never_read"], "verdict": res["verdict"]}, indent=1))
