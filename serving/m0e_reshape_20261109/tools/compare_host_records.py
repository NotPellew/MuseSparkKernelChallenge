"""Host-behaviour comparison of the baseline (v12 tests, pre-reshape tree) and adapted (this packet, reshaped tree) runs.

usage: python3 -B compare_host_records.py <baseline log dir> <adapted log dir> <out.json>

1. fixtures: the same check names (one J4 label reworded by the adaptation is mapped), every result OK in both, the
   same detail strings except where they print an extension name or a path;
2. dry run: the records are compared field by field; every value must be equal except the path record's names,
   defines and cuda_sha256 (the renames) and the elapsed seconds.
"""
import json
import sys
from pathlib import Path

b, a, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
rep = {}
fb = json.loads((b / "fixtures_cpu.json").read_text())
fa = json.loads((a / "fixtures_cpu.json").read_text())
J4_OLD = "J4 every M0d license, NOTICE and attribution line is retained verbatim (trailing spaces trimmed)"
J4_NEW = "J4 every M0d license, NOTICE and attribution line is retained verbatim (trailing spaces trimmed; 4 reworded notice lines in their new form)"
nb = [r[0] for r in fb["results"]]
na = [J4_OLD if r[0] == J4_NEW else r[0] for r in fa["results"]]
rep["fixtures"] = {
    "count_baseline": len(nb), "count_adapted": len(na), "same_names_same_order": nb == na,
    "all_ok_baseline": all(r[1] for r in fb["results"]), "all_ok_adapted": all(r[1] for r in fa["results"]),
    "detail_differences": [(x[0], x[2], y[2]) for x, y in zip(fb["results"], fa["results"]) if x[2] != y[2]],
    "margins_equal": fb["margins"] == fa["margins"],
}
db = json.loads((b / "dryrun_probe_cpu.json").read_text())
da = json.loads((a / "dryrun_probe_cpu.json").read_text())
diffs = []


def walk(x, y, path):
    if isinstance(x, dict) and isinstance(y, dict):
        for k in sorted(set(x) | set(y)):
            walk(x.get(k, "<missing>"), y.get(k, "<missing>"), path + [k])
    elif isinstance(x, list) and isinstance(y, list) and len(x) == len(y):
        for i, (u, v) in enumerate(zip(x, y)):
            walk(u, v, path + [i])
    elif x != y:
        diffs.append((path, x, y))


walk(db, da, [])
expected = [d for d in diffs if d[0][:2] in (["path", "names"], ["path", "defines"], ["path", "cuda_sha256"]) or d[0] == ["seconds"]]
unexpected = [d for d in diffs if d not in expected]
rep["dryrun"] = {"differences": len(diffs), "expected_rename_or_time": [(".".join(map(str, p)), x, y) for p, x, y in expected],
                 "unexpected": [(".".join(map(str, p)), x, y) for p, x, y in unexpected],
                 "sequence_equal": db["path"]["sequence"] == da["path"]["sequence"]}
rep["verdict"] = "SAME HOST BEHAVIOUR" if (rep["fixtures"]["same_names_same_order"] and rep["fixtures"]["all_ok_adapted"]
                                           and rep["fixtures"]["margins_equal"] and not unexpected) else "DIFFERENT"
out.write_text(json.dumps(rep, indent=1, default=str))
print(json.dumps(rep, indent=1, default=str)[:4000])
