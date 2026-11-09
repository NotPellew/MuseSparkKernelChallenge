"""Host behaviour v1 (8faf6202, two builds) vs v2 (one build): the main-build results must be equal, and only the
removed small build's entries and the renamed identities may differ.

usage: python3 -B compare_v1_v2.py <v1 adapted log dir> <v2 log dir> <out.json>
"""
import json
import sys
from pathlib import Path

v1, v2, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
rep = {}
f1 = json.loads((v1 / "fixtures_cpu.json").read_text())
f2 = json.loads((v2 / "fixtures_cpu.json").read_text())
J7_OLD = "J7 SMALL_T keeps (4, 32) with a comment that names no causal basis"
J7_NEW = "J7 one build: no SMALL_T, no SMALL_BLOCK_BOUNDS, no second define tuple, no deferred-release switch"
n1 = [r[0] for r in f1["results"]]
n2 = [J7_OLD if r[0] == J7_NEW else r[0] for r in f2["results"]]
rep["fixtures"] = {"count_v1": len(n1), "count_v2": len(n2), "same_names_same_order_except_J7": n1 == n2,
                   "all_ok_v1": all(r[1] for r in f1["results"]), "all_ok_v2": all(r[1] for r in f2["results"]),
                   "margins_equal": f1["margins"] == f2["margins"],
                   "detail_differences": [(x[0], x[2], y[2]) for x, y in zip(f1["results"], f2["results"]) if x[2] != y[2]]}
d1 = json.loads((v1 / "dryrun_probe_cpu.json").read_text())
d2 = json.loads((v2 / "dryrun_probe_cpu.json").read_text())
main_defects_1 = [d for d in d1["defects"] if d["build"] == "main"]
rep["dryrun"] = {
    "clean_main_equal": d1["clean"]["main"] == d2["clean"]["main"],
    "clean_builds_v1": sorted(d1["clean"]), "clean_builds_v2": sorted(d2["clean"]),
    "main_defects_equal": main_defects_1 == d2["defects"],
    "defects_v1": len(d1["defects"]), "defects_v2": len(d2["defects"]),
    "mixed_equal": d1["mixed"] == d2["mixed"],
    "caught_v2": d2.get("caught_at_main_bounds"),
    "sequence_v1": d1["path"]["sequence"][:2] + ["..."] + d1["path"]["sequence"][-3:], "sequence_v2": d2["path"]["sequence"],
    "defines_v1": d1["path"]["defines"], "defines_v2": d2["path"]["defines"], "names_v2": d2["path"]["names"],
    "path_problems_v2": d2["path_problems"],
}
ok = (rep["fixtures"]["same_names_same_order_except_J7"] and rep["fixtures"]["all_ok_v2"] and rep["fixtures"]["margins_equal"]
      and rep["dryrun"]["clean_main_equal"] and rep["dryrun"]["main_defects_equal"] and rep["dryrun"]["mixed_equal"])
rep["verdict"] = "MAIN-BUILD HOST BEHAVIOUR UNCHANGED" if ok else "DIFFERENT"
out.write_text(json.dumps(rep, indent=1, default=str))
print(json.dumps(rep, indent=1, default=str)[:5000])
