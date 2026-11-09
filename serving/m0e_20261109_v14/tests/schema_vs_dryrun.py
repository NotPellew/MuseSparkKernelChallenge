#!/usr/bin/env python3
"""v7: the stage 3 scorer's strict schemas against records the REAL probe code wrote (no fabricated record). Standard
library only; run after tests/dryrun_probe_cpu.py, which executes box/m0e_probe.py's build_fast, path_record, plant and
mixed_rec on CPU and saves their records (tests/out/dryrun_probe_cpu.json, written with the probe's own json default=str).
The path, the ten defect records (RESHAPE-V3: both iso1024 runs of the one build) and the mixed record must pass
box/m0e_score.py's path_schema, defects_schema(("main", "t32")) and mixed_schema with no violation, and each schema must still reject a mutated copy.
v14 REPORT ONLY: the dry run's decode_rows record passes decode_rows_schema() (the report's own schema), which rejects mutated copies.
What it cannot cover: item_meter, admission, the hook and the stage envelopes need CUDA (dryrun_probe_cpu.py's docstring);
their schemas rest on the probe's source alone.
  python3 -I -B serving/m0e_20261109_v14/tests/schema_vs_dryrun.py   -> tests/out/schema_vs_dryrun.log"""
import copy
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("m0e_score", HERE.parent / "box/m0e_score.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)
RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append(bool(cond))
    print(f"{'OK  ' if cond else 'FAIL'} {name}" + (f"  [{detail}]" if detail else ""), flush=True)


def main() -> int:
    status, rec, why = S.SC.load_json(HERE / "out/dryrun_probe_cpu.json")
    check("D0 the dry run's record exists and is strict JSON", status == "ok", why)
    if status != "ok":
        return 1
    cases = (("path", S.path_schema(), rec.get("path")), ("defects", S.defects_schema(("main", "t32")), rec.get("defects")),  # RESHAPE-V2
             ("mixed", S.mixed_schema(), rec.get("mixed")), ("decode_rows", S.decode_rows_schema(), rec.get("decode_rows")))  # v14
    for name, schema, val in cases:
        bad = schema.validate(val)
        check(f"D1 the probe's own {name} record passes the v7 schema", not bad, [m for _, _, m, _ in bad][:4])
    bad = {}
    m = copy.deepcopy(rec["defects"])
    m[0]["dose"]["moved"] = float("nan")
    bad["a nonfinite dose"] = S.defects_schema(("main", "t32")).validate(m)
    m = copy.deepcopy(rec["defects"])
    m[4]["row"] = 166
    bad["another planted row"] = S.defects_schema(("main", "t32")).validate(m)
    m = copy.deepcopy(rec["mixed"])
    m.pop("weight_pairing")
    bad["a mutant without its value"] = S.mixed_schema().validate(m)
    m = copy.deepcopy(rec["path"])
    m["sequence"][0][1] = 32.0
    bad["a float token count"] = S.path_schema().validate(m)
    m = copy.deepcopy(rec["decode_rows"])   # v14 REPORT ONLY: its own schema (report findings, never a verdict)
    m["t1"]["per_expert"]["excess"].pop()
    bad["31 instead of 32 per-expert T=1 excess values"] = S.decode_rows_schema().validate(m)
    m = copy.deepcopy(rec["decode_rows"])
    m["t8"]["T"] = 1
    bad["the T=8 row labelled T=1"] = S.decode_rows_schema().validate(m)
    for k, v in bad.items():
        check(f"D2 control: the same record with {k} is rejected", bool(v), [x[2] for x in v][:2])
    n = sum(RESULTS)
    print(f"M0E_SCHEMA_VS_DRYRUN {n}/{len(RESULTS)} OK")
    return 0 if n == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
