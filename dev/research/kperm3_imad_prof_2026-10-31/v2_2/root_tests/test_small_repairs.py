"""Root's bounded CPU disk/CLI delta proofs; fake tools are never hardware evidence."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
NEW = HERE.parent
OLD = NEW.parent / "v2"
sys.dont_write_bytecode = True


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def whole_chain(mode, patched):
    test = load("original_supervisor_fixtures", OLD / "tests/test_supervisor_v2.py")
    sb, v2, bind, _seal = test.sandbox()
    v2 = Path(v2)
    try:
        if patched:
            for name in ("kpip_supervisor.py", "prof_analyze_v2.py"):
                shutil.copyfile(NEW / name, v2 / name)
            py = Path(bind) / "fakepy"
            py.write_text(py.read_text().replace("#!/bin/bash\n", '#!/bin/bash\nif [[ "${1:-}" == "-I" ]]; then shift; fi\n', 1))
        smi = Path(bind) / "nvidia-smi"
        smi.write_text(smi.read_text().replace(
            'if "smi_fail" in os.environ.get("FAKE_MODE", ""): sys.exit(9)',
            'if "name,driver_version" not in " ".join(sys.argv):\n'
            '    if "end_fail" in os.environ.get("FAKE_MODE", ""): sys.exit(9)\n'
            '    if "post_seal_drift" in os.environ.get("FAKE_MODE", ""):\n'
            '        open(os.path.join(os.environ["SUP_DIR"], "prof_drv_v2.py"), "a").write("\\n# owned fake late drift\\n")'))
        manifest = v2 / "MD5SUMS"
        lines = []
        for line in manifest.read_text().splitlines():
            _digest, rel = line.split(None, 1)
            lines.append(hashlib.md5((v2 / rel).read_bytes()).hexdigest() + "  " + rel)
        manifest.write_text("\n".join(lines) + "\n")
        seal = hashlib.md5(manifest.read_bytes()).hexdigest()
        env = test.env_for(sb, str(v2), bind, seal, mode, {"KPIP_REDUCED": "1"})
        if patched:
            env["FX_DIR"] = str(HERE)
        run = subprocess.run([sys.executable, "-I", "-B", str(v2 / "kpip_supervisor.py")],
                             env=env, cwd=sb, capture_output=True, text=True, timeout=90)
        out = Path(sb) / "out"
        js = json.loads((out / "job_status.json").read_text())
        verdict = json.loads((out / "verdict.json").read_text())
        result = {"mode": mode, "patched": patched, "rc": run.returncode,
                  "last": run.stdout.strip().splitlines()[-1], "job": js["verdict"],
                  "json": verdict["status"], "terminal": verdict.get("terminal"),
                  "arm_list": js["arm_list"], "analysis_present": (out / "analysis.json").exists()}
        (HERE / (mode + ("_new" if patched else "_old") + ".log")).write_text(run.stdout + run.stderr)
        return result
    finally:
        shutil.rmtree(sb)


def main():
    # Real old/new main, fake tools and report data: reproduce the split, then require agreement.
    rows = [whole_chain("end_fail", False), whole_chain("end_fail", True),
            whole_chain("post_seal_drift", True), whole_chain("control", True)]
    assert rows[0]["rc"] == 3 and rows[0]["job"] == "INVALID" and rows[0]["json"] == "RAW_COLLECTED", rows[0]
    for row in rows[1:3]:
        assert row["rc"] == 3 and row["job"] == row["json"] == "INVALID" and row["terminal"] is True, row
        assert row["analysis_present"], row
    assert rows[3]["rc"] == 0 and rows[3]["job"] == rows[3]["json"] == "RAW_COLLECTED", rows[3]
    assert all(len(r["arm_list"]) == 3 for r in rows)
    # Production launcher refuses non-reduced mode before an output tree/import, even before sealing.
    e = dict(os.environ, KPIP_REDUCED="0", KPIP_V22_SEAL="0" * 32)
    refused = subprocess.run(["bash", str(NEW / "run_prof_v22.sh")], env=e, capture_output=True, text=True, timeout=5)
    assert refused.returncode == 3 and refused.stdout.strip().endswith("v22_requires_reduced"), refused.stdout
    # Preserve the existing real analyzer boundary negatives/controls on the new implementation.
    original = load("original_analyzer_tests", OLD / "tests/test_analyze_v2.py")
    original.fx = load("synthetic_v22_fixtures", HERE / "fixtures_v2.py")
    original.AN = str(NEW / "prof_analyze_v2.py")
    assert original.run() == 0
    def spread(rows):
        moe = [row for row in rows if row["kind"] == "moe"]
        moe[5]["gpu__time_duration.sum"] *= 1.05
        return rows

    def clocks(rows):
        for row in rows:
            if row["kind"] == "moe":
                row["sm__cycles_elapsed.avg.per_second"] *= 1.03
        return rows

    for label, arm, mutate in (("duration_spread", "B_L6F", spread),
                               ("clock_split", "B_L5wF", clocks)):
        setup = lambda tmp: original.build(tmp, per_arm={arm: {"rows_mut": mutate}})
        original.AN = str(OLD / "prof_analyze_v2.py")
        assert original.expect(label + "_old", 3, setup)
        original.AN = str(NEW / "prof_analyze_v2.py")
        assert original.expect(label + "_new", 0, setup, must=("DIAGNOSTIC ONLY",))
    (HERE / "results.json").write_text(json.dumps({"world": "CPU_FAKE_TOOLS_ONLY", "whole_chain": rows,
                                                 "reduced_refused": True, "legacy_analyzer_suite": "PASS"}, indent=2) + "\n")
    print("ROOT SMALL REPAIRS CPU PASS (fake tools; no CUDA or production release)")


if __name__ == "__main__":
    sys.path.insert(0, str(OLD / "tests"))
    main()
