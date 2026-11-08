"""Rescore rehearsal 3's REAL receipts on copies with v6's and v7's stage 2b scorers; compare with the original records.
v7: also validates every JSON record of the copy against v7's strict producer schemas, and records any violation.
CPU only; the original receipts are only read (their file inventory is md5-listed before and after)."""
import hashlib, json, os, shutil, subprocess, sys
from pathlib import Path
REPO = Path("/home/yannic/Documents/Repos/MuseSparkKernelChallenge")
ORIG = REPO / "serving/m0e_20261105_v3/tests/out/local_rehearsal_3/results"
S = Path(os.environ["DEV_JOB_SCRATCH"]); OUT = Path(os.environ["DEV_JOB_ARTIFACTS"]) / "rescore_r3"
OUT.mkdir(exist_ok=True)
ARMS = ("stock_a", "stock_b", "patched")
def inventory(root):
    return {str(p.relative_to(root)): hashlib.md5(p.read_bytes()).hexdigest() for p in sorted(root.rglob("*")) if p.is_file()}
def findings(results, src):
    d = results / "02b_tiny"
    out = {a: [list(x) for x in json.loads((d / f"{a}.gate.json").read_text())["findings"]] for a in ARMS}
    sc = json.loads((d / "score.json").read_text())
    out["final"] = [list(x) for x in sc["findings"]]
    out["_label"] = sc["verdict_label"]
    return json.loads(json.dumps(out).replace(str(results), str(src)))  # normalise the copy's path to the original's
before = inventory(ORIG)
orig = findings(ORIG, ORIG)
res = {"original": orig}
for v in ("v6", "v7"):
    cp = S / f"r3_{v}"
    if cp.exists():
        shutil.rmtree(cp)
    shutil.copytree(ORIG, cp, symlinks=True)
    sc = REPO / f"serving/m0e_20261105_{v}/box/stage2b_score.py"
    log = []
    for a in ARMS:
        r = subprocess.run([sys.executable, "-I", "-B", str(sc), "arm", "--results", str(cp), "--arm", a], capture_output=True, text=True)
        log.append(f"{v} arm {a}: exit {r.returncode} {r.stdout.strip()[-200:]}")
    r = subprocess.run([sys.executable, "-I", "-B", str(sc), "final", "--results", str(cp)], capture_output=True, text=True)
    log.append(f"{v} final: exit {r.returncode} {r.stdout.strip()[-200:]}")
    res[v] = findings(cp, ORIG)
    res[v + "_log"] = log
after = inventory(ORIG)
reloc = lambda f: f[0] == "client" and "is not STAGES.md's" in f[1]  # the copy's --save-ids path (known relocation)
summary = {"original_receipts_unchanged": before == after, "files": len(before)}
for k in ARMS + ("final",):
    o, f6, f7 = orig[k], res["v6"][k], res["v7"][k]
    summary[k] = {"original": len(o), "v6_copy": len(f6), "v7_copy": len(f7), "v7_equals_v6": f7 == f6,
                  "v7_minus_relocation_equals_original": [x for x in f7 if not reloc(x)] == o,
                  "package_findings_v7": [x[1] for x in f7 if x[0] == "package"],
                  "schema_findings_v7": [x[1] for x in f7 if x[0] in ("schema", "listing") or ": arm.json: " in x[1]],
                  "new_in_v7_vs_original": [x[1][:160] for x in f7 if x not in o and not reloc(x)]}
summary["label_v7"] = res["v7"]["_label"]; summary["label_original"] = orig["_label"]
import importlib.util
spec = importlib.util.spec_from_file_location("s7", REPO / "serving/m0e_20261105_v7/box/stage2b_score.py")
S7 = importlib.util.module_from_spec(spec); spec.loader.exec_module(S7)
d0 = ORIG / "02b_tiny"
sch = [("overlay.json", S7.overlay_schema()), ("handoff.json", S7.handoff_schema())] + \
      [(f"{a}/arm.json", S7.arm_schema(a)) for a in ARMS] + [(f"{a}/ids_{ld}.json", S7.ids_schema()) for a in ARMS for ld in ("c1", "c4")]
viol = {}
for rel, schema in sch:
    st, val, why = S7.SC.load_json(d0 / rel)
    viol[rel] = [m for _, _, m, _ in schema.validate(val)] if st == "ok" else [f"{st}: {why}"]
summary["v7_schema_violations_on_real_records"] = viol
summary["v7_schema_violation_count"] = sum(len(v) for v in viol.values())
(OUT / "rescore.json").write_text(json.dumps({"summary": summary, **res}, indent=1) + "\n")
print(json.dumps(summary, indent=1))
