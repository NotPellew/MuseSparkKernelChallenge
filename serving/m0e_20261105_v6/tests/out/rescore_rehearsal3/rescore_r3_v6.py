"""Rescore rehearsal 3's REAL receipts on copies with v5's and v6's stage 2b scorers; compare with the original records.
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
for v in ("v5", "v6"):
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
    o, f5, f6 = orig[k], res["v5"][k], res["v6"][k]
    summary[k] = {"original": len(o), "v5_copy": len(f5), "v6_copy": len(f6), "v6_equals_v5": f6 == f5,
                  "v6_minus_relocation_equals_original": [x for x in f6 if not reloc(x)] == o,
                  "package_findings_v6": [x[1] for x in f6 if x[0] == "package"],
                  "new_in_v6_vs_original": [x[1][:160] for x in f6 if x not in o and not reloc(x)]}
summary["label_v6"] = res["v6"]["_label"]; summary["label_original"] = orig["_label"]
(OUT / "rescore.json").write_text(json.dumps({"summary": summary, **res}, indent=1) + "\n")
print(json.dumps(summary, indent=1))
