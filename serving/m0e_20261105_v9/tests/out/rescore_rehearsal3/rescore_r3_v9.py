"""Rescore rehearsal 3's REAL receipts on a copy with v9's stage 2b scorer (v8's plus the sealed limits, Sol's v8 finding 3)
and compare its findings with v8's recorded rescore (serving/m0e_20261105_v8/tests/out/rescore_rehearsal3/rescore.json)
exactly, and with the originals (v7's record) as multisets; validate every JSON record against v9's strict schemas, so
the real arm records' caps (600.0 / 60.0 / 90.0) must pass the sealed limits. CPU only; the original receipts are only
read."""
import collections, hashlib, importlib.util, json, os, shutil, subprocess, sys
from pathlib import Path
REPO = Path("/home/yannic/Documents/Repos/MuseSparkKernelChallenge")
ORIG = REPO / "serving/m0e_20261105_v3/tests/out/local_rehearsal_3/results"
S = Path(os.environ["DEV_JOB_SCRATCH"]); OUT = Path(__file__).resolve().parent
ARMS = ("stock_a", "stock_b", "patched")
inv = lambda root: {str(p.relative_to(root)): hashlib.md5(p.read_bytes()).hexdigest() for p in sorted(root.rglob("*")) if p.is_file()}
before = inv(ORIG)
cp = S / "r3_v9"
if cp.exists():
    shutil.rmtree(cp)
shutil.copytree(ORIG, cp, symlinks=True)
sc = REPO / "serving/m0e_20261105_v9/box/stage2b_score.py"
log = [subprocess.run([sys.executable, "-I", "-B", str(sc), "arm", "--results", str(cp), "--arm", a], capture_output=True, text=True).returncode for a in ARMS]
log.append(subprocess.run([sys.executable, "-I", "-B", str(sc), "final", "--results", str(cp)], capture_output=True, text=True).returncode)
d = cp / "02b_tiny"
v9 = {a: [list(x) for x in json.loads((d / f"{a}.gate.json").read_text())["findings"]] for a in ARMS}
s9 = json.loads((d / "score.json").read_text()); v9["final"] = [list(x) for x in s9["findings"]]
v9 = json.loads(json.dumps(v9).replace(str(cp), str(ORIG)))
r8 = json.loads((REPO / "serving/m0e_20261105_v8/tests/out/rescore_rehearsal3/rescore.json").read_text())
r7 = json.loads((REPO / "serving/m0e_20261105_v7/tests/out/rescore_rehearsal3/rescore.json").read_text())
C = lambda l: collections.Counter(json.dumps(x) for x in l)
reloc = lambda f: f[0] == "client" and "is not STAGES.md's" in f[1]
cmp = {k: {"v9_equals_v8_exactly": v9[k] == r8["v8_findings"][k], "v9_minus_relocation_equals_original_as_multiset":
           C([x for x in v9[k] if not reloc(x)]) == C(r7["original"][k]), "n_original": len(r7["original"][k]), "n_v9": len(v9[k])}
       for k in ARMS + ("final",)}
spec = importlib.util.spec_from_file_location("s9", sc); S8 = importlib.util.module_from_spec(spec); spec.loader.exec_module(S8)
caps = {a: json.loads((ORIG / "02b_tiny" / a / "arm.json").read_text())["caps"] for a in ARMS}
sch = [("overlay.json", S8.overlay_schema()), ("handoff.json", S8.handoff_schema())] + [(f"{a}/arm.json", S8.arm_schema(a)) for a in ARMS] \
    + [(f"{a}/ids_{ld}.json", S8.ids_schema()) for a in ARMS for ld in ("c1", "c4")]
viol = {}
for rel, schema in sch:
    st, val, why = S8.SC.load_json(ORIG / "02b_tiny" / rel)
    viol[rel] = [m for _, _, m, _ in schema.validate(val)] if st == "ok" else [f"{st}: {why}"]
out = {"scorer_exits_arm_arm_arm_final": log, "label_v9": s9["verdict_label"], "label_v8": r8["label_v8"],
       "comparison": cmp, "schema_violation_count": sum(len(v) for v in viol.values()), "schema_violations": viol,
       "real_caps": caps, "sealed_limits": [S8.HEALTH_MIN_S, S8.HEALTH_MAX_S, S8.CLIENT_S, S8.STOP_S],
       "original_receipts_unchanged": inv(ORIG) == before, "files": len(before), "v9_findings": v9}
(OUT / "rescore.json").write_text(json.dumps(out, indent=1) + "\n")
ok = all(c["v9_equals_v8_exactly"] and c["v9_minus_relocation_equals_original_as_multiset"] for c in cmp.values()) \
    and out["schema_violation_count"] == 0 and out["original_receipts_unchanged"] and out["label_v9"] == out["label_v8"]
print(f"RESCORE_R3 {'OK' if ok else 'FAIL'}: {json.dumps({k: v for k, v in out.items() if k not in ('schema_violations', 'v9_findings')})}")
sys.exit(0 if ok else 1)
