"""Rescore rehearsal 3's REAL receipts on a copy with v8's stage 2b scorer (byte-identical to v7's) and compare its findings
with v7's recorded rescore (serving/m0e_20261105_v7/tests/out/rescore_rehearsal3/rescore.json) and the originals, as
multisets; validate every JSON record against v8's strict schemas. CPU only; the original receipts are only read."""
import collections, hashlib, importlib.util, json, os, shutil, subprocess, sys
from pathlib import Path
REPO = Path("/home/yannic/Documents/Repos/MuseSparkKernelChallenge")
ORIG = REPO / "serving/m0e_20261105_v3/tests/out/local_rehearsal_3/results"
S = Path(os.environ["DEV_JOB_SCRATCH"]); OUT = Path(__file__).resolve().parent
ARMS = ("stock_a", "stock_b", "patched")
inv = lambda root: {str(p.relative_to(root)): hashlib.md5(p.read_bytes()).hexdigest() for p in sorted(root.rglob("*")) if p.is_file()}
before = inv(ORIG)
cp = S / "r3_v8"
if cp.exists():
    shutil.rmtree(cp)
shutil.copytree(ORIG, cp, symlinks=True)
sc = REPO / "serving/m0e_20261105_v8/box/stage2b_score.py"
log = [subprocess.run([sys.executable, "-I", "-B", str(sc), "arm", "--results", str(cp), "--arm", a], capture_output=True, text=True).returncode for a in ARMS]
log.append(subprocess.run([sys.executable, "-I", "-B", str(sc), "final", "--results", str(cp)], capture_output=True, text=True).returncode)
d = cp / "02b_tiny"
v8 = {a: [list(x) for x in json.loads((d / f"{a}.gate.json").read_text())["findings"]] for a in ARMS}
s8 = json.loads((d / "score.json").read_text()); v8["final"] = [list(x) for x in s8["findings"]]
v8 = json.loads(json.dumps(v8).replace(str(cp), str(ORIG)))
r7 = json.loads((REPO / "serving/m0e_20261105_v7/tests/out/rescore_rehearsal3/rescore.json").read_text())
C = lambda l: collections.Counter(json.dumps(x) for x in l)
reloc = lambda f: f[0] == "client" and "is not STAGES.md's" in f[1]
cmp = {k: {"v8_equals_v7_exactly": v8[k] == r7["v7"][k], "v8_minus_relocation_equals_original_as_multiset":
           C([x for x in v8[k] if not reloc(x)]) == C(r7["original"][k]), "n_original": len(r7["original"][k]), "n_v8": len(v8[k])}
       for k in ARMS + ("final",)}
spec = importlib.util.spec_from_file_location("s8", sc); S8 = importlib.util.module_from_spec(spec); spec.loader.exec_module(S8)
sch = [("overlay.json", S8.overlay_schema()), ("handoff.json", S8.handoff_schema())] + [(f"{a}/arm.json", S8.arm_schema(a)) for a in ARMS] \
    + [(f"{a}/ids_{ld}.json", S8.ids_schema()) for a in ARMS for ld in ("c1", "c4")]
viol = {}
for rel, schema in sch:
    st, val, why = S8.SC.load_json(ORIG / "02b_tiny" / rel)
    viol[rel] = [m for _, _, m, _ in schema.validate(val)] if st == "ok" else [f"{st}: {why}"]
out = {"scorer_exits_arm_arm_arm_final": log, "label_v8": s8["verdict_label"], "label_v7": r7["summary"]["label_v7"],
       "comparison": cmp, "schema_violation_count": sum(len(v) for v in viol.values()), "schema_violations": viol,
       "original_receipts_unchanged": inv(ORIG) == before, "files": len(before), "v8_findings": v8}
(OUT / "rescore.json").write_text(json.dumps(out, indent=1) + "\n")
ok = all(c["v8_equals_v7_exactly"] and c["v8_minus_relocation_equals_original_as_multiset"] for c in cmp.values()) \
    and out["schema_violation_count"] == 0 and out["original_receipts_unchanged"] and out["label_v8"] == out["label_v7"]
print(f"RESCORE_R3 {'OK' if ok else 'FAIL'}: {json.dumps({k: v for k, v in out.items() if k not in ('schema_violations', 'v8_findings')})}")
sys.exit(0 if ok else 1)
