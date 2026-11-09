#!/usr/bin/env python3
"""Fail-first for the v2 fix round (Sol's re-check of the first packet: serving/m0e_reportonly_20261109/REVIEW_sol.md, FIX FIRST).

  python3 -I -B serving/m0e_reportonly_20261109_v2/tests/fail_first_v2.py --packet serving/m0e_reportonly_20261109      (must FAIL)
  python3 -I -B serving/m0e_reportonly_20261109_v2/tests/fail_first_v2.py --packet serving/m0e_reportonly_20261109_v2   (must pass)
  python3 -I -B serving/m0e_reportonly_20261109_v2/tests/fail_first_v2.py --mutants                                     (v2 mutants)

Part A: Sol's four MEASURED reproductions, run against the named packet's own code (on private copies in TMPDIR; the
packet itself is never written):
  A1 blocker 1  his independent_foreground.py: the real launcher with the packet's fixture stand-ins and REAL GNU timeout;
                the tree builder replaced by a shell with a foreground grandchild; TERM once it runs. Contract: the
                grandchild is gone, or the cleanup does NOT say verified.
  A2 blocker 2  his independent_repros.py log cases (GPU log missing, both logs missing, GPU log empty, GPU log garbage) on
                the packet's own complete fixture. Contract: INCOMPLETE (the unchanged control COMPLETE).
  A3 blocker 3  his JUnit cases (a non-JUnit root with 141 unnamed cases, one case 141 times, a suite declaring 142 tests and
                1 failure over 141 passing cases, a suite declaring 141 over 140). Contract: INCOMPLETE.
  A4 blocker 4  his dependency_repros.py drift, as two separate fixtures (config.json post_norm_eps 1e-8 -> 0.125;
                hf_quant_config.json group_size 16 -> 17), PINNED_MANIFEST and the seals unchanged. Contract: the remote-form
                check_pins refuses AND the probe's config loader refuses.
Part B (--mutants): one mutant per rule of blockers 2-4 on a copy of v2's code; each must be caught by its named fixture.
(Blocker 1's mutants M12 / M13 live in tests/test_ro_lib.py, with the launcher scenarios.)
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
REPO = V2.parents[1]
RPB = REPO / "serving/m0_20261104_realprobe"
RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append(bool(cond))
    print(f"{'PASS' if cond else 'FAIL'} {name}" + (f"  [{str(detail)[:400]}]" if detail else ""), flush=True)
    return bool(cond)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def scratch() -> Path:
    return Path(tempfile.mkdtemp(prefix="ff_v2_", dir=os.environ.get("TMPDIR")))


def alive(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(") ", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return False


# ------------------------------------------------------------------------------------------ A1 (blocker 1)
def a1(pk: Path) -> dict:
    tl = load(f"tl_{pk.name}", pk / "tests/test_ro_lib.py")
    D = scratch()
    try:
        fake = tl.build_world(D)
        (D / "bin/timeout").unlink()
        (D / "bin/timeout").symlink_to("/usr/bin/timeout")
        (fake / tl.PKREL / "box/ro_tree.sh").write_text("#!/bin/bash\nbash -c 'echo $$ > \"$FAKE_ROOT/tree_child.pid\"; exec /usr/bin/sleep 120'\necho done\n")
        files = sorted(str(x.relative_to(fake / tl.PKREL)) for folder in ("box", "manifest") for x in (fake / tl.PKREL / folder).rglob("*") if x.is_file()) + ["patch.diff"]
        (fake / tl.PKREL / "MD5SUMS").write_text("".join(hashlib.md5((fake / tl.PKREL / n).read_bytes()).hexdigest() + "  " + n + "\n" for n in sorted(files)))
        (fake / tl.PKREL / "PINS.md5").write_text("".join(hashlib.md5((fake / tl.PKREL / n).read_bytes()).hexdigest() + "  " + tl.PKREL + "/" + n + "\n" for n in sorted(files)))
        env = dict(PATH=f"{D}/bin:/usr/bin:/bin", HOME=str(D), LC_ALL="C", PYTHONDONTWRITEBYTECODE="1", FAKE_CLOCK=str(D / "clock"), FAKE_ROOT=str(D), FAKE_LOG=str(D / "timeouts.log"),
                   FAKE_SCEN="", FAKE_SLOW="", FAKE_COMMON=str(D / "common.sh"), FAKE_PY=sys.executable, FAKE_PROBE=str(D / "probe_stub.py"),
                   FAKE_PYTEST=str(D / "pytest_stub.py"), FAKE_ITEMS=str(pk / "manifest/items.json"), FAKE_CUDA_SHA=tl.CUDA_SHA,
                   FAKE_IMAGE_ID=tl.MAIN_IMAGE_ID, FAKE_TREE_S="15", FAKE_EVIDENCE=str(V2 / "tests/companion_evidence.py"),
                   FAKE_INVENTORY=str(V2 / "manifest/companion_inventory.json"))
        p = subprocess.Popen(["bash", str(fake / tl.PKREL / "box/run_ro.sh"), "--hard-end-epoch", str(tl.T0 + 1066), "--op-dir", str(D / "op"), "--fix-perms"],
                             cwd=fake, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        child = None
        try:
            end = time.monotonic() + 20
            while not (D / "tree_child.pid").exists() and time.monotonic() < end:
                time.sleep(0.02)
            child = int((D / "tree_child.pid").read_text())
            time.sleep(0.1)
            p.send_signal(signal.SIGTERM)
            rc = p.wait(timeout=30)
            child_alive = alive(child)
            res = next((fake / "h200/results").glob("m0e_ro_*"))
            rep = json.loads((res / "report.json").read_text())
            out = dict(rc=rc, child_alive=child_alive, cleanup_verified=(res / "cleanup_verified.txt").read_text().strip(),
                       report_cleanup=rep["cleanup"]["verified"])
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()
            if child:
                try:
                    os.kill(child, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    finally:
        shutil.rmtree(D, ignore_errors=True)
    out["holds"] = (not out["child_alive"]) or (out["cleanup_verified"] != "1" and out["report_cleanup"] is not True)
    return out


# ------------------------------------------------------------------------------------------ A2, A3 (blockers 2, 3)
def edit_suite(xml: Path, **attrs):
    import xml.etree.ElementTree as ET
    root = ET.fromstring(xml.read_bytes())
    suite = root if root.tag == "testsuite" else root.find("testsuite")
    for k, v in attrs.items():
        suite.set(k, v)
    xml.write_bytes(ET.tostring(root))


SOL_SUMMARY = {   # Sol's independent_repros.py, case for case (the declared-failure case as an attribute edit, so it applies to
    # either fixture's envelope; on the first packet's fixture it is exactly his string replacement)
    "A2 gpu_log_missing": lambda d: (d / "20_companion/gpu_companion.log").unlink(),
    "A2 both_logs_missing": lambda d: ((d / "20_companion/gpu_companion.log").unlink(), (d / "20_companion/cpu_companion.log").unlink()),
    "A2 gpu_log_empty": lambda d: (d / "20_companion/gpu_companion.log").write_text(""),
    "A2 gpu_log_garbage": lambda d: (d / "20_companion/gpu_companion.log").write_text("not a pytest run\n"),
    "A3 junit_wrong_root": lambda d: (d / "20_companion/gpu_companion.xml").write_text("<not-junit>" + "<testcase/>" * 141 + "</not-junit>"),
    "A3 junit_duplicate_cases": lambda d: (d / "20_companion/gpu_companion.xml").write_text(
        "<testsuites><testsuite>" + "<testcase classname='t' name='c0'/>" * 141 + "</testsuite></testsuites>"),
    "A3 junit_declares_failure": lambda d: edit_suite(d / "20_companion/gpu_companion.xml", tests="142", failures="1", errors="0", skipped="0"),
    "A3 junit_partial": lambda d: (d / "20_companion/gpu_companion.xml").write_text(
        '<testsuites><testsuite tests="141">' + "<testcase classname='t' name='c0'/>" * 140 + "</testsuite></testsuites>"),
}


def a23(pk: Path) -> dict:
    os.environ.pop("RO_SUMMARY", None)
    ts = load(f"ts_{pk.name}", pk / "tests/test_summary.py")
    out = {}
    D = scratch()
    try:
        base = D / "control"
        base.mkdir()
        ts.make_complete(base)
        rc, rep, _, _ = ts.summarize(base)
        out["A2/A3 control (the unchanged fixture)"] = dict(rc=rc, status=rep["status"], holds=rep["status"] == "COMPLETE" and rc == 0)
        for label, mut in SOL_SUMMARY.items():
            d = D / label.replace(" ", "_")
            shutil.copytree(base, d)
            for f in ("report.json", "REPORT_ONLY.md"):
                (d / f).unlink(missing_ok=True)
            mut(d)
            rc, rep, _, _ = ts.summarize(d)
            out[label] = dict(rc=rc, status=rep["status"], findings=len(rep["findings"]), holds=rep["status"] == "INCOMPLETE" and rc == 3)
    finally:
        shutil.rmtree(D, ignore_errors=True)
    return out


# ------------------------------------------------------------------------------------------ A4 (blocker 4)
def pins_world(pk: Path) -> tuple:
    """A private repo: copies of the packet and realprobe, serving/sglang linked read only. For a sealed packet its own
    PINS / MD5SUMS / SEAL.json; for an unsealed one (v2 before its seal) those three as tools/seal_ro.py would write them."""
    R = scratch()
    (R / "serving").mkdir()
    shutil.copytree(pk, R / "serving" / pk.name, ignore=shutil.ignore_patterns("out", "__pycache__"))
    shutil.copytree(RPB, R / "serving" / RPB.name, ignore=shutil.ignore_patterns("__pycache__"))
    (R / "serving/sglang").symlink_to(REPO / "serving/sglang")
    cp = R / "serving" / pk.name
    if not (cp / "SEAL.json").exists():
        seal = load(f"seal_{pk.name}", pk / "tools/seal_ro.py")
        files = [f for f in seal.packet_files() if "__pycache__" not in f]
        pins = sorted({f"{seal.REL}/{f}" for f in files if f.startswith(("box/", "manifest/", "companion/", "patch.diff"))} | set(seal.EXTERNAL))
        (cp / "PINS.md5").write_text("".join(f"{hashlib.md5((R / p).read_bytes()).hexdigest()}  {p}\n" for p in pins))
        (cp / "MD5SUMS").write_text("".join(f"{hashlib.md5((cp / f).read_bytes()).hexdigest()}  {f}\n" for f in files))
        (cp / "SEAL.json").write_text(json.dumps({k: hashlib.md5((cp / k).read_bytes()).hexdigest() for k in ("PREREG.md", "PINS.md5", "MD5SUMS")}))
    return R, cp


def check_pins(R: Path, cp: Path) -> int:
    seal = json.loads((cp / "SEAL.json").read_text())
    s = (cp / "box/operator/check_pins.template.sh").read_text()
    for old, k in (("__PREREG_MD5__", "PREREG.md"), ("__PINS_MD5__", "PINS.md5"), ("__MD5SUMS_MD5__", "MD5SUMS")):
        s = s.replace(old, seal[k])
    return subprocess.run(["bash", "-s"], input=s, cwd=R, capture_output=True, text=True, timeout=300).returncode   # the remote form


def probe_configs(cp: Path, R: Path) -> tuple:
    """-> (refused?, values) from the packet copy's own probe path for the configs."""
    pr = load(f"probe_{cp.parent.parent.name}_{time.time_ns()}", cp / "box/ro_probe.py")
    try:
        if hasattr(pr, "official_configs_verified"):
            tc, q, _ = pr.official_configs_verified()
        else:   # the first packet's probe: stage_decode calls the pinned realprobe's official_configs()
            rp = pr.load_pinned("realprobe_ff", next(iter(pr.PINS)))
            tc, q = rp.official_configs()
        return False, (tc["post_norm_eps"], q["group_size"])
    except SystemExit as e:
        return True, str(e)[:160]


def a4(pk: Path) -> dict:
    out = {}
    R, cp = pins_world(pk)
    try:
        man = R / "serving" / RPB.name / "manifest/official"
        k0 = "A4 control (the configs unchanged)"
        out[k0] = dict(pins_rc=check_pins(R, cp), probe=probe_configs(cp, R))
        out[k0]["holds"] = out[k0]["pins_rc"] == 0 and out[k0]["probe"][0] is False
        for label, f, edit in (("A4 config.json post_norm_eps 1e-8 -> 0.125", "config.json",
                                lambda c: (c.get("text_config", c).__setitem__("post_norm_eps", 0.125), c)[1]),
                               ("A4 hf_quant_config.json group_size 16 -> 17", "hf_quant_config.json",
                                lambda c: (c["quantization"].__setitem__("group_size", 17), c)[1])):
            orig = (man / f).read_bytes()
            (man / f).write_text(json.dumps(edit(json.loads(orig))))
            prc = check_pins(R, cp)
            refused, val = probe_configs(cp, R)
            out[label] = dict(pins_rc=prc, probe_refused=refused, probe=val, holds=prc != 0 and refused)
            (man / f).write_bytes(orig)
    finally:
        shutil.rmtree(R, ignore_errors=True)
    return out


def part_a(pk: Path) -> int:
    print(f"== Part A: Sol's reproductions on {pk.relative_to(REPO)}")
    rows = {}
    r = a1(pk)
    rows["A1 TERM during the tree, a foreground grandchild, real GNU timeout"] = r
    rows.update(a23(pk))
    rows.update(a4(pk))
    for k, v in rows.items():
        check(f"{k}: {'the v2 contract holds' if v['holds'] else 'the v2 contract is BROKEN'}", v["holds"], {x: y for x, y in v.items() if x != "holds"})
    out = HERE / "out"
    out.mkdir(exist_ok=True)
    (out / f"sol_repros_{pk.name}.json").write_text(json.dumps(rows, indent=1, default=str) + "\n")
    repro = {k: v for k, v in rows.items() if "control" not in k}
    ctrl = {k: v for k, v in rows.items() if "control" in k}
    broken = [k for k, v in rows.items() if not v["holds"]]
    print(f"SOL_REPROS on {pk.name}: {sum(v['holds'] for v in repro.values())}/{len(repro)} reproductions hold the v2 contract, "
          f"{sum(v['holds'] for v in ctrl.values())}/{len(ctrl)} controls hold; broken: {broken}")
    return 0 if not broken else 1


# ------------------------------------------------------------------------------------------ Part B: mutants (v2)
def mutant_copy(edits: list) -> Path:
    D = scratch()
    for sub in ("box", "manifest", "tests", "tools"):
        shutil.copytree(V2 / sub, D / sub, ignore=shutil.ignore_patterns("out", "__pycache__"))
    for f, a, b in edits:
        p = D / f
        s = p.read_text()
        assert s.count(a) >= 1, (f, a[:70])
        p.write_text(s.replace(a, b))
    return D


def summary_fixtures(D: Path) -> dict:
    env = dict(os.environ, RO_SUMMARY=str(D / "box/ro_summary.py"), RO_SUMMARY_FIXTURES_ONLY="1", PYTHONDONTWRITEBYTECODE="1")
    try:
        r = subprocess.run([sys.executable, "-I", "-B", str(V2 / "tests/test_summary.py")], env=env, capture_output=True, text=True, timeout=900)
    finally:
        shutil.rmtree(D, ignore_errors=True)   # the mutant copy is ours: removed after its run
    return {ln[5:].split(":")[0]: ln.startswith("OK") for ln in r.stdout.splitlines() if ln.startswith(("OK  ", "FAIL"))}


SUMMARY_MUTANTS = {
    "M15 the pytest logs are not required (blocker 2)": (
        [("box/ro_summary.py", '    P += [f"log: {x}" for x in r["log"]["problems"]]\n', "")],
        ["SOL-gpu_log_missing", "SOL-both_logs_missing", "SOL-gpu_log_empty", "SOL-gpu_log_garbage", "L1 a truncated GPU log"]),
    "M16 the log's counts are not reconciled with the JUnit's (blocker 2)": (
        [("box/ro_summary.py", '    if jc and lc and any(jc[k] != lc[k] for k in ("passed", "failed", "error", "skipped")):',
          '    if False:')], ["L4 the log's summary disagrees"]),
    "M17 the JUnit envelope is not checked: the first <testsuite> anywhere is taken (blocker 3)": (
        [("box/ro_summary.py", '    if root.tag == "testsuites":\n        kids = list(root)',
          '    if root.tag != "testsuite" and root.find(".//testsuite") is not None:\n        suite = root.find(".//testsuite")\n    elif root.tag == "testsuites":\n        kids = list(root)')],
        ["J7 a valid suite inside a non-pytest envelope"]),
    "M18 duplicate cases are not refused (the duplicate and the recorded-count checks, which both enforce uniqueness; blocker 3)": (
        [("box/ro_summary.py", '        if nid in out["cases"]:\n            P.append(f"{nid}: a duplicate test case")\n            continue\n', ""),
         ("box/ro_summary.py", "    if got != want or len(direct) != len(planned):", "    if got != want:")],
        ["J8 the full inventory plus one planned case recorded twice"]),
    "M19 the declared suite totals are not reconciled with the cases (blocker 3)": (
        [("box/ro_summary.py", "    if decl and len(decl) == 4 and (decl", "    if False and (decl")], ["SOL-junit_declares_failure"]),
    "M20 the planned inventory is not required (JUnit cases, the log's collected count and its result lines; blocker 3)": (
        [("box/ro_summary.py", "    if got != want or len(direct) != len(planned):", "    if False:"),
         ("box/ro_summary.py", "    if coll != [len(planned)]:", "    if not coll:"),
         ("box/ro_summary.py", "    if set(out[\"cases\"]) != set(planned):", "    if False:")],
        ["J9 a consistent run of only 135 of the 141 planned cases"]),
}


def config_mutant(label: str, edits: list) -> dict:
    """Blocker 4's mutants: the probe's own stage path (stage_decode, with stub modules) and the pin list."""
    D = mutant_copy(edits)
    R = scratch()
    try:
        (R / "serving").mkdir()
        shutil.copytree(RPB, R / "serving" / RPB.name, ignore=shutil.ignore_patterns("__pycache__"))
        cp = R / "serving" / V2.name
        shutil.copytree(D, cp)
        man = R / "serving" / RPB.name / "manifest/official"
        seal = load(f"seal_mut_{time.time_ns()}", cp / "tools/seal_ro.py")
        ext = [e for e in seal.EXTERNAL if (R / e).exists()]
        pins = "".join(f"{hashlib.md5((R / e).read_bytes()).hexdigest()}  {e}\n" for e in ext)   # as sealed, before the drift
        (R / "ext_pins.md5").write_text(pins)
        c = json.loads((man / "config.json").read_text())
        c.get("text_config", c)["post_norm_eps"] = 0.125
        (man / "config.json").write_text(json.dumps(c))   # the drift, after the pins were taken
        pins_rc = subprocess.run(["md5sum", "-c", "--quiet", "ext_pins.md5"], cwd=R, capture_output=True, timeout=120).returncode
        pr = load(f"probe_mut_{time.time_ns()}", cp / "box/ro_probe.py")
        seen = {}

        class FakeRP:
            SMALL, BIG = (), ()

            def official_configs(self):
                seen["official_configs"] = True
                cfg = json.loads((man / "config.json").read_text())
                return cfg.get("text_config", cfg), json.loads((man / "hf_quant_config.json").read_text())["quantization"]

            def quant_config(self, q):
                seen["quant_config_eps_reached"] = True
                raise RuntimeError("STOP_AFTER_CONFIGS")

        pr.modules = lambda: (FakeRP(), object())
        try:
            pr.stage_decode(type("A", (), {"budget_s": 1.0, "stage": "decode"})(), R, {})
            stage = "no refusal"
        except SystemExit as e:
            stage = f"refused: {str(e)[:100]}"
        except RuntimeError as e:
            stage = f"configs consumed ({e})"
        listed = [e for e in seal.EXTERNAL if "/official/" in e]
        return dict(stage=stage, pins_list_has_configs=len(listed) == 2, pins_rc_after_drift=pins_rc, seen=seen,
                    caught_by_stage=not stage.startswith("refused"), caught_by_pins=pins_rc == 0)
    finally:
        shutil.rmtree(R, ignore_errors=True)
        shutil.rmtree(D, ignore_errors=True)


CONFIG_MUTANTS = {
    "M21 the probe's stage reads the configs through realprobe, unchecked (blocker 4)": (
        [("box/ro_probe.py", "    tc, q, cfg_md5 = official_configs_verified()", "    tc, q = rp.official_configs()\n    cfg_md5 = {}")], "stage"),
    "M21b the verified loader no longer compares the md5 (blocker 4)": (
        [("box/ro_probe.py", "        if got != want or len(b) != expected[name][\"size\"]:", "        if False:")], "stage"),
    "M22 the two configs are not in the pin list (blocker 4)": (
        [("tools/seal_ro.py", '            "serving/m0_20261104_realprobe/manifest/official/config.json",            # v2: Sol\'s blocker 4\n'
          '            "serving/m0_20261104_realprobe/manifest/official/hf_quant_config.json"]', "]")], "pins"),
}


def part_b() -> int:
    print("== Part B: mutants on v2's code (each must be caught)")
    real = summary_fixtures(mutant_copy([]))
    table = []
    for label, (edits, fixtures) in SUMMARY_MUTANTS.items():
        res = summary_fixtures(mutant_copy(edits))
        caught = [f for f in fixtures if any(k.startswith(f) and not v for k, v in res.items())]
        real_ok = all(any(k.startswith(f) and v for k, v in real.items()) for f in fixtures)
        table.append((label, caught))
        check(f"FAIL-FIRST {label}: caught by {caught}; the real bytes pass {fixtures}", bool(caught) and real_ok)
    real_cfg = config_mutant("real", [])
    check(f"the real bytes refuse the drifted config in the stage, and their pin list refuses it (md5sum -c rc "
          f"{real_cfg['pins_rc_after_drift']}): {real_cfg['stage']}",
          real_cfg["stage"].startswith("refused") and real_cfg["pins_list_has_configs"] and real_cfg["pins_rc_after_drift"] != 0, real_cfg)
    for label, (edits, by) in CONFIG_MUTANTS.items():
        r = config_mutant(label, edits)
        caught = r["caught_by_stage"] if by == "stage" else r["caught_by_pins"]
        table.append((label, [f"the drifted config.json ({by})"] if caught else []))
        check(f"FAIL-FIRST {label}: caught by the drifted config.json ({by}): {r['stage']}", caught, r)
    (HERE / "out").mkdir(exist_ok=True)
    (HERE / "out/fail_first_v2_mutants.json").write_text(json.dumps(table, indent=1) + "\n")
    return 0 if all(RESULTS) else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--packet")
    ap.add_argument("--mutants", action="store_true")
    a = ap.parse_args()
    rc = 0
    if a.packet:
        rc |= part_a((REPO / a.packet).resolve())
    if a.mutants:
        rc |= part_b()
    n = sum(RESULTS)
    print(f"FAIL_FIRST_V2 {n}/{len(RESULTS)} PASS")
    return rc


if __name__ == "__main__":
    sys.exit(main())
