#!/usr/bin/env python3
"""Seal the report-only packet (PREREG.md section 8). Recomputes every relation below, refuses (exit 1) on any failure, and
only then writes PINS.md5, MD5SUMS and the detached SEAL.json. Reads other packets, never writes them; no git writes.

  python3 -I -B serving/m0e_reportonly_20261109_v3/tools/seal_ro.py [--check]     (--check: verify only, write nothing)

Relations:
  patch.diff = serving/m0e_reshape_20261109_v4/patch.diff, md5 8c74d628c594bf6cc44854312005b360
  manifest/{items,fetch_plan}.json, tree_m0e.md5, a55ab7d5_files.txt, a55ab7d5_symlinks.tsv, base_a55ab7d5(.md5) = v16's bytes
  manifest/a55ab7d5_test_pytest.ini = v15's copy = `git show a55ab7d5:test/pytest.ini` (read only), md5 1bbb1cdb...
  companion/test/** = the companion dir's 8 test files, md5s = its MD5SUMS (itself md5 f5d92aed...); manifest/tree_tests.md5 lists them + test/pytest.ini
  box/idle_guard.py = v12's bytes (456a9e61...) = v16's; box/operator/{remote_preflight.sh,host_memory.sh} = v16's
  box/operator/session.py = v16's with only the substitution table of tests/test_operator_ro.py (O1) and the inspection block
  box/operator/stop_plan.py: v16's functions AST-identical; BOX_HARD_END 1170
  tests/{fixtures_cpu,prove_device_code}.py = v16's bytes; tests/test_idle_guard.py = v16's apart from its marked C11 change
  external pins (rp_lib.sh, realprobe.py, hfrange.py, PINNED_MANIFEST.json, sglang_base_tree.md5) = the md5s in v16's PINS
  older seals intact: v16's three, the companion's MD5SUMS, the offline add-on's MD5SUMS
  no __pycache__; every file o+r and every directory o+rx; no box file names the main job's results, scratch or containers
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import stat
import subprocess
import sys
import time
from pathlib import Path

PK = Path(__file__).resolve().parents[1]
REPO = PK.parents[1]
REL = str(PK.relative_to(REPO))
V16 = REPO / "serving/m0e_20261109_v16"
V15 = REPO / "serving/m0e_20261109_v15"
COMP = REPO / "serving/m0e_reshape_20261109_v4_companion"
PATCH_SRC = REPO / "serving/m0e_reshape_20261109_v4/patch.diff"
EXTERNAL = ["serving/m0_20261104_realprobe/box/rp_lib.sh", "serving/m0_20261104_realprobe/box/realprobe.py",
            "serving/m0_20261104_realprobe/box/hfrange.py", "serving/m0_20261104_realprobe/manifest/PINNED_MANIFEST.json",
            "serving/m0_20261104_realprobe/manifest/sglang_base_tree.md5",
            "serving/m0_20261104_realprobe/manifest/official/config.json",            # v2: Sol's blocker 4
            "serving/m0_20261104_realprobe/manifest/official/hf_quant_config.json"]
V1_SEALS = {"PREREG.md": "b383537c1e9d8b72a9ff5617129f989b", "PINS.md5": "0bd644d48804f288dc2786ca6c366d8a",
            "MD5SUMS": "3330b229cc076273bc0068acfae56f69"}
V1 = REPO / "serving/m0e_reportonly_20261109"
V2_SEALS = {"PREREG.md": "401af2520c7129780b2a056288ce3838", "PINS.md5": "bc4c5c0de6110fb51b709dcb4572b6d6",
            "MD5SUMS": "2176ec55c2526e1a06ee36eeb0afb1d1"}
V2P = REPO / "serving/m0e_reportonly_20261109_v2"
V16_SEALS = {"PREREG_m0e.md": "d7eb8e2320302a198e324ac53503b805", "PINS_m0e.md5": "21a7e352b67796e80e12f47b5fbc2aad",
             "MD5SUMS_m0e": "d5d155e1bfc41c862d1add51d4cc367e"}
UNSEALED = {"PINS.md5", "MD5SUMS", "SEAL.json", "REPORT.md", "DECISIONS.log"}
UNSEALED_DIRS = ("tests/out/", "desk/out/")
PROBLEMS = []


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def need(cond, what):
    if not cond:
        PROBLEMS.append(what)
    print(f"{'ok  ' if cond else 'FAIL'} {what}", flush=True)


def packet_files() -> list:
    out = []
    for p in sorted(PK.rglob("*")):
        if not p.is_file():
            continue
        r = str(p.relative_to(PK))
        if r in UNSEALED or r.startswith(UNSEALED_DIRS) or r.startswith("REVIEW"):
            continue
        out.append(r)
    return sorted(out)   # string order: MD5SUMS is written, and --check compares, in this one order


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    need(md5(PK / "patch.diff") == "8c74d628c594bf6cc44854312005b360" and (PK / "patch.diff").read_bytes() == PATCH_SRC.read_bytes(),
         "patch.diff = the reshape v4 patch, md5 8c74d628")
    for f in ("items.json", "fetch_plan.json", "tree_m0e.md5", "a55ab7d5_files.txt", "a55ab7d5_symlinks.tsv", "base_a55ab7d5.md5"):
        need((PK / "manifest" / f).read_bytes() == (V16 / "manifest" / f).read_bytes(), f"manifest/{f} = v16's bytes")
    base = sorted(str(p.relative_to(PK / "manifest/base_a55ab7d5")) for p in (PK / "manifest/base_a55ab7d5").rglob("*") if p.is_file())
    need(base == sorted(str(p.relative_to(V16 / "manifest/base_a55ab7d5")) for p in (V16 / "manifest/base_a55ab7d5").rglob("*") if p.is_file())
         and all((PK / "manifest/base_a55ab7d5" / b).read_bytes() == (V16 / "manifest/base_a55ab7d5" / b).read_bytes() for b in base),
         f"manifest/base_a55ab7d5/ = v16's {len(base)} originals")
    ini = PK / "manifest/a55ab7d5_test_pytest.ini"
    git_ini = subprocess.run(["git", "-C", str(REPO / "serving/sglang"), "show", "a55ab7d5:test/pytest.ini"], capture_output=True, timeout=60).stdout
    need(md5(ini) == "1bbb1cdb2872e5c27083f565e2a8743e" and ini.read_bytes() == (V15 / "manifest/a55ab7d5_test_pytest.ini").read_bytes()
         and ini.read_bytes() == git_ini, "manifest/a55ab7d5_test_pytest.ini = v15's copy = git show a55ab7d5:test/pytest.ini (md5 1bbb1cdb)")
    need(md5(COMP / "MD5SUMS") == "f5d92aed0aa59457b19b3e8ceda722c3", "the companion's MD5SUMS is f5d92aed (unchanged)")
    comp = {ln.split(None, 1)[1]: ln.split(None, 1)[0] for ln in (COMP / "MD5SUMS").read_text().splitlines() if ln.split(None, 1)[1].startswith("test/")}
    ours = {str(p.relative_to(PK / "companion")): md5(p) for p in (PK / "companion").rglob("*") if p.is_file()}
    need(len(comp) == 8 and ours == comp and all((PK / "companion" / f).read_bytes() == (COMP / f).read_bytes() for f in comp),
         "companion/test/** = the companion's 8 test files, md5s = its MD5SUMS")
    tt = {ln.split(None, 1)[1]: ln.split(None, 1)[0] for ln in (PK / "manifest/tree_tests.md5").read_text().splitlines()}
    need(tt == {**comp, "test/pytest.ini": "1bbb1cdb2872e5c27083f565e2a8743e"}, "manifest/tree_tests.md5 = the 8 test files + test/pytest.ini")
    need(md5(PK / "box/idle_guard.py") == "456a9e61163fdffe9c73966832bdbd92" == md5(REPO / "serving/m0e_20261105_v12/box/idle_guard.py")
         == md5(V16 / "box/idle_guard.py"), "box/idle_guard.py = v12's bytes (456a9e61) = v16's")
    for f in ("remote_preflight.sh", "host_memory.sh"):
        need((PK / "box/operator" / f).read_bytes() == (V16 / "box/operator" / f).read_bytes(), f"box/operator/{f} = v16's bytes")
    for f in ("fixtures_cpu.py", "prove_device_code.py"):
        need((PK / "tests" / f).read_bytes() == (V16 / "tests" / f).read_bytes(), f"tests/{f} = v16's bytes")
    sys.path.insert(0, str(PK / "tests"))
    import importlib.util
    spec = importlib.util.spec_from_file_location("tor", PK / "tests/test_operator_ro.py")
    tor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tor)
    old, new = (V16 / "box/operator/session.py").read_text(), (PK / "box/operator/session.py").read_text()
    s = old
    for x, y, n in tor.SESSION_SUBS:
        s = s.replace(x, y) if s.count(x) == n else "MISMATCH"
    oi, ni = s.find("        # v4 (Sol B5): the launcher's recorded containers"), new.find("        # Report-only job: the launcher's recorded containers")
    k = "        out=retry('batch_cleanup_inspection'"
    need(oi > 0 and ni > 0 and s[:oi] == new[:ni] and s[s.index(k, oi):] == new[new.index(k, ni):],
         "box/operator/session.py = v16's with only the listed substitutions and the inspection block")
    fo = {n.name: ast.dump(n) for n in ast.parse((V16 / "box/operator/stop_plan.py").read_text()).body if isinstance(n, ast.FunctionDef)}
    fn = {n.name: ast.dump(n) for n in ast.parse((PK / "box/operator/stop_plan.py").read_text()).body if isinstance(n, ast.FunctionDef)}
    need(all(fn.get(x) == y for x, y in fo.items()) and "BOX_HARD_END = 1170" in (PK / "box/operator/stop_plan.py").read_text(),
         "box/operator/stop_plan.py: v16's functions AST-identical, BOX_HARD_END = 1170")
    tig_old, tig_new = (V16 / "tests/test_idle_guard.py").read_text(), (PK / "tests/test_idle_guard.py").read_text()
    c0, c1 = tig_old.index("def c11_sources():"), tig_new.index("def c11_sources():")
    e0, e1 = tig_old.index("    tree = ast.parse(ses)\n", c0), tig_new.index("    tree = ast.parse(ses)\n", c1)
    need(tig_old[tig_old.index("import json"):c0] == tig_new[tig_new.index("import json"):c1] and tig_old[e0:] == tig_new[e1:],
         "tests/test_idle_guard.py = v16's apart from its docstring and C11's launcher checks S1 / S2")
    v16pins = {ln.split(None, 1)[1]: ln.split(None, 1)[0] for ln in (V16 / "PINS_m0e.md5").read_text().splitlines()}
    pm = json.loads((REPO / "serving/m0_20261104_realprobe/manifest/PINNED_MANIFEST.json").read_text())["small_official_files"]
    for e in EXTERNAL:
        if "/official/" in e:   # not in v16's PINS (v16 read them unchecked too): the sealed PINNED_MANIFEST's expectation
            name = e.rsplit("/", 1)[1]
            need(pm[name]["md5"] == md5(REPO / e) and pm[name]["size"] == (REPO / e).stat().st_size,
                 f"{e} = its sealed expectation in PINNED_MANIFEST.json small_official_files ({pm[name]['md5'][:8]})")
        else:
            need(v16pins.get(e) == md5(REPO / e), f"{e} = its md5 in v16's PINS ({v16pins.get(e, 'absent')[:8]})")
    probe = (PK / "box/ro_probe.py").read_text()
    summ = (PK / "box/ro_summary.py").read_text()
    need(f'PINNED_MANIFEST_MD5 = "{md5(REPO / "serving/m0_20261104_realprobe/manifest/PINNED_MANIFEST.json")}"' in probe
         and "official_configs_verified()" in probe and "rp.official_configs()" not in probe.replace("never rp.official_configs()", ""),
         "box/ro_probe.py verifies PINNED_MANIFEST's md5 and reads the configs only through official_configs_verified()")
    need(all(f'"{n}": "{pm[n]["md5"]}"' in summ for n in ("config.json", "hf_quant_config.json")),
         "box/ro_summary.py's CONFIG_MD5 = PINNED_MANIFEST's expectations")
    r = subprocess.run([sys.executable, "-I", "-B", str(PK / "tools/make_inventory.py"), "--check"], capture_output=True, text=True, timeout=60)
    need(r.returncode == 0, "manifest/companion_inventory.json = tools/make_inventory.py from the companion's sealed collection log (e85a3b2e)")
    need({k2: md5(V16 / k2) for k2 in V16_SEALS} == V16_SEALS, "v16's three seals intact")
    need({k2: md5(V1 / k2) for k2 in V1_SEALS} == V1_SEALS, "the first report-only packet's three seals intact")
    r = subprocess.run(["md5sum", "-c", "--quiet", "MD5SUMS"], cwd=V1, capture_output=True, timeout=120)
    need(r.returncode == 0, "the first report-only packet's MD5SUMS verifies (never edited)")
    need({k2: md5(V2P / k2) for k2 in V2_SEALS} == V2_SEALS, "the v2 report-only packet's three seals intact")
    r = subprocess.run(["md5sum", "-c", "--quiet", "MD5SUMS"], cwd=V2P, capture_output=True, timeout=120)
    need(r.returncode == 0, "the v2 report-only packet's MD5SUMS verifies (never edited)")
    r = subprocess.run(["md5sum", "-c", "--quiet", "MD5SUMS_m0e"], cwd=V16, capture_output=True, timeout=120)
    need(r.returncode == 0, "v16's MD5SUMS_m0e verifies")
    r = subprocess.run(["md5sum", "-c", "--quiet", "MD5SUMS"], cwd=COMP, capture_output=True, timeout=120)
    need(r.returncode == 0, "the companion's MD5SUMS verifies")
    r = subprocess.run(["md5sum", "-c", "--quiet", "MD5SUMS"], cwd=REPO / "serving/m0e_offline_20261108_v4", capture_output=True, timeout=120)
    need(r.returncode == 0, "the offline add-on's MD5SUMS verifies (untouched)")
    pyc = [str(p) for p in PK.rglob("__pycache__")]
    need(not pyc, f"no __pycache__ in the packet {pyc[:3]}")
    bad = [str(p.relative_to(PK)) for p in PK.rglob("*") if (p.is_file() and not p.stat().st_mode & stat.S_IROTH)
           or (p.is_dir() and not (p.stat().st_mode & stat.S_IROTH and p.stat().st_mode & stat.S_IXOTH))]
    need(not bad, f"every file o+r, every directory o+rx {bad[:5]}")
    box_text = "\n".join(p.read_text() for p in (PK / "box").rglob("*") if p.is_file())
    main_refs = re.findall(r"h200/results/m0e_[0-9]|/var/tmp/m0e_weights_|m0e2b_|m0e_ops_[0-9]", box_text)
    need(not main_refs, f"no box file names the main job's results, scratch, containers or ops dirs (its packet only as provenance) {main_refs[:5]}")
    pre = (PK / "PREREG.md").read_text()
    for frag in ("build the separate report-only job from your plan", "run it on its own H200 start once it is sealed and Sol's re-check finds nothing to fix",
                 "spot < $3/GPU-h, numerics-only exemption", "the cap is 30 GPU-min",
                 "The GO carries over under the standing rule: same patch, same conditions, 30 GPU-min cap. Record it as decided.",
                 "The GO carries over under the standing rule."):
        need(frag in pre, f"PREREG.md records the decision text {frag[:50]!r}")
    files = packet_files()
    pins = sorted({f"{REL}/{f}" for f in files if f.startswith(("box/", "manifest/", "companion/", "patch.diff"))} | set(EXTERNAL))
    if PROBLEMS:
        print(f"SEAL REFUSED: {len(PROBLEMS)} problem(s)")
        return 1
    if a.check:
        r1 = subprocess.run(["md5sum", "-c", "--quiet", f"{REL}/PINS.md5"], cwd=REPO, capture_output=True, timeout=120)
        r2 = subprocess.run(["md5sum", "-c", "--quiet", "MD5SUMS"], cwd=PK, capture_output=True, timeout=120)
        seal = json.loads((PK / "SEAL.json").read_text())
        listed = sorted(ln.split(None, 1)[1] for ln in (PK / "MD5SUMS").read_text().splitlines())
        ok = (r1.returncode == 0 and r2.returncode == 0 and listed == files and all(seal[k2] == md5(PK / k2) for k2 in ("PREREG.md", "PINS.md5", "MD5SUMS")))
        print(f"SEAL CHECK {'OK' if ok else 'FAILED'}: {seal}")
        return 0 if ok else 1
    (PK / "PINS.md5").write_text("".join(f"{md5(REPO / p)}  {p}\n" for p in pins))
    (PK / "MD5SUMS").write_text("".join(f"{md5(PK / f)}  {f}\n" for f in files))
    for f in ("PINS.md5", "MD5SUMS"):
        (PK / f).chmod(0o644)
    seal = {"PREREG.md": md5(PK / "PREREG.md"), "PINS.md5": md5(PK / "PINS.md5"), "MD5SUMS": md5(PK / "MD5SUMS"),
            "sealed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "patch_md5": md5(PK / "patch.diff"),
            "pins_lines": len(pins), "md5sums_files": len(files)}
    (PK / "SEAL.json").write_text(json.dumps(seal, indent=1) + "\n")
    (PK / "SEAL.json").chmod(0o644)
    for k2 in ("PREREG.md", "PINS.md5", "MD5SUMS"):
        print(f"{seal[k2]}  {REL}/{k2}")
    print(f"SEALED {seal['sealed_utc']}: PINS {len(pins)} lines, MD5SUMS {len(files)} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
