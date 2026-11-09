#!/usr/bin/env python3
"""Desk-only operator preparation for the report-only job (PREREG.md section 6; the main job's two operator-prep lessons as
required steps). It NEVER starts, stops or contacts the VM, reads no secret and uses no network. It refuses (exit 1, and
removes nothing it did not create) unless every check passes:

  python3 -I -B serving/m0e_reportonly_20261109_v3/tools/prepare_ops.py [--stamp YYYYmmddTHHMMSSZ] [--results-root DIR]

1. Fresh directories: h200/results/m0e_ro_ops_<UTC> (the ops dir) and h200/results/m0e_ro_<UTC> (the PC-side results,
   where the session fetches raw_results), each created with mkdir only after confirming it is absent; the results dir
   must be empty and pass a create / unlink write probe. Neither may be, or lie inside, the main job's
   (h200/results/m0e_<UTC>, m0e_ops_<UTC>).
2. The operator files (session.py, stop_plan.py, remote_preflight.sh, host_memory.sh) copied and compared byte for byte;
   check_pins.sh = check_pins.template.sh with only its three placeholders replaced by SEAL.json's md5s; paths.json with
   earliest_utc EMPTY (T3 sets it only after Yannic's GO; the session refuses to start without it).
3. The sync list expanded from box/operator/SYNC_FILES.txt: this packet's entry = exactly the files its MD5SUMS seals (so
   DECISIONS.log, REPORT.md, review files and tests/out never sync), others = all files minus __pycache__; refuses any
   h200/results path, any DECISIONS.log, any file of the main job's packets. local_sync_sha256.txt beside it.
4. Permissions (lesson 1): every synced file o+r and every repo-relative parent directory o+rx; it lists what is missing
   and refuses, it never chmods.
5. Local paths (lesson 2): every local path session.py reads or writes, listed with its source line, checked fresh:
   h200/HOLD_START a regular file, h200/results/.last_start_attempt present, h200/vmctl.sh present, the nebius CLI
   executable, the three lock files' parents present and writable, the ops and results dirs writable, at least 5 GiB free.
Receipts: PREPARATION_REPORT.json in the ops dir.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import sys
import time
from pathlib import Path

PK = Path(__file__).resolve().parents[1]
REPO = PK.parents[1]
PKREL = str(PK.relative_to(REPO))
OPERATOR = ("session.py", "stop_plan.py", "remote_preflight.sh", "host_memory.sh")
NEBIUS = Path("/home/yannic/.nebius/bin/nebius")
LOCKS = ("/tmp/okc_devbox_ensure.lock", "h200/results/.testfirst_window.lock", "h200/results/.h200_exclusive_operations.lock")
MAIN_RE = re.compile(r"m0e_(ops_)?[0-9]{8}T[0-9]{6}Z(_[A-Za-z0-9]+)?$")


def sealed_files(pk: Path) -> list:
    return [line.split(None, 1)[1].lstrip("*") for line in (pk / "MD5SUMS").read_text().splitlines() if line.strip()]


def expand_sync(repo: Path, pk: Path, lines: list) -> tuple:
    """-> (sorted repo-relative files, problems)."""
    files, problems = set(), []
    pkrel = str(pk.relative_to(repo))
    for raw in lines:
        e = raw.strip()
        if not e or e.startswith("#"):
            continue
        if e.startswith("h200/results"):
            problems.append(f"sync entry {e}: an h200/results path")
            continue
        if e.rstrip("/") == pkrel:
            files.update(f"{pkrel}/{f}" for f in sealed_files(pk) + ["PINS.md5", "MD5SUMS"])   # SEAL.json stays on the PC
            continue
        p = repo / e
        if e.endswith("/"):
            if not p.is_dir():
                problems.append(f"sync entry {e}: not a directory")
                continue
            files.update(str(f.relative_to(repo)) for f in p.rglob("*") if f.is_file() and "__pycache__" not in f.parts)
        elif p.is_file():
            files.add(e)
        else:
            problems.append(f"sync entry {e}: not a file")
    for f in sorted(files):
        name = f.rsplit("/", 1)[-1]
        if name == "DECISIONS.log" or name.startswith("DECISIONS"):
            problems.append(f"{f}: a decisions log in the sync list")
        if f.startswith("h200/results") or re.match(r"serving/m0e_2026110[5-9]_v[0-9]+/", f):
            problems.append(f"{f}: a main-job packet or results file in the sync list")
        if not (repo / f).is_file():
            problems.append(f"{f}: missing")
    return sorted(files), problems


def permission_problems(repo: Path, files: list) -> tuple:
    bad_files, bad_dirs, dirs = [], [], set()
    for f in files:
        st = (repo / f).stat()
        if not st.st_mode & stat.S_IROTH:
            bad_files.append(f)
        parts = Path(f).parts[:-1]
        for i in range(1, len(parts) + 1):
            dirs.add(Path(*parts[:i]))
    for d in sorted(dirs):
        m = (repo / d).stat().st_mode
        if not (m & stat.S_IROTH and m & stat.S_IXOTH):
            bad_dirs.append(str(d))
    return bad_files, bad_dirs, len(dirs)


def session_paths(session: Path) -> list:
    """The local paths session.py names, with their lines (the audit list; checked below)."""
    want = ("h200/HOLD_START", "h200/results/.last_start_attempt", "h200/vmctl.sh", "/home/yannic/.nebius/bin/nebius") + LOCKS
    rows = []
    for n, line in enumerate(session.read_text().splitlines(), 1):
        for w in want:
            if w in line:
                rows.append({"path": w, "line": n})
    return rows


def local_path_problems(repo: Path, results_root: Path, ops: Path, dest: Path) -> list:
    p = []
    hold = repo / "h200/HOLD_START"
    if not (hold.is_file() and not hold.is_symlink()):
        p.append("h200/HOLD_START is not a regular file")
    for f in ("h200/results/.last_start_attempt", "h200/vmctl.sh"):
        if not (repo / f).is_file():
            p.append(f"{f} missing")
    if not (NEBIUS.is_file() and os.access(NEBIUS, os.X_OK)):
        p.append(f"{NEBIUS} not an executable file")
    for lk in LOCKS:
        par = (repo / lk).parent if not lk.startswith("/") else Path(lk).parent
        if not (par.is_dir() and os.access(par, os.W_OK)):
            p.append(f"lock {lk}: parent {par} not a writable directory")
    for d in (ops, dest):
        if not (d.is_dir() and os.access(d, os.W_OK)):
            p.append(f"{d} not a writable directory")
    if shutil.disk_usage(results_root).free < 5 * 2**30:
        p.append(f"less than 5 GiB free under {results_root}")
    return p


def check_pins_text(pk: Path, seal: dict) -> str:
    t = (pk / "box/operator/check_pins.template.sh").read_text()
    for key, name in (("__PREREG_MD5__", "PREREG.md"), ("__PINS_MD5__", "PINS.md5"), ("__MD5SUMS_MD5__", "MD5SUMS")):
        assert t.count(key) == 1 and re.fullmatch(r"[0-9a-f]{32}", seal[name])
        t = t.replace(key, seal[name])
    return t


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stamp", default=time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()))
    ap.add_argument("--results-root", default=str(REPO / "h200/results"), help="tests only: a scratch directory")
    a = ap.parse_args()
    if not re.fullmatch(r"[0-9]{8}T[0-9]{6}Z", a.stamp):
        raise SystemExit("--stamp must be YYYYmmddTHHMMSSZ")
    root = Path(a.results_root).resolve()
    ops, dest = root / f"m0e_ro_ops_{a.stamp}", root / f"m0e_ro_{a.stamp}"
    problems = []
    for d in (ops, dest):
        if d.exists() or d.is_symlink():
            raise SystemExit(f"REFUSED: {d} exists")
        if MAIN_RE.search(d.name):
            raise SystemExit(f"REFUSED: {d.name} has the main job's name scheme")
    seal = json.loads((PK / "SEAL.json").read_text())
    ops.mkdir()
    dest.mkdir()
    probe = dest / ".write_probe"
    probe.write_text("x")
    probe.unlink()
    if any(dest.iterdir()):
        problems.append(f"{dest} not empty")
    for n in OPERATOR:
        shutil.copy2(PK / "box/operator" / n, ops / n)
        if (ops / n).read_bytes() != (PK / "box/operator" / n).read_bytes():
            problems.append(f"ops copy {n} differs")
    (ops / "check_pins.sh").write_text(check_pins_text(PK, seal))
    rel = lambda p: str(p.relative_to(REPO)) if REPO in p.parents else str(p)  # noqa: E731
    (ops / "paths.json").write_text(json.dumps({"ops": rel(ops), "results": rel(dest), "remote": "/home/okc/MuseSparkKernelChallenge",
                                                "earliest_utc": ""}, indent=2) + "\n")
    files, sp = expand_sync(REPO, PK, (PK / "box/operator/SYNC_FILES.txt").read_text().splitlines())
    problems += sp
    (ops / "sync_files.txt").write_text("\n".join(files) + "\n")
    (ops / "local_sync_sha256.txt").write_text("".join(hashlib.sha256((REPO / f).read_bytes()).hexdigest() + "  " + f + "\n" for f in files))
    bad_f, bad_d, ndirs = permission_problems(REPO, files)
    problems += [f"{f}: not o+r" for f in bad_f] + [f"{d}/: not o+rx" for d in bad_d]
    lp = local_path_problems(REPO, root, ops, dest)
    problems += lp
    rep = {"prepared_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "ops": str(ops), "results": str(dest),
           "seal": seal, "sync_files": len(files), "sync_parent_dirs": ndirs, "not_o_r": bad_f, "not_o_rx": bad_d,
           "session_local_paths": session_paths(PK / "box/operator/session.py"), "problems": problems,
           "earliest_utc": "", "vm_contacted": False, "network": False}
    (ops / "PREPARATION_REPORT.json").write_text(json.dumps(rep, indent=1) + "\n")
    if problems:
        print("REFUSED (preparation only, no VM action):")
        for x in problems:
            print(f"  - {x}")
        return 1
    print(f"PREPARED ONLY: {ops} ({len(files)} sync files, {ndirs} parent dirs, all o+r / o+rx); results {dest}. "
          "earliest_utc is empty: set it only after Yannic's GO. No VM action taken.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
