#!/usr/bin/env python3
"""Freeze the files that P1 calibration compares with the judge, so later edits by track agents cannot silently
change what is compared with an old okc profile.

For every okc profile JSON given (default: every `--compare` profile of a P1 calibration in experiments/*.py) the
file the judge timed (the profile's `submission` path) is copied to h200/calib/<track>/<stem>.<job8>.py, and
h200/calib/MANIFEST.json records its sha256, the profile and whether the copy is trustworthy:
  verified    the source file was last modified BEFORE the profile was downloaded (so it is the timed file, unless
              someone restored an old mtime);
  REFUSED     the source changed after the profile: no copy (the calibration then runs the live file and the replica
              flags it). Re-freeze from a backup / the job's own copy, or download a fresh profile.
Calibration manifests (common.calib) use the frozen copy automatically; the replica records the sha256 it ran.

usage: python3 h200/freeze_calib.py [PROFILE.json ...] [--check] [--force]
  --check   verify only (preflight): frozen copies exist and match MANIFEST.json; report live files that drifted
  --force   re-copy even if a frozen copy exists (e.g. after fixing a REFUSED source)
Stdlib only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import time
from pathlib import Path

H200 = Path(__file__).resolve().parent
REPO = H200.parent
CALIB = H200 / "calib"
MANIFEST = CALIB / "MANIFEST.json"
TRACK_OF = {"muse_bf16_proj": "bf16", "muse_attention_decode": "attention", "muse_moe_w4a16": "moe",
            "muse_decode_layer": "decode", "muse_prefill_layer": "prefill"}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_manifest() -> dict:
    try:
        return json.loads(MANIFEST.read_text())
    except Exception:  # noqa: BLE001
        return {}


def local_path(p: str) -> Path:
    """A path recorded on some machine -> this repo (absolute paths from another checkout are re-rooted)."""
    q = Path(p)
    if q.exists():
        return q
    s = str(q)
    if f"/{REPO.name}/" in s:
        return REPO / s.split(f"/{REPO.name}/", 1)[1]
    return REPO / s.lstrip("/")


def profiles_from_manifests(pinned_too: bool = True) -> list[str]:
    """--compare profiles of P1 calibrations. pinned_too=False drops calibrations that already run a pinned snapshot
    (a file under h200/candidates/ or h200/calib/: the track agent copied the checked bytes there, sha256 recorded in
    the track's PINS/SOURCES file), which need no extra frozen copy."""
    sys.path.insert(0, str(H200))
    import run_all  # noqa: E402
    out = []
    for e in run_all.load_manifests(sorted(str(p) for p in (H200 / "experiments").glob("*.py"))):
        if e.get("phase") != "P1" or not isinstance(e.get("cmd"), list):
            continue
        argv = [str(a) for a in e["cmd"]]
        if not pinned_too and len(argv) > 2 and argv[2].startswith(("h200/candidates/", "h200/calib/")):
            continue
        if "--compare" in argv:
            v = argv[argv.index("--compare") + 1]
            for pat in v.split(";"):
                hits = sorted(REPO.glob(pat))
                if hits:
                    out.append(str(hits[-1].relative_to(REPO)))
                    break
    return sorted(set(out))


def freeze(profile: str, man: dict, force: bool) -> str:
    pj = local_path(profile)
    d = json.loads(pj.read_text())
    job = str(d.get("job_id") or re.search(r"\.([0-9a-f]{16})\.json$", pj.name).group(1))
    track = TRACK_OF.get(d.get("problem"), d.get("problem"))
    src = local_path(d["submission"])
    rel_prof = str(pj.resolve().relative_to(REPO)) if pj.resolve().is_relative_to(REPO) else str(pj)
    dst = CALIB / track / f"{src.stem}.{job[:8]}.py"
    key = str(dst.relative_to(H200))
    if dst.exists() and key in man and not force:
        ok = sha(dst) == man[key]["sha256"]
        return f"{'kept  ' if ok else 'BROKEN'} {key}" + ("" if ok else " (sha256 differs from MANIFEST: --force)")
    if not src.exists():
        return f"REFUSED {key}: source {src} missing"
    p_m, s_m = pj.stat().st_mtime, src.stat().st_mtime
    if s_m > p_m:
        return (f"REFUSED {key}: {src.relative_to(REPO)} modified {time.ctime(s_m)} after the profile "
                f"({time.ctime(p_m)}); not the timed file")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    man[key] = {"track": track, "profile": rel_prof, "job": job, "source": str(src.relative_to(REPO)),
                "sha256": sha(dst), "judge_speedup": (d.get("summary") or {}).get("speedup"),
                "source_mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(s_m)),
                "profile_mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(p_m)), "verified": "mtime",
                "frozen": time.strftime("%Y-%m-%d %H:%M:%S")}
    return f"frozen {key}  <- {src.relative_to(REPO)} (judge x{man[key]['judge_speedup']:.4f}, job {job[:8]})"


def check(man: dict) -> int:
    bad = 0
    for key, m in sorted(man.items()):
        f = H200 / key
        if not f.exists():
            print(f"MISSING {key}")
            bad += 1
            continue
        if sha(f) != m["sha256"]:
            print(f"BROKEN  {key}: sha256 differs from MANIFEST.json (edited after freezing?)")
            bad += 1
            continue
        live = REPO / m["source"]
        drift = "" if live.exists() and sha(live) == m["sha256"] else "  (live source changed since: fine, calib uses the copy)"
        print(f"ok      {key}  profile {m['profile']}{drift}")
    want = profiles_from_manifests(pinned_too=False)
    have = {m["profile"] for m in man.values()}
    for p in want:
        if p not in have:
            print(f"UNFROZEN calibration profile {p}: the calibration runs the LIVE file (python3 h200/freeze_calib.py)")
            bad += 1
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("profiles", nargs="*")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    man = load_manifest()
    if a.check:
        bad = check(man)
        print("freeze_calib: OK" if not bad else f"freeze_calib: {bad} problem(s)")
        return 1 if bad else 0
    profs = a.profiles or profiles_from_manifests()
    for p in profs:
        try:
            print(freeze(p, man, a.force))
        except Exception as e:  # noqa: BLE001
            print(f"ERROR {p}: {type(e).__name__}: {e}")
    CALIB.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(man, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
