#!/usr/bin/env python3
"""Rehearse operator-preparation step 1 on the PC (box/operator/SESSION_DIFF.md "Preparation"): expand SYNC_FILES.txt as the
preparation does (a directory line = every file under it, minus __pycache__), then require every synced file to be o+r and
every repo-relative parent directory of every synced path, up to the repo root, to be o+rx. Read-only; changes nothing.
This is a rehearsal for this packet's bytes, not T3's receipt (T3 runs the real step in the ops dir before the start).
  python3 -I -B serving/m0e_companion_20261109_v3/tests/check_prep_permissions.py [--json OUT]"""
import json
import stat
import sys
from pathlib import Path

PKT = Path(__file__).resolve().parents[1]
REPO = PKT.parents[1]


def expand() -> list:
    out = []
    for line in (PKT / "box/operator/SYNC_FILES.txt").read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        p = REPO / line
        if line.endswith("/"):
            out += sorted(x.relative_to(REPO).as_posix() for x in p.rglob("*")
                          if x.is_file() and "__pycache__" not in x.relative_to(REPO).parts)
        else:
            out.append(line)
    return out


def main() -> int:
    files = expand()
    missing = [f for f in files if not (REPO / f).is_file()]
    no_r = [f for f in files if (REPO / f).is_file() and not (REPO / f).stat().st_mode & stat.S_IROTH]
    dirs = sorted({p.as_posix() for f in files for p in Path(f).parents if p.as_posix() != "."})
    no_rx = [d for d in dirs if (REPO / d).stat().st_mode & (stat.S_IROTH | stat.S_IXOTH) != (stat.S_IROTH | stat.S_IXOTH)]
    root_ok = REPO.stat().st_mode & stat.S_IXOTH != 0
    own = [f for f in files if f.startswith(PKT.relative_to(REPO).as_posix() + "/")]
    rep = {"synced_files": len(files), "packet_files": len(own), "parent_dirs": len(dirs), "missing": missing[:20],
           "missing_o_r": no_r[:20], "missing_o_rx": no_rx[:20], "repo_root_o_x": root_ok,
           "ok": not missing and not no_r and not no_rx and root_ok}
    if "--json" in sys.argv:
        Path(sys.argv[sys.argv.index("--json") + 1]).write_text(json.dumps(rep, indent=1) + "\n")
    print(f"PREP1 synced files {len(files)} (this packet {len(own)}), parent dirs {len(dirs)}; missing {len(missing)}, "
          f"without o+r {len(no_r)}, dirs without o+rx {len(no_rx)}, repo root o+x {root_ok}: {'OK' if rep['ok'] else 'FAIL'}")
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
