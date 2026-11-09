"""v14 REPORT ONLY: the operator-prep permission rule (SESSION_DIFF.md Preparation step 1) for the companion files the
session now syncs, plus the packet's new files: every file o+r, every parent directory up to the repo root o+rx. Also the
expansion of SYNC_FILES.txt's companion line (exactly the 8 pinned files, no __pycache__). Read only."""
import stat, sys
from pathlib import Path
ROOT = Path("/home/yannic/Documents/Repos/MuseSparkKernelChallenge")
P = ROOT / "serving/m0e_20261109_v15"
comp = sorted(p for p in (ROOT / "serving/m0e_reshape_20261109_v4_companion/test").rglob("*") if p.is_file())
files = comp + [P / "manifest/a55ab7d5_test_pytest.ini", P / "box/report_only.sh", P / "box/companion_tree.sh", P / "box/companion.py", P / "tests/test_companion.py", P / "tests/test_report_only_isolation.py"]
bad, dirs = [], set()
for f in files:
    if not f.stat().st_mode & stat.S_IROTH:
        bad.append(f"file not o+r: {f.relative_to(ROOT)} {oct(f.stat().st_mode & 0o777)}")
    d = f.parent
    while True:
        dirs.add(d)
        if d == ROOT:
            break
        d = d.parent
for d in sorted(dirs):
    m = d.stat().st_mode
    if not (m & stat.S_IROTH and m & stat.S_IXOTH):
        bad.append(f"dir not o+rx: {d} {oct(m & 0o777)}")
rel = [str(p.relative_to(ROOT / "serving/m0e_reshape_20261109_v4_companion")) for p in comp]
sys.path.insert(0, str(P / "box"))
import companion  # noqa: E402
want = sorted(k for k in companion.PINNED if k != "test/pytest.ini")
ok = not bad and rel == want
print(f"files {len(files)}, parent dirs {len(dirs)}, missing permissions {bad}; the sync line expands to {len(rel)} files = the 8 pinned: {rel == want}")
print(f"COMPANION_SYNC_PERMS {'1/1' if ok else '0/1'} OK")
sys.exit(0 if ok else 1)
