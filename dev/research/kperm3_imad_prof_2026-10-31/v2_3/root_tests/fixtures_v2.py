"""Explicit synthetic v2.2 receipt fixtures; never hardware evidence."""
import copy
import importlib.util
from pathlib import Path

_path = Path(__file__).resolve().parents[2] / "v2/tests/fixtures_v2.py"
_spec = importlib.util.spec_from_file_location("sealed_v2_fixtures", _path)
_old = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_old)
_manifest = _old.manifest


def manifest(arm, run_id, pid, okc=1, over=None):
    m = _manifest(arm, run_id, pid, okc, over)
    path, digest = "/synthetic/okc_moe_main.so", "a" * 64
    record = {"dev": "00:01", "inode": 1234, "size": 8192, "perms": ["r-xp"], "deleted": False,
              "exec": True, "hashed": True, "identity_ok": True, "sha256": digest}
    receipt = {"files": {path: record}, "pseudo": [], "problems": [], "n_files": 1, "n_hashed": 1,
               "n_exec": 1, "seconds": 0.1}
    m.update(driver="v2.2", schema="kpip_drv_v22/1", python_isolated=True,
             events=["prepare", "path_gate", "prechecks", "marker_jit", "warm", "receipt_baseline",
                     "profiler_start", "profiler_stop", "profiled_checks", "post_fresh", "receipt_post"],
             warm={str(i): {"calls": 2, "role": "warm", "profiled": False, "checked": False} for i in _old.SHAPES},
             profiled_checks=[{"shape": i, "T": _old.T[i], "launch": L, "marker_grid": i * 100 + L + 1,
                               "role": "profiled", "meta_unchanged": True, "meta_diff": [], "numeric_ok": True,
                               "ok": True, "raw_bytes": 1024, "raw_sha256": "b" * 64, "msg": "FAKE exact"}
                              for i in _old.SHAPES for L in range(3)],
             profiled_check_counts={"expected": 9, "retained": 9, "checked": 9, "passed": 9, "failed": [],
                                    "population_exact": True, "warm_checked": 0},
             receipt_baseline=copy.deepcopy(receipt), receipt_post=copy.deepcopy(receipt),
             receipt_mid={"fail": [], "diag": [], "n_files": 1}, receipt_diff=[],
             receipt_scope="SYNTHETIC CPU fixture; no loaded GPU-code evidence.")
    m["ext_main"].update(realpath=path, sha256=digest, mapped=True, identity_ok=True, mapped_sha256=digest,
                         mapped_inode=1234, mapped_dev="00:01")
    for i in _old.SHAPES:
        m["post_checks"][str(i)].update(profiled_launches_checked=3, meta_end_unchanged=True, meta_end_diff=[],
                                       cache_history_rows_changed=0)
    return m


_old.manifest = manifest
for _name in dir(_old):
    if not _name.startswith("_") and _name != "manifest":
        globals()[_name] = getattr(_old, _name)

# v2.3 prospective contract explicitly requires elapsed cycles in addition to clock.
_old.METRICS.append("sm__cycles_elapsed.avg")
_old.UNITS["sm__cycles_elapsed.avg"] = "cycle"
_arm_rows = _old.arm_rows
def arm_rows(*args, **kwargs):
    rows = _arm_rows(*args, **kwargs)
    for row in rows:
        if row["kind"] == "moe":
            row["sm__cycles_elapsed.avg"] = 150000.0
    return rows
_old.arm_rows = arm_rows
