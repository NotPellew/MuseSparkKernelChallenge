"""Assemble a single-file candidate: base file + optional appended modules (lab batteries, overrides).

usage: python dev/r2/build.py <base.py> <out.py> [--lab lab_a.py] [--extra file.py ...] [--set NAME=VALUE ...]

--lab   appends the file and calls _lab_main(state, weights, t_start) at the end of prepare() (try/except),
        and registers ic_probe in the wstream module's function list.
--extra appends a file verbatim (e.g. table overrides / new kernels); it may define _post_prepare(state, weights,
        t_start), which is called before the lab hook.
--set   rewrites a top-level `NAME = ...` assignment (first occurrence).
"""
import argparse
import re
import sys

HOOK_ANCHOR = '    print(f"[prepare] {time.time() - t_start:.1f}s", flush=True)\n    return state\n'
HOOK = '''    if "_post_prepare" in globals():
        _post_prepare(state, weights, t_start)
    if LAB and "_lab_main" in globals():
        try:
            _lab_main(state, weights, t_start)
        except Exception as e:  # noqa: BLE001
            print(f"LAB FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)
            try:
                torch.cuda.synchronize()
            except Exception:  # noqa: BLE001
                pass
'''
HOOK_FINAL = '''    if "_post_prepare" in globals():
        _post_prepare(state, weights, t_start)
'''
FUNCS_OLD = 'functions=["ws_launch", "ws_max_clusters", "ws_smem", "ws_memset"]'
FUNCS_NEW = 'functions=["ws_launch", "ws_max_clusters", "ws_smem", "ws_memset"] + (["ic_probe"] if LAB else [])'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("out")
    ap.add_argument("--lab", default=None)
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--nolab", action="store_true", help="final file: only the _post_prepare hook, no LAB flag/hook")
    a = ap.parse_args()
    src = open(a.base).read()
    assert src.startswith("# okc: problem=muse_bf16_proj"), "first line"
    assert HOOK_ANCHOR in src, "prepare anchor not found"
    if a.nolab:
        src = src.replace(HOOK_ANCHOR, HOOK_FINAL + HOOK_ANCHOR, 1)
    else:
        src = src.replace(HOOK_ANCHOR, HOOK + HOOK_ANCHOR, 1)
    if FUNCS_OLD in src:
        src = src.replace(FUNCS_OLD, FUNCS_NEW, 1)
    # LAB flag right after TUNE
    if a.nolab:
        pass
    elif "\nTUNE = " in src:
        src = src.replace("\nTUNE = ", f"\nLAB = {bool(a.lab)}\nTUNE = ", 1)
    else:
        src = src.replace("\nM_BUCKETS = ", f"\nLAB = {bool(a.lab)}  # lab hooks (check runs only)\nM_BUCKETS = ", 1)
    for kv in a.set:
        name, val = kv.split("=", 1)
        src, n = re.subn(rf"^{re.escape(name)} = .*$", f"{name} = {val}", src, count=1, flags=re.M)
        assert n == 1, f"--set {name}: not found"
    for f in a.extra:
        src += "\n\n# ======== appended: " + f.split("/")[-1] + "\n" + open(f).read()
    if a.lab:
        src += "\n\n# ======== appended lab: " + a.lab.split("/")[-1] + "\n" + open(a.lab).read()
    open(a.out, "w").write(src)
    print(f"wrote {a.out} ({len(src.splitlines())} lines)")


if __name__ == "__main__":
    sys.exit(main())
