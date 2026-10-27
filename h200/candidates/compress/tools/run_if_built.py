#!/usr/bin/env python3
"""Launcher for the compress track's Sunday needs_code entries: runs a tool / candidate only once it exists.

  python run_if_built.py NAME [ARGS...]        -> python tools/NAME.py ARGS...
  python run_if_built.py cand:NAME [ARGS...]   -> python h200/judge_replica.py h200/candidates/compress/sunday/NAME.py ARGS...

Missing file -> prints NEEDS_CODE and exits 3 (run_all records "skipped"; it is retried on resume once built).
Names are given without '.py' so run_all --validate does not reject the not-yet-existing file.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
H200 = os.path.normpath(os.path.join(HERE, "..", "..", ".."))


def target(name: str):
    if name.startswith("cand:"):
        return os.path.join(H200, "candidates", "compress", "sunday", name[5:] + ".py"), True
    return os.path.join(HERE, name + ".py"), False


def built(name: str) -> bool:
    return os.path.exists(target(name)[0])


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(2)
    path, is_cand = target(sys.argv[1])
    if not os.path.exists(path):
        print(f"NEEDS_CODE {os.path.relpath(path, os.path.dirname(H200))} is not built yet (see h200/notes/compress.md)")
        print("METRIC status=needs_code")
        sys.exit(3)
    argv = ([sys.executable, os.path.join(H200, "judge_replica.py"), path] if is_cand else [sys.executable, path])
    argv += sys.argv[2:]
    print("run_if_built: " + " ".join(argv), flush=True)
    os.execv(sys.executable, argv)


if __name__ == "__main__":
    main()
