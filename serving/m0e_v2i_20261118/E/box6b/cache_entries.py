"""Count newly materialized native/Triton binaries across each cold-node arm."""
import json
from pathlib import Path, PurePosixPath
import sys

from setup import require

SUFFIXES = {".so", ".cubin"}


def snapshot(root):
    entries = {}
    for item in root.rglob("*"):
        if item.suffix in SUFFIXES and item.is_file():
            entries[item.relative_to(root).as_posix()] = item.stat().st_size
    return entries


def read(path):
    value = json.loads(path.read_bytes())
    for name, size in value.items():
        rel = PurePosixPath(name)
        require(not rel.is_absolute() and ".." not in rel.parts and rel.suffix in SUFFIXES
                and type(size) is int and size >= 0, "invalid cache entry")
    return value


def changes(raw, attempted, shipped):
    previous = None
    by_arm = {}
    for entry in attempted:
        before = read(raw/entry/"cache-before.json")
        after = read(raw/entry/"cache-after.json")
        if previous is None:
            require(set(before) == set(shipped), "initial compiler cache inventory")
        else:
            require(previous == before, "compiler cache changed between arms")
        by_arm[entry.removeprefix("trace-")] = dict(
            new={n: after[n] for n in sorted(after.keys() - before.keys())},
            resized={n:[before[n], after[n]] for n in sorted(after.keys() & before.keys()) if after[n] != before[n]},
            removed={n: before[n] for n in sorted(before.keys() - after.keys())},
        )
        previous = after
    return by_arm


if __name__ == "__main__":
    root, destination = map(Path, sys.argv[1:])
    with destination.open("x") as fp:
        json.dump(snapshot(root), fp, sort_keys=True)
