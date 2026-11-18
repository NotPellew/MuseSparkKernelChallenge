"""Build/check the full serving patch and its focused delta against frozen B."""
import argparse
import difflib
import hashlib
import os
import re
import subprocess
import tempfile
from pathlib import Path

packet = Path(__file__).resolve().parents[1]
work = Path(os.environ["DEV_JOB_SCRATCH"])
b = (packet.parent / "B/patch.diff").read_bytes()
assert hashlib.md5(b).hexdigest() == "8f97133774f5acf97cd6e2a034392291"
files = ("python/sglang/srt/environ.py", "python/sglang/srt/models/muse_spark.py")


def blob(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()[:7]


def section(name, before, after):
    old = f"a/{name}".encode()
    new = f"b/{name}".encode()
    header = f"diff --git a/{name} b/{name}\nindex {blob(before)}..{blob(after)} 100644\n".encode()
    return header + b"".join(difflib.diff_bytes(difflib.unified_diff,
        before.splitlines(True), after.splitlines(True), old, new))


def sections(data):
    return {part.splitlines()[0].split(b" b/")[1].decode(): part
            for part in re.split(rb"(?=^diff --git )", data, flags=re.M) if part}


def apply_to(path, delta):
    return subprocess.run(["patch", "--batch", "--fuzz=0", "--silent", "-o", "-", str(path)],
                          input=delta, capture_output=True, check=True).stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="publish from the edited scratch tree")
    args = parser.parse_args()
    parts = sections(b)
    delta_path = packet / "tests/boundaries.diff"
    delta = {} if args.write else sections(delta_path.read_bytes())
    if not args.write:
        assert set(delta) == set(files)
    changes = []
    for name in files:
        source = work / "base" / name
        before = apply_to(source, parts[name])
        if args.write:
            assert before == (work / "b" / name).read_bytes()
            after = (work / "e" / name).read_bytes()
        else:
            with tempfile.TemporaryDirectory(dir=work) as tmp:
                parent = Path(tmp) / Path(name).name
                parent.write_bytes(before)
                after = apply_to(parent, delta[name])
        changes.append(section(name, before, after))
        parts[name] = section(name, source.read_bytes(), after)
    for name, data in (("patch.diff", b"".join(parts.values())),
                       ("tests/boundaries.diff", b"".join(changes))):
        path = packet / name
        if args.write:
            path.write_bytes(data)
        else:
            assert data == path.read_bytes(), path
        print(name, len(data), hashlib.md5(data).hexdigest())


if __name__ == "__main__":
    main()
