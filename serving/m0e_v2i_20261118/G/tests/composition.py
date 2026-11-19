"""Compose the G router change on the pinned F patch and check its focused diff."""
import argparse
import difflib
import hashlib
import os
from pathlib import Path
import re
import subprocess

packet = Path(__file__).resolve().parents[1]
work = Path(os.environ["DEV_JOB_SCRATCH"])
model = "python/sglang/srt/models/muse_spark.py"
env = "python/sglang/srt/environ.py"


def sections(data):
    pieces = [p for p in re.split(rb"(?=^diff --git )", data, flags=re.M) if p]
    result = {p.splitlines()[0].split(b" b/")[1].decode(): p for p in pieces}
    assert len(result) == len(pieces)
    return result


def delta(name, old, new):
    def blob(text):
        return hashlib.sha1(f"blob {len(text)}\0".encode() + text).hexdigest()[:7]
    a, b = f"a/{name}".encode(), f"b/{name}".encode()
    return (b"diff --git " + a + b" " + b + b"\n"
            + f"index {blob(old)}..{blob(new)} 100644\n".encode()
            + b"".join(difflib.diff_bytes(difflib.unified_diff, old.splitlines(True),
                                          new.splitlines(True), a, b)))


def apply(name, diff, tree):
    return subprocess.run(["patch", "--batch", "--silent", "--fuzz=0", "-o", "-", str(work / tree / name)],
                          input=diff, capture_output=True, check=True).stdout


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    f = (packet.parent / "F/patch.diff").read_bytes()
    assert hashlib.md5(f).hexdigest() == "da69eb74347d68773f354312f32554bb"
    parts = sections(f)
    old = apply(model, parts[model], "base")
    assert old == (work / "f" / model).read_bytes()
    new = ((work / "g" / model).read_bytes() if args.write else
           apply(model, (packet / "tests/router.diff").read_bytes(), "f"))
    parts[model] = delta(model, (work / "base" / model).read_bytes(), new)
    outputs = {
        "patch.diff": b"".join(parts.values()),
        "tests/router.diff": delta(model, old, new),
        "tests/boundaries.diff": delta(env, (work/"b"/env).read_bytes(), apply(env, parts[env], "base"))
                                 + delta(model, (work/"b"/model).read_bytes(), new),
    }
    for name, data in outputs.items():
        path = packet / name
        if args.write:
            path.write_bytes(data)
        assert path.read_bytes() == data, path
        print(name, len(data), hashlib.md5(data).hexdigest())


if __name__ == "__main__":
    main()
