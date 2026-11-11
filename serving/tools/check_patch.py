#!/usr/bin/env python3
"""Check a serving-track patch against the published patch rules.

Usage:
    python serving/tools/check_patch.py patch.diff          # report + exit code
    python serving/tools/check_patch.py - < patch.diff      # from stdin
    python serving/tools/check_patch.py --json patch.diff
    python serving/tools/check_patch.py --selftest          # runs the built-in tests

Rules (serving/RULES.md, llms.txt, GET /api/v1/serving.rules):
  * unified diff against the base commit, only files under python/sglang/
  * nothing under python/sglang/srt/model_loader/
  * only .py .cu .cuh .h .hpp .c .cc .cpp .json
  * no renames, no mode changes, no binary patches, no empty new files (live API summary, 2026-11-11)
  * no added line longer than 400 characters
  * the whole diff is at most 409,600 bytes (400 KB; GET /api/v1/serving rules.max_patch_bytes)
  * (extra, from the recon: nothing matching the judge's forbidden tokens)

Exit code: 0 clean, 1 violations, 2 usage/parse error.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field

PREFIX = "python/sglang/"
DENY_PREFIX = "python/sglang/srt/model_loader/"
ALLOWED_EXT = (
    ".py",
    ".cu",
    ".cuh",
    ".h",
    ".hpp",
    ".c",
    ".cc",
    ".cpp",
    ".json",
)
MAX_LINE = 400
MAX_BYTES = 409600  # 400 KB (serving_api.json rules.max_patch_bytes, 2026-11-05); was 720 KB

# Assembled so this file never contains the tokens it looks for. The API's rules.forbidden_words, in its order
# (serving/organizer_snapshot_20261110T1646Z/serving_api.json: the 2026-11-09 change added the sixth entry).
_FORBIDDEN = (
    "kc" + "-secret",
    "KC" + "_RESULT",
    "KC" + "_SERVING",
    "KC" + "_GATE",
    "/kc" + "-job",
    "/kc" + "-root",
    "result" + "_secret",
    "service" + "account",
    "SIMU" + "LATE",
)

_HUNK_RE = re.compile(r"^@@ -\d+(?:,(\d+))? \+\d+(?:,(\d+))? @@")
_DIFF_GIT_RE = re.compile(r"^diff --git (?:a/)?(\S+) b/(\S+)$")


@dataclass
class FilePatch:
    old_path: str = ""
    new_path: str = ""
    header: list[str] = field(default_factory=list)
    added: list[tuple[int, str]] = field(default_factory=list)  # (lineno, content)
    hunks: int = 0
    from_git: bool = False

    @property
    def path(self) -> str:
        return self.new_path if self.new_path != "/dev/null" else self.old_path


@dataclass
class Report:
    violations: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    files: list[FilePatch] = field(default_factory=list)
    size: int = 0
    added_lines: int = 0
    removed_lines: int = 0
    longest_added: int = 0

    @property
    def ok(self) -> bool:
        return not self.violations

    def as_dict(self) -> dict:
        return {
            "ok": self.ok,
            "size_bytes": self.size,
            "size_limit": MAX_BYTES,
            "files": len(self.files),
            "paths": [f.path for f in self.files],
            "added_lines": self.added_lines,
            "removed_lines": self.removed_lines,
            "longest_added_line": self.longest_added,
            "violations": self.violations,
            "warnings": self.warnings,
        }


def _clean_path(raw: str) -> str:
    raw = raw.strip()
    if "\t" in raw:  # timestamps in plain `diff -u` output
        raw = raw.split("\t", 1)[0]
    if raw.startswith("a/") or raw.startswith("b/"):
        raw = raw[2:]
    return raw


def parse_diff(text: str) -> list[FilePatch]:
    """Split a unified diff into per-file records, tolerating git and plain -u."""
    files: list[FilePatch] = []
    cur: FilePatch | None = None
    in_hunk = False
    new_lineno = 0

    for raw in text.splitlines():
        if raw.startswith("diff --git "):
            m = _DIFF_GIT_RE.match(raw)
            if m:
                cur = FilePatch(old_path=m.group(1), new_path=m.group(2), from_git=True)
            else:
                cur = FilePatch(from_git=True)
            cur.header.append(raw)
            files.append(cur)
            in_hunk = False
            continue
        if raw.startswith("--- ") and not in_hunk:
            if cur is None or not (cur.from_git and cur.hunks == 0):
                cur = FilePatch()
                files.append(cur)
            cur.old_path = _clean_path(raw[4:])
            cur.header.append(raw)
            continue
        if raw.startswith("+++ ") and not in_hunk:
            if cur is None:
                cur = FilePatch()
                files.append(cur)
            cur.new_path = _clean_path(raw[4:])
            cur.header.append(raw)
            continue
        if cur is None:
            if raw.strip():
                cur = FilePatch()
                files.append(cur)
                cur.header.append(raw)
            continue
        m = _HUNK_RE.match(raw)
        if m:
            cur.hunks += 1
            in_hunk = True
            new_lineno = int(re.search(r"\+(\d+)", raw).group(1))
            cur.header.append(raw)
            continue
        if not in_hunk:
            cur.header.append(raw)
            continue
        if raw.startswith("+"):
            cur.added.append((new_lineno, raw[1:]))
            new_lineno += 1
        elif raw.startswith("-"):
            pass
        elif raw.startswith(" ") or raw == "":
            new_lineno += 1
        else:  # "\ No newline at end of file" and friends
            pass
    return files


def check(text: str, size: int | None = None) -> Report:
    rep = Report(size=len(text.encode()) if size is None else size)
    files = parse_diff(text)
    rep.files = files

    # Binary markers are stream-level, not file-level: catch them anywhere.
    for lineno, line in enumerate(text.splitlines(), 1):
        if line.startswith("GIT binary patch"):
            rep.violations.append(f"line {lineno}: binary patch (GIT binary patch)")
        elif re.match(r"^Binary files .* differ$", line):
            rep.violations.append(f"line {lineno}: binary patch ({line})")

    named = [f for f in files if f.old_path or f.new_path]
    if not named:
        rep.violations.append("no file header found: this is not a unified diff")
        return rep

    for f in files:
        if not (f.old_path or f.new_path):
            continue
        name = f.path
        # --- structural header lines -------------------------------------
        for line in f.header:
            if line.startswith("rename from ") or line.startswith("rename to "):
                rep.violations.append(f"{name}: rename")
            elif line.startswith("old mode ") or line.startswith("new mode "):
                rep.violations.append(f"{name}: mode change ({line})")
            elif line.startswith("new file mode ") or line.startswith("deleted file mode "):
                mode = line.split()[-1]
                if mode not in ("100644", "100755"):
                    rep.violations.append(f"{name}: unsupported file mode {mode}")
            elif line.startswith("similarity index ") or line.startswith("copy from "):
                rep.violations.append(f"{name}: rename/copy")

        if (
            f.old_path
            and f.new_path
            and f.old_path != "/dev/null"
            and f.new_path != "/dev/null"
            and f.old_path != f.new_path
        ):
            rep.violations.append(
                f"{name}: rename or path change ({f.old_path} -> {f.new_path})"
            )
        if not f.hunks and not any(
            h.startswith(("new file mode", "deleted file mode")) for h in f.header
        ):
            rep.warnings.append(f"{name}: no hunks (header only)")

        if not f.added and (
            f.old_path == "/dev/null" or any(h.startswith("new file mode ") for h in f.header)
        ):
            rep.violations.append(f"{name}: empty new file (adds no content)")

        # --- path rules ---------------------------------------------------
        for p in {f.old_path, f.new_path} - {"/dev/null", ""}:
            if not p.startswith(PREFIX):
                rep.violations.append(f"{p}: outside {PREFIX}")
            elif p.startswith(DENY_PREFIX):
                rep.violations.append(f"{p}: under the forbidden {DENY_PREFIX}")
            if not p.lower().endswith(ALLOWED_EXT):
                rep.violations.append(
                    f"{p}: extension not allowed (want one of {', '.join(ALLOWED_EXT)})"
                )

        # --- added-line rules --------------------------------------------
        for lineno, content in f.added:
            rep.added_lines += 1
            if len(content) > rep.longest_added:
                rep.longest_added = len(content)
            if len(content) > MAX_LINE:
                rep.violations.append(
                    f"{name}:{lineno}: added line is {len(content)} chars "
                    f"(limit {MAX_LINE})"
                )
            low = content.lower()
            for token in _FORBIDDEN:
                if token.lower() in low:
                    rep.violations.append(
                        f"{name}:{lineno}: forbidden token {token!r}"
                    )

    # removed lines are counted for the summary only
    removed = 0
    for line in text.splitlines():
        if line.startswith("-") and not line.startswith("---"):
            removed += 1
    rep.removed_lines = removed

    if rep.size > MAX_BYTES:
        rep.violations.append(
            f"diff is {rep.size} bytes, over the {MAX_BYTES}-byte (400 KB) limit "
            f"by {rep.size - MAX_BYTES}"
        )

    # de-duplicate while keeping order (a path can be reported twice)
    seen: set[str] = set()
    rep.violations = [v for v in rep.violations if not (v in seen or seen.add(v))]
    return rep


# --------------------------------------------------------------------------- self-test
_CLEAN = """\
diff --git a/python/sglang/srt/layers/muse_spark_fp4_moe.py b/python/sglang/srt/layers/muse_spark_fp4_moe.py
index 1111111..2222222 100644
--- a/python/sglang/srt/layers/muse_spark_fp4_moe.py
+++ b/python/sglang/srt/layers/muse_spark_fp4_moe.py
@@ -576,3 +576,5 @@ class MuseSpark1xFp4Experts(nn.Module):
     def _forward_marlin(self):
-        return marlin()
+        if self._ours():
+            return self._ours_forward()
+        return marlin()
diff --git a/python/sglang/srt/layers/moe/muse_moe_ours.cu b/python/sglang/srt/layers/moe/muse_moe_ours.cu
new file mode 100644
--- /dev/null
+++ b/python/sglang/srt/layers/moe/muse_moe_ours.cu
@@ -0,0 +1,2 @@
+// SPDX-License-Identifier: Apache-2.0
+EXTERN_C void muse_moe();
diff --git a/python/sglang/srt/layers/moe/table.json b/python/sglang/srt/layers/moe/table.json
new file mode 100644
--- /dev/null
+++ b/python/sglang/srt/layers/moe/table.json
@@ -0,0 +1,1 @@
+{"8": [1, 2], "32": [3, 4]}
"""


def _mutate(old: str, new: str, base: str = _CLEAN) -> str:
    assert old in base, old
    return base.replace(old, new, 1)


def _cases() -> list[tuple[str, str, bool, str]]:
    """(name, diff text, should_pass, expected substring in the violation)."""
    long_line = "+" + "x = 1  # " + "z" * 420
    cases = [
        ("clean patch", _CLEAN, True, ""),
        (
            "outside python/sglang",
            _mutate(
                "a/python/sglang/srt/layers/moe/table.json",
                "a/examples/table.json",
            ).replace("b/python/sglang/srt/layers/moe/table.json", "b/examples/table.json"),
            False,
            "outside python/sglang/",
        ),
        (
            "model_loader",
            _mutate(
                "a/python/sglang/srt/layers/moe/table.json",
                "a/python/sglang/srt/model_loader/table.json",
            ).replace(
                "b/python/sglang/srt/layers/moe/table.json",
                "b/python/sglang/srt/model_loader/table.json",
            ),
            False,
            "model_loader",
        ),
        (
            "bad extension",
            _mutate(
                "a/python/sglang/srt/layers/moe/table.json",
                "a/python/sglang/srt/layers/moe/table.txt",
            ).replace(
                "b/python/sglang/srt/layers/moe/table.json",
                "b/python/sglang/srt/layers/moe/table.txt",
            ),
            False,
            "extension not allowed",
        ),
        (
            "rename",
            "diff --git a/python/sglang/x.py b/python/sglang/y.py\n"
            "similarity index 100%\n"
            "rename from python/sglang/x.py\n"
            "rename to python/sglang/y.py\n",
            False,
            "rename",
        ),
        (
            "mode change",
            _mutate(
                "index 1111111..2222222 100644",
                "old mode 100644\nnew mode 100755\nindex 1111111..2222222",
            ),
            False,
            "mode change",
        ),
        (
            "binary",
            _mutate(
                "diff --git a/python/sglang/srt/layers/moe/table.json",
                "GIT binary patch\ndiff --git a/python/sglang/srt/layers/moe/table.json",
            ),
            False,
            "binary",
        ),
        (
            "long added line",
            _mutate("+// SPDX-License-Identifier: Apache-2.0", long_line),
            False,
            "chars (limit 400)",
        ),
        (
            "forbidden token",
            _mutate("+EXTERN_C void muse_moe();", "+// " + _FORBIDDEN[0]),
            False,
            "forbidden token",
        ),
        (
            "empty new file",
            _CLEAN
            + "diff --git a/python/sglang/empty.py b/python/sglang/empty.py\n"
            "new file mode 100644\n"
            "index 0000000..e69de29\n",
            False,
            "empty new file",
        ),
        (
            "new file with one line",
            _CLEAN
            + "diff --git a/python/sglang/one.py b/python/sglang/one.py\n"
            "new file mode 100644\n"
            "--- /dev/null\n"
            "+++ b/python/sglang/one.py\n"
            "@@ -0,0 +1 @@\n"
            "+x = 1\n",
            True,
            "",
        ),
        (
            "empty deleted file (unchanged: passes, header-only deletion)",
            _CLEAN
            + "diff --git a/python/sglang/gone.py b/python/sglang/gone.py\n"
            "deleted file mode 100644\n"
            "index e69de29..0000000\n",
            True,
            "",
        ),
        (
            "not a diff",
            "hello, this is a README\n",
            False,
            "not a unified diff",
        ),
    ]
    return cases


def _padded(size: int) -> str:
    """The clean diff plus one new file whose added lines bring the whole diff to exactly `size` bytes."""
    head = _CLEAN + (
        "diff --git a/python/sglang/pad.py b/python/sglang/pad.py\n"
        "new file mode 100644\n"
        "--- /dev/null\n"
        "+++ b/python/sglang/pad.py\n"
    )
    line = "+# pad " + "y" * 92 + "\n"  # 100 bytes
    est = (size - len(head)) // len(line)
    for n in range(est + 2, max(0, est - 3), -1):
        hunk = f"@@ -0,0 +1,{n + 1} @@\n"
        rest = size - len(head) - len(hunk) - n * len(line)
        if 3 <= rest <= len(line):
            return head + hunk + line * n + "+#" + "z" * (rest - 3) + "\n"
    raise ValueError(size)


def selftest() -> int:
    failures = 0
    for name, text, should_pass, needle in _cases():
        rep = check(text)
        good = rep.ok == should_pass and (
            should_pass or any(needle in v for v in rep.violations)
        )
        status = "ok  " if good else "FAIL"
        print(f"  [{status}] {name}: ok={rep.ok} want={should_pass}")
        if not good:
            failures += 1
            for v in rep.violations:
                print(f"         ! {v}")
            if not rep.violations:
                print("         ! (no violations reported)")

    # size limit: exactly MAX_BYTES passes, one byte more fails, and so does the 400-720 KB interval the old
    # 720 KB ceiling let through (a 424,365-byte diff was reported clean)
    for size, want in ((MAX_BYTES, True), (MAX_BYTES + 1, False), (424365, False), (737280, False)):
        big = _padded(size)
        rep = check(big)
        good = rep.size == size and rep.ok == want and (want or any("over the" in v for v in rep.violations))
        print(f"  [{'ok  ' if good else 'FAIL'}] size limit: {rep.size} bytes, ok={rep.ok} want={want}")
        if not good:
            failures += 1

    # a 400-char line is allowed, 401 is not
    for n, want in ((400, True), (401, False)):
        text = _mutate("+// SPDX-License-Identifier: Apache-2.0", "+" + "a" * n)
        rep = check(text)
        good = rep.ok == want
        print(f"  [{'ok  ' if good else 'FAIL'}] {n}-char added line: ok={rep.ok} want={want}")
        if not good:
            failures += 1

    # every forbidden word is caught on an added line, in any case and inside a longer path; the word added on
    # 2026-11-09 by name, and the list has the API's nine entries. A shorter prefix of a word is not caught.
    root = "/kc" + "-root"
    good = root in _FORBIDDEN and len(_FORBIDDEN) == 9
    print(f"  [{'ok  ' if good else 'FAIL'}] forbidden list: {len(_FORBIDDEN)} words, the 2026-11-09 word included")
    failures += not good
    probes = [(t, False) for t in _FORBIDDEN] + [(root.upper(), False), ("/data" + root + "/x", False), ("/kc" + "-ro", True)]
    for word, want in probes:
        rep = check(_mutate("+EXTERN_C void muse_moe();", "+// " + word))
        good = rep.ok == want and (want or any("forbidden token" in v for v in rep.violations))
        print(f"  [{'ok  ' if good else 'FAIL'}] forbidden word probe #{probes.index((word, want))}: ok={rep.ok} want={want}")
        failures += not good

    print(f"selftest: {'PASS' if failures == 0 else f'{failures} FAILED'}")
    return 0 if failures == 0 else 1


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("patch", nargs="?", help="unified diff file, or - for stdin")
    ap.add_argument("--json", action="store_true", help="machine-readable report")
    ap.add_argument("--selftest", action="store_true", help="run the built-in tests")
    args = ap.parse_args(argv)

    if args.selftest:
        return selftest()
    if not args.patch:
        ap.print_help()
        return 2
    try:
        if args.patch == "-":
            text = sys.stdin.read()
        else:
            with open(args.patch, "r", encoding="utf-8", errors="surrogateescape") as fh:
                text = fh.read()
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    rep = check(text)
    if args.json:
        print(json.dumps(rep.as_dict(), indent=2))
    else:
        print(f"patch    {args.patch}")
        print(f"size     {rep.size} / {MAX_BYTES} bytes"
              f"  ({100.0 * rep.size / MAX_BYTES:.1f}% of 400 KB)")
        print(f"files    {len(rep.files)}")
        for f in rep.files:
            print(f"  {f.path}  (+{len(f.added)} lines, {f.hunks} hunks)")
        print(f"lines    +{rep.added_lines} / -{rep.removed_lines}"
              f"  longest added line {rep.longest_added} / {MAX_LINE}")
        for w in rep.warnings:
            print(f"warning  {w}")
        if rep.ok:
            print("result   CLEAN")
        else:
            print(f"result   {len(rep.violations)} VIOLATION(S)")
            for v in rep.violations:
                print(f"  - {v}")
    return 0 if rep.ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
