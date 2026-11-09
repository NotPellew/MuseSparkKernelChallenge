"""Show that the companion files enter SGLang's pinned CI (a55ab7d5) on an assembled tree.

Local verification only; not part of the proposal.

usage: python -I -B tools/ci_collect.py <tree> <out.json> [<old companion dir>]

With the tree as the working directory, this runs a55ab7d5's own code, nothing re-implemented:
1. ci_register.collect_tests(sanity_check=True) over every test/registered file, as
   test/run_suite.py:394-407 globs and collects them;
2. test/run_suite.py main() for the suites the files register to, with --auto-partition flags as the
   workflows pass them. Only run_unittest_files is replaced, by a recorder, so no test executes.
   tabulate, absent here, is a minimal stand-in used only for the printed table;
3. the three registry pre-commit hooks (.pre-commit-config.yaml:110-126);
4. the generic hooks that apply to new test files, re-implemented: end-of-file-fixer,
   trailing-whitespace, check-ast and debug-statements;
5. optionally, collect_tests on the old companion files, which must still fail (the check
   discriminates).
Exit 1 if a companion file is missing from its suite, or if a check fails on one.
"""

import ast
import glob
import json
import os
import runpy
import subprocess
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
COMPANION = sorted(str(p.relative_to(HERE)) for p in (HERE / "test").rglob("*.py"))
SUITES = [
    ["--hw", "cpu", "--suite", "base-a-test-cpu"],
    # pr-test-jit-kernel.yml:55-62,112: two LPT partitions of base-b-kernel-unit-test-1-gpu-large.
    ["--hw", "cuda", "--suite", "base-b-kernel-unit-test-1-gpu-large",
     "--auto-partition-id", "0", "--auto-partition-size", "2"],
    ["--hw", "cuda", "--suite", "base-b-kernel-unit-test-1-gpu-large",
     "--auto-partition-id", "1", "--auto-partition-size", "2"],
]  # fmt: skip


def _stub_tabulate():
    m = types.ModuleType("tabulate")

    def tabulate(rows, headers=(), tablefmt=None, **kwargs):
        lines = [" | ".join(map(str, headers))] if headers else []
        return "\n".join(lines + [" | ".join(map(str, r)) for r in rows])

    m.tabulate = tabulate
    sys.modules["tabulate"] = m


def _run_suite_listings(tree: Path):
    recorded = []
    utils = types.ModuleType("sglang.test.ci.ci_utils")

    def run_unittest_files(files, **kwargs):
        recorded.append([(f.filename, f.est_time) for f in files])
        return 0

    utils.run_unittest_files = run_unittest_files
    sys.modules["sglang.test.ci.ci_utils"] = utils
    mod = runpy.run_path(str(tree / "test/run_suite.py"), run_name="run_suite")
    out = []
    for argv in SUITES:
        recorded.clear()
        sys.argv = ["run_suite.py", *argv]
        try:
            mod["main"]()
            code = 0
        except SystemExit as exc:
            code = exc.code
        files = recorded[0] if recorded else []
        rel = [(os.path.relpath(f, tree), t) for f, t in files]
        out.append(
            {
                "argv": argv,
                "exit": code,
                "n_files": len(rel),
                "companion": [(f, t) for f, t in rel if f in COMPANION],
            }
        )
    return out


def _generic_hooks(path: Path):
    text = path.read_bytes()
    problems = []
    if not text.endswith(b"\n") or text.endswith(b"\n\n"):
        problems.append("end-of-file-fixer: must end in exactly one newline")
    for i, line in enumerate(text.split(b"\n"), 1):
        if line.rstrip(b" \t\r") != line:
            problems.append(f"trailing-whitespace: line {i}")
    tree = ast.parse(text, filename=str(path))  # check-ast
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and getattr(node.func, "id", None) == "breakpoint"
        ):
            problems.append(f"debug-statements: breakpoint() at line {node.lineno}")
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] + [getattr(node, "module", None) or ""]
            if any(n.split(".")[0] in ("pdb", "ipdb", "pudb") for n in names):
                problems.append(
                    f"debug-statements: debugger import at line {node.lineno}"
                )
    return problems


def main() -> int:
    tree, out_path = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
    old = Path(sys.argv[3]).resolve() if len(sys.argv) > 3 else None
    os.chdir(tree)
    sys.path.insert(0, str(tree / "python"))
    _stub_tabulate()
    from sglang.test.ci import ci_register as cr

    report, ok = {"companion": COMPANION}, True

    # 1. collect_tests over every registered file, as run_suite.py does.
    files = sorted(
        f
        for f in glob.glob("test/registered/**/*.py", recursive=True)
        if os.path.basename(f) not in ("conftest.py", "__init__.py")
    )
    missing = [f for f in COMPANION if f not in files]
    regs = cr.collect_tests(files, sanity_check=True)  # raises on any broken file
    report["collect_all"] = {
        "files": len(files),
        "registries": len(regs),
        "raised": False,
    }
    per_file = {}
    for f in COMPANION:
        registries, has_main = cr.ut_parse_one_file(f)
        per_file[f] = {
            "has_main_entry": has_main,
            "registries": [
                {
                    "backend": r.backend.name,
                    "suite": r.effective_suite,
                    "est_time": r.est_time,
                    "disabled": r.disabled,
                }
                for r in registries
            ],
        }
        ok &= has_main and bool(registries)
    report["per_file"], report["missing_from_glob"] = per_file, missing
    ok &= not missing

    # 2. run_suite.py's own selection for each suite.
    listings = _run_suite_listings(tree)
    report["run_suite"] = listings
    wanted = {
        f: v["registries"][0]["suite"] for f, v in per_file.items() if v["registries"]
    }
    cpu = {f for f, _ in listings[0]["companion"]}
    gpu = [{f for f, _ in x["companion"]} for x in listings[1:]]
    for f, suite in wanted.items():
        if suite == "base-a-test-cpu":
            ok &= f in cpu
        else:
            ok &= sum(f in g for g in gpu) == 1  # in exactly one of the two partitions
    ok &= all(x["exit"] == 0 for x in listings)

    # 3. the registry hooks, exactly as pre-commit runs them.
    py = [sys.executable, "-I", "-B"]
    hooks = {
        "check-registered-tests": py + ["scripts/lint/check_registered_tests.py"],
        "check-no-bare-pytest-main": py
        + ["scripts/lint/check_no_bare_pytest_main.py", *COMPANION],
        "check-no-registered-tests-in-package": py
        + ["scripts/lint/check_no_registered_tests_in_package.py"],
    }
    report["hooks"] = {}
    for name, cmd in hooks.items():
        p = subprocess.run(cmd, capture_output=True, text=True)
        text = p.stdout + p.stderr
        mentions = [f for f in COMPANION if f in text]
        report["hooks"][name] = {
            "rc": p.returncode,
            "output": text[-4000:],
            "mentions": mentions,
        }
        ok &= p.returncode == 0 and not mentions

    # 4. generic pre-commit hooks on the new files.
    report["generic_hooks"] = {f: _generic_hooks(Path(f)) for f in COMPANION}
    ok &= not any(report["generic_hooks"].values())

    # 5. the old companion files must still fail collection (the check discriminates).
    if old is not None:
        report["old_companion"] = {}
        for f in sorted(old.rglob("test_*.py")):
            try:
                cr.collect_tests([str(f)], sanity_check=True)
                report["old_companion"][str(f.relative_to(old))] = "accepted"
                ok = False
            except ValueError as exc:
                report["old_companion"][str(f.relative_to(old))] = f"ValueError: {exc}"[
                    :200
                ]

    report["verdict"] = "PASS" if ok else "FAIL"
    out_path.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: report[k] for k in ("collect_all", "verdict")}))
    for x in listings:
        print(
            " ".join(x["argv"]), "->", x["n_files"], "files; companion:", x["companion"]
        )
    for name, h in report["hooks"].items():
        print(f"{name}: rc {h['rc']}, mentions companion files: {h['mentions']}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
