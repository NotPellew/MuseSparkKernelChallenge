"""Negative control for the companion CPU tests: each planted defect must make at least one test fail.

Local verification only; not part of the proposal.

usage (CUDA_VISIBLE_DEVICES set and empty):
  python -I -B tools/planted_defects.py <assembled tree> <scratch dir> <out.json>

Each defect is one text replacement (the old text must occur exactly once) in a copy of
<tree>/python. The CPU companion files then run under real pytest (tools/run_pytest_local.py)
against that copy. The tree itself is never modified.
"""

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
Q = "sglang/srt/layers/quantization/muse_spark_nvfp4_moe.py"
ADM = "sglang/srt/layers/moe/muse_spark_wgs/admission.py"
BUILD = "sglang/srt/layers/moe/muse_spark_wgs/build.py"
RUN = "sglang/srt/layers/moe/muse_spark_wgs/runner.py"
EXP = "sglang/srt/layers/muse_spark_fp4_moe.py"
ST = "sglang/srt/layers/moe/muse_spark_wgs/selftest.py"
FLAG = "layer._derived_weight_cache_error = _FAST_MOE_UPDATE_ERROR"

DEFECTS = {
    "update refusal only on admitted layers (not rank-uniform)": [
        (Q, f"            {FLAG}\n", ""),
        (
            Q,
            "                layer.fast_moe = fast_moe\n",
            f"                layer.fast_moe = fast_moe\n                {FLAG}\n",
        ),
    ],
    "checkpoint layout kept after admission": [
        (
            Q,
            "                for _, native in self._MARLIN_PARAM_ALIASES:\n"
            "                    del layer._parameters[native]\n"
            "                return None\n",
            "                return None\n",
        )
    ],
    "switch ignored": [(Q, "envs.SGLANG_ENABLE_MUSE_SPARK_FAST_MOE.get()", "True")],
    "mixed check on every layer": [(ADM, "        if key not in _MIXED:\n", "        if True:\n")],
    "watchdog never cancelled": [(ADM, "        watchdog.cancel()\n", "        pass\n")],
    "build failure not latched": [
        (
            ADM,
            '        _GIVE_UP.append(f"extension build/load: {type(exc).__name__}: {exc}")\n',
            "        pass\n",
        )
    ],
    "banks pinned by module state": [
        (
            ADM,
            "    fast.owner_buffers = layer._buffers\n",
            "    fast.owner_buffers = layer._buffers\n"
            '    globals().setdefault("_PINNED", []).append(fast)\n',
        )
    ],
    "extension rebuilt per layer": [(BUILD, "    if defines not in _LOADED:\n", "    if True:\n")],
    "scratch reallocated per call": [(RUN, "    if idx not in _SHARED:\n", "    if True:\n")],
    "forward never takes the fast path": [
        (EXP, "        if self.fast_moe is not None:\n", "        if False:\n")
    ],
    "self-test without the 32-row calls (v2)": [
        (ST, "    rows = _ISO_TOKENS // runner.LOCAL_EXPERTS\n", "    rows = _ISO_TOKENS\n")
    ],
    "self-test without the T8 empty-route launch (v2)": [
        (ST, "_EMPTY_TOKENS = (8, 40)", "_EMPTY_TOKENS = (40,)")
    ],
}  # fmt: skip


def main() -> int:
    tree, scratch, out = (Path(a).resolve() for a in sys.argv[1:4])
    files = sorted(
        str(p.relative_to(HERE))
        for p in (HERE / "test/registered/unit").rglob("test_*.py")
    )
    runner = [sys.executable, "-I", "-B", str(HERE / "tools/run_pytest_local.py")]
    results, ok = {}, True
    for name, edits in DEFECTS.items():
        mutant = scratch / re.sub(r"\W+", "_", name)
        if mutant.exists():
            shutil.rmtree(mutant)
        shutil.copytree(tree / "python", mutant / "python")
        for rel, old, new in edits:
            path = mutant / "python" / rel
            text = path.read_text()
            assert text.count(old) == 1, (name, rel, text.count(old))
            path.write_text(text.replace(old, new))
        cmd = runner + [
            str(mutant),
            "-q",
            "-p",
            "no:cacheprovider",
            f"--rootdir={tree}",
        ]
        p = subprocess.run(cmd + files, cwd=tree, capture_output=True, text=True)
        failed = sorted(set(re.findall(r"^FAILED (\S+)", p.stdout, re.M)))
        summary = [
            ln for ln in p.stdout.splitlines() if re.match(r"^=+ .* in [\d.]+s", ln)
        ]
        results[name] = {"rc": p.returncode, "failed": failed, "summary": summary}
        ok &= p.returncode != 0 and bool(failed)
        shutil.rmtree(mutant)
        print(f"{name}: rc {p.returncode}, {len(failed)} failing tests")
    out.write_text(json.dumps({"defects": results, "all_caught": ok}, indent=1) + "\n")
    print("ALL CAUGHT" if ok else "SOME DEFECT NOT CAUGHT")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
