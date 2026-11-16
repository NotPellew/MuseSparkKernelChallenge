#!/usr/bin/env bash
# The CPU companion (72 cases, seven files) of a patched tree, run as ev4 ran it (serving/m0e_20261112_ev4/box/run_ev1.sh
# :310-317, :383, :394; companion_args.sh COMP_CPU_ARGS): inside the judge image, CUDA hidden, PYTHONPATH = the tree's
# python/, cwd = a directory that holds only that python/ and the companion's test/ (rootdir test/, its pytest.ini).
#   bash companion_cpu.sh <patched tree> <companion dir holding test/> <empty work dir> <out dir> [expect [cause regex]]
#   expect: pass (default; exit 0 iff 72 passed, 0 failed / errors / skipped) or a comma-separated list of the tests that
#           must fail (exit 0 iff exactly those failed, as assertion failures, every other case passed, and cpu.log shows the
#           cause: admission keeping stock on "RuntimeError: Found no NVIDIA driver" or "No CUDA GPUs are available", i.e.
#           an unstubbed device query on CPU): the negative control. V2E: an optional sixth argument replaces that cause
#           regex (Python syntax; it must match at least once per expected failure)
# Docker: the pinned judge image by digest, --network none, pinned to CPUs 6,7,14,15 (V2F: Yannic's CPU rule), the caller's uid, the work dir mounted read-only, only <out>
# writable. Writes <out>/cpu_companion.xml (pytest's JUnit), <out>/cpu.log, <out>/companion_tests.md5, <out>/VERDICT.
set -uo pipefail
IMAGE=lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f
TREE="$(cd "$1" && pwd)"; COMP="$(cd "$2" && pwd)"; W="$3"; OUT="$4"; EXPECT="${5:-pass}"
CAUSE="${6:-stock Marlin \(RuntimeError: (?:Found no NVIDIA driver|No CUDA GPUs are available)}"  # V2E
[[ -d "$W" && -z "$(ls -A "$W")" ]] || { echo "want an existing empty work dir: $W" >&2; exit 2; }
mkdir -p "$OUT"; OUT="$(cd "$OUT" && pwd)"; W="$(cd "$W" && pwd)"
CPU_ARGS=(test/registered/unit/layers/moe/muse_spark_wgs/test_admission.py
  test/registered/unit/layers/moe/muse_spark_wgs/test_lifecycle.py
  test/registered/unit/layers/moe/muse_spark_wgs/test_packing.py
  test/registered/unit/layers/moe/muse_spark_wgs/test_runner_dispatch.py
  test/registered/unit/layers/moe/muse_spark_wgs/test_selftest_launches.py
  test/registered/unit/layers/moe/muse_spark_wgs/test_selftest_stats.py
  test/registered/unit/layers/quantization/test_muse_spark_nvfp4_moe_fast_moe.py)
docker image inspect "$IMAGE" > /dev/null 2>&1 || { echo "COMPANION_CPU NO_IMAGE: $IMAGE is not on this machine" | tee "$OUT/VERDICT"; exit 3; }
cp -a "$TREE/python" "$W/python" && cp -a "$COMP/test" "$W/test" || { echo "COMPANION_CPU SETUP_FAILED" | tee "$OUT/VERDICT"; exit 3; }
(cd "$W" && find test -type f | sort | xargs md5sum) > "$OUT/companion_tests.md5"
docker run --rm --network none --cpuset-cpus=6,7,14,15 --cpu-shares=2 --user "$(id -u):$(id -g)" -v "$W:/ctree:ro" -v "$OUT:/out" -w /ctree \
  -e CUDA_VISIBLE_DEVICES= -e PYTHONPATH=/ctree/python -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1 \
  -e TRITON_CACHE_DIR=/tmp/triton --entrypoint python3 "$IMAGE" \
  -m pytest -v -p no:cacheprovider --junitxml=/out/cpu_companion.xml "${CPU_ARGS[@]}" > "$OUT/cpu.log" 2>&1
rc=$?
python3 -I - "$OUT/cpu_companion.xml" "$EXPECT" "$rc" "$OUT/cpu.log" "$CAUSE" <<'EOF' | tee "$OUT/VERDICT"
import re
import sys
import xml.etree.ElementTree as ET
path, expect, rc, log, cause_re = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5]
try:
    root = ET.parse(path).getroot()
except Exception as exc:  # noqa: BLE001
    print(f"COMPANION_CPU NO_JUNIT ({type(exc).__name__}) rc={rc}")
    sys.exit(1)
cases, failed = [], []
for tc in root.iter("testcase"):
    kind = next((c.tag for c in tc if c.tag in ("failure", "error", "skipped")), "passed")
    cases.append((tc.get("classname"), tc.get("name"), kind))
    if kind != "passed":
        failed.append(f"{tc.get('name')}:{kind}")
n_pass = sum(1 for c in cases if c[2] == "passed")
if expect == "pass":
    ok = rc == 0 and len(cases) == 72 and n_pass == 72
else:
    want = sorted(expect.split(","))
    cause = re.findall(cause_re, open(log, errors="replace").read())
    ok = (rc != 0 and len(cases) == 72 and n_pass == 72 - len(want) and sorted(f.split(":")[0] for f in failed) == want
          and all(f.endswith(":failure") for f in failed) and len(cause) >= len(want))
    print(f"cause lines in cpu.log: {len(cause)}")
print(f"COMPANION_CPU {'PASS' if ok else 'FAIL'} expect={expect}: {n_pass} passed of {len(cases)}, not passed {failed}, pytest rc={rc}")
sys.exit(0 if ok else 1)
EOF
