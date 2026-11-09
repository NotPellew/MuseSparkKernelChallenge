#!/usr/bin/env python3
"""The companion's PLANNED test inventory (PREREG.md section 2.3; Sol's blocker 3: "require the planned inventory"), derived
from the companion's own sealed collection record and nothing else:
  serving/m0e_reshape_20261109_v4_companion/evidence/pytest_collect.log  (md5 e85a3b2e..., in the companion's MD5SUMS)
It lists the 213 node ids of the 8 test files (`test/registered/...::name`). The box runs pytest from the tree root with
a55ab7d5's test/pytest.ini, so its rootdir is test/ and its node ids and JUnit classnames lose the leading `test/` /
`test.`; the inventory keeps the ids normalised that way (leading `test/` removed). The GPU file's 141 ids and the seven CPU
files' 72 ids go to manifest/companion_inventory.json.   python3 -I -B tools/make_inventory.py [--check]
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

PK = Path(__file__).resolve().parents[1]
COMP = PK.parents[1] / "serving/m0e_reshape_20261109_v4_companion"
LOG = COMP / "evidence/pytest_collect.log"
LOG_MD5 = "e85a3b2e5fa61eeb13bf2c72f984541c"
GPU_FILE = "registered/kernels/ops/moe/test_muse_spark_wgs.py"
OUT = PK / "manifest/companion_inventory.json"


def build() -> dict:
    data = LOG.read_bytes()
    assert hashlib.md5(data).hexdigest() == LOG_MD5, "the companion's collection log is not its sealed bytes"
    sealed = {ln.split(None, 1)[1]: ln.split(None, 1)[0] for ln in (COMP / "MD5SUMS").read_text().splitlines()}
    assert sealed.get("evidence/pytest_collect.log") == LOG_MD5, "the companion's MD5SUMS does not seal this log"
    ids = [ln.strip() for ln in data.decode().splitlines() if re.fullmatch(r"test/registered/\S+\.py::\S+", ln.strip())]
    assert len(ids) == len(set(ids)) == 213, len(ids)
    norm = [i.removeprefix("test/") for i in ids]
    gpu = [i for i in norm if i.split("::")[0] == GPU_FILE]
    cpu = [i for i in norm if i.split("::")[0] != GPU_FILE]
    assert len(gpu) == 141 and len(cpu) == 72, (len(gpu), len(cpu))
    assert all(i.count("::") == 1 for i in norm), "a class-based id: the JUnit classname mapping would differ"
    return {"source": str(LOG.relative_to(PK.parents[1])), "source_md5": LOG_MD5, "gpu": gpu, "cpu": cpu}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    text = json.dumps(build(), indent=1) + "\n"
    if a.check:
        ok = OUT.read_text() == text
        print(f"INVENTORY {'OK' if ok else 'DIFFERS'}: {OUT}")
        return 0 if ok else 1
    OUT.write_text(text)
    print(f"wrote {OUT}: 141 GPU ids, 72 CPU ids")
    return 0


if __name__ == "__main__":
    sys.exit(main())
