#!/usr/bin/env python3
"""Compare inflight-at-arrive (war) counts. Exit 1 when a variant grew one."""
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent


def index(doc):
    out = {}
    for build in doc.get("builds") or []:
        for ker in build.get("kernels") or []:
            key = (build["tag"], ker.get("canon") or ker.get("name"))
            out[key] = int(ker.get("inflight_at_arrive") or 0)
    return out


def main():
    base_path = pathlib.Path(sys.argv[1])
    base = index(json.loads(base_path.read_text()))
    failed = False
    for path in sys.argv[2:]:
        cand = index(json.loads(pathlib.Path(path).read_text()))
        grown = []
        for key, war in cand.items():
            prev = base.get(key)
            if prev is None:
                if war:
                    grown.append((key, None, war))
            elif war > prev:
                grown.append((key, prev, war))
        name = pathlib.Path(path).name
        if grown:
            failed = True
            print(f"WAR_GROW {name}")
            for key, prev, war in grown:
                print(f"  {key[0]} {key[1]} {prev} -> {war}")
        else:
            print(f"WAR_OK {name}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
