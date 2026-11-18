"""Cross-compile the new owners and int32 row scatter for the B stripe at SM90."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pins import PKG, REPO

sys.path.insert(0, str(REPO / "problems/prefill_layer/tests"))
from xcompile import xcompile


def main(tree, output):
    sys.path.insert(0, str(tree / PKG))
    import route_plan as rp
    cases = [
        (rp._tile_owners, "counts:*i32 owners:*i32 capacity:i32", dict(E=32, JOB=64, B=64)),
        (rp._scatter_tile, "ids:*i32 prefix:*i32 totals:*i32 row_token:*i32 pos:*i32 lo:i32 n:i32",
         dict(E=32, K=8, JOB=64, TILE=256)),
    ]
    rows = []
    for fn, specs, constants in cases:
        signature = dict(v.split(":") for v in specs.split())
        info, kernel = xcompile(fn, signature, constants, attrs={})
        assert not info["err"] and kernel.asm["cubin"].startswith(b"\x7fELF")
        rows.append(dict(function=fn.__name__, args=signature, constants=constants,
                         sha256=hashlib.sha256(kernel.asm["cubin"]).hexdigest(), **info))
    output.write_text(json.dumps(rows, indent=2) + "\n")
    print("B_TRITON_SM90_PASS", len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tree", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    main(args.tree, args.out)
