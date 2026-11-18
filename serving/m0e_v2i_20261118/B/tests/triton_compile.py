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
    import finalize
    cases = [
        (rp._init_pass_rows, "layout:*i32 bounds:*i32 owners:*i32 tokens:*i32 capacity:i32",
         dict(E=32, JOB=64, B=16)),
        (finalize._pass_norm_kernel, "y:*fp32 pos:*i32 scores:*fp32 out:*bf16 bounds:*i32 eps:fp32",
         dict(K=8, H=4096)),
    ]
    for depth in (0, 3, 6):
        cases += [
            (rp._count_leaf_tiles, "ids:*i32 hist:*i32 m:i32 lo:i32 tiles:i32", dict(K=8,E=32, DEPTH=depth,TILE=256)),
            (rp._choose_pass, "prefix:*i32 layout:*i32 bounds:*i32 m:i32 tiles:i32",
             dict(E=32, JOB=64, LIMIT=384, DEPTH=depth)),
            (rp._scatter_leaf_tile, "ids:*i32 prefix:*i32 layout:*i32 tokens:*i32 pos:*i32 m:i32 lo:i32 tiles:i32 capacity:i32",
             dict(E=32,K=8,JOB=64,DEPTH=depth,TILE=256)),
        ]
    rows = []
    for fn, specs, constants in cases:
        signature = dict(v.split(":") for v in specs.split())
        attrs = dict(num_warps=8, num_stages=2) if fn is finalize._pass_norm_kernel else {}
        info, kernel = xcompile(fn, signature, constants, attrs={}, **attrs)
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
