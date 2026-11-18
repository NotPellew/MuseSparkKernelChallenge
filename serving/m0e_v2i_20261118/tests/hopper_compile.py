"""Compile each new Triton program to a Hopper cubin, with unaligned scalar arguments."""
import hashlib
import json
from pathlib import Path
import sys

tree, out = map(Path, sys.argv[1:])
repo = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(repo / 'problems/prefill_layer/tests'))
from xcompile import xcompile
sys.path.insert(0, str(tree / 'python/sglang/srt/layers/moe/muse_spark_wgs'))
import route_plan as rp

records = []
for fn, args, consts in [
    (rp._count_tiles, "ids:*i32 hist:*i32 lo:i32 n:i32", dict(E=32, TILE=256)),
    *((rp._prefix_tiles, "hist:*i32 tiles:i32", dict(E=32, BLOCK=b)) for b in (1, 256, 512, 2048)),
    (rp._init_rows, "tokens:*i64 ids:*i32 weights:*fp32 totals:*i32 rows:i32 lo:i32", dict(E=32, K=8, JOB=64, B=64)),
    (rp._scatter_tile, "ids:*i32 prefix:*i32 totals:*i32 row_token:*i64 pos:*i32 lo:i32 n:i32", dict(E=32, K=8, JOB=64, TILE=256)),
]:
    sig = dict(a.split(':') for a in args.split())
    info, k = xcompile(fn, sig, consts, attrs={})
    assert info["err"] is None and k.asm["cubin"].startswith(b'\x7fELF')
    records.append(dict(fn=fn.__name__, sha256=hashlib.sha256(k.asm['cubin']).hexdigest(),**info))
out.write_text(json.dumps(records, indent=2))
print("SM90A_COMPILE_PASS", len(records))
