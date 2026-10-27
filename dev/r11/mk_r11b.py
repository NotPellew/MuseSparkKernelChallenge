"""Build cand_r11_b.py = cand_r11_a.py byte for byte, plus the router m = 0 fix in the routing tail.

The only change: a router call with m == 0 returns exactly what SGLang's baseline returns for the router at zero
tokens (baseline.py: x.shape[0] <= ROUTER_FP32_MAX_TOKENS -> `F.linear(x.float(), state["router"])`, an empty FP32
[0, 256]) instead of entering the old kernel_fn, whose bucket-1 lsk launch has gridDim.y = 0 at m = 0 and raises
"cuda error 1" (dev/research/kimi_presubmit_bf16_r11a.md; dev/r11/REVIEW_grok_r11a.md).

usage: python3 dev/r11/mk_r11b.py [out]      (default dev/r11/cand_r11_b.py)
"""
import argparse
import ast
import hashlib
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "cand_r11_a.py")
SRC_MD5 = "3856884cd0b90190286a860b16c4a2c0"  # cand_r11_a.py as reviewed = the H200-checked file (check 0554e68584044bad)

# the r11 routing tail's kernel_fn, exactly as mk_r11.py wrote it at the end of cand_r11_a.py
OLD = '''def kernel_fn(data, state):
    x, cfg = data["x"], data["config"]
    layer = cfg["layer"]
    if layer == "router" or _r11_ours(layer, x.shape[0]):
        return _kernel_fn_r10(data, state)
    return F.linear(x, state[layer][: cfg["n"]])
'''

# + router m = 0: the baseline's own call (baseline.py's kernel_fn, router branch, x.shape[0] <= 8)
NEW = '''def kernel_fn(data, state):
    x, cfg = data["x"], data["config"]
    layer = cfg["layer"]
    if layer == "router" and x.shape[0] == 0:
        # SGLang's router at m = 0 (baseline.py: <= 8 tokens -> FP32 F.linear): an empty [0, n] float32, exactly its call.
        # The old path's bucket-1 lsk launch needs m >= 1 (gridDim.y = 0 is "cuda error 1"), so m = 0 goes to the baseline.
        return F.linear(x.float(), state["router"])
    if layer == "router" or _r11_ours(layer, x.shape[0]):
        return _kernel_fn_r10(data, state)
    return F.linear(x, state[layer][: cfg["n"]])
'''


def long_strings(src):
    """every long string constant (the CUDA sources), in AST walk order - must not change"""
    return [n.value for n in ast.walk(ast.parse(src))
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and len(n.value) > 200]


ap = argparse.ArgumentParser()
ap.add_argument("out", nargs="?", default=os.path.join(HERE, "cand_r11_b.py"))
a = ap.parse_args()
base = open(SRC).read()
assert hashlib.md5(base.encode()).hexdigest() == SRC_MD5, "cand_r11_a.py changed"
assert base.count(OLD) == 1, f"r11 routing tail kernel_fn found {base.count(OLD)} times, want exactly 1"
assert base.endswith(OLD), "the routing tail's kernel_fn is no longer the end of cand_r11_a.py"
src = base[:-len(OLD)] + NEW
ast.parse(src)
assert long_strings(src) == long_strings(base), "a long string constant (CUDA source) changed"
out = os.path.abspath(a.out)
open(out, "w").write(src)
ast.parse(open(out).read())
print(out, hashlib.md5(src.encode()).hexdigest()[:8], len(src.splitlines()), "lines", end=" ")
for i, (x, y) in enumerate(zip(base.splitlines(), src.splitlines())):
    if x != y:
        print(f"(first change at line {i + 1})", end="")
        break
else:
    print("(prefix identical)", end="")
print()
