import ast
import hashlib
import json
import os
import subprocess
import sys

ROOT = "/home/yannic/Documents/Repos/MuseSparkKernelChallenge"
BASE = os.path.join(ROOT, "dev/r10/cand_r10_d.py")
CAND = os.path.join(ROOT, "dev/r11/cand_r11_a.py")
GEN = os.path.join(ROOT, "dev/r11/mk_r11.py")
OUT = os.path.join(ROOT, "dev/research/r11a_review_work/regenerated_cand_r11_a.py")

base_bytes = open(BASE, "rb").read()
cand_bytes = open(CAND, "rb").read()
base = base_bytes.decode()
cand = cand_bytes.decode()
assert cand_bytes.startswith(base_bytes), "candidate does not start with exact r10_d bytes"
tail = cand_bytes[len(base_bytes):].decode()
assert tail.startswith("\n\n# ======== appended: r11 routing"), repr(tail[:100])
assert len(tail.splitlines()) == 44, len(tail.splitlines())
assert "PRESUBMIT_" not in tail

subprocess.run([sys.executable, GEN, OUT], cwd=ROOT, check=True)
regen = open(OUT, "rb").read()
assert regen == cand_bytes, "generator does not reproduce candidate byte-for-byte"

base_tree = ast.parse(base)
cand_tree = ast.parse(cand)
source_names = ("_LSK_SRC", "_LSK_CPP", "_LZK_SRC", "_LZK_CPP", "_RK_SRC", "_RK_CPP", "_LT_SRC", "_LT_DECL")

def final_literals(tree):
    out = {}
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name) and target.id in source_names + ("SCORED_M", "R11_OURS"):
                    try:
                        out[target.id] = ast.literal_eval(node.value)
                    except (ValueError, TypeError):
                        pass
    return out

bl = final_literals(base_tree)
cl = final_literals(cand_tree)
for name in source_names:
    assert name in bl and name in cl, name
    assert bl[name] == cl[name], f"native source changed: {name}"
assert cl["SCORED_M"] == (1, 8, 16, 32, 128, 256)
assert cl["R11_OURS"] == {
    "o": ((1, 32), (48, 64)),
    "pooler": ((1, 64),),
    "qkv_gate": ((1, 16),),
    "router": ((1, 256),),
    "unpooler": ((1, 32), (64, 64)),
}

new_tree = ast.parse(tail)
banned = {"item", "cpu", "numpy", "tolist", "synchronize", "print"}
for node in ast.walk(new_tree):
    if isinstance(node, ast.Attribute):
        assert node.attr not in banned, f"host-sync/value operation in tail: {node.attr}"
    if isinstance(node, ast.Compare):
        for sub in ast.walk(node):
            assert not (isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr in banned)

summary = {
    "status": "OK",
    "base": {"bytes": len(base_bytes), "md5": hashlib.md5(base_bytes).hexdigest(), "sha256": hashlib.sha256(base_bytes).hexdigest()},
    "candidate": {"bytes": len(cand_bytes), "md5": hashlib.md5(cand_bytes).hexdigest(), "sha256": hashlib.sha256(cand_bytes).hexdigest()},
    "tail_bytes": len(tail.encode()),
    "tail_lines": len(tail.splitlines()),
    "generator_reproduces_exactly": True,
    "native_sources_byte_identical": list(source_names),
    "scored_m": cl["SCORED_M"],
    "ours": cl["R11_OURS"],
    "router_wrapper_condition": "layer == 'router' or _r11_ours(layer, x.shape[0])",
    "router_m0_static_route": "old_r10_path",
    "router_above_256_static_route": "old_r10_path (whose default is SGLang two_mm)",
}
with open(os.path.join(ROOT, "dev/research/r11a_review_work/static_results.json"), "w") as f:
    json.dump(summary, f, indent=2, sort_keys=True)
print(json.dumps(summary, indent=2, sort_keys=True))
print("STATIC_REVIEW_OK")
