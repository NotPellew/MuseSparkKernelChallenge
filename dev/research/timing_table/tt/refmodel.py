"""Load a problem's reference.py WITHOUT torch: evaluate its module-level numeric constants and exec only the pure
helper functions the speed-of-light formula needs, so the floors come from the reference's own formula.

`RefModel.sol_ns(**case)` is the reference's `speed_of_light_ns` with the real hw dict. `sol_bytes_ns` / `sol_flops_ns`
are the same function with the other resource made infinite, which gives the exact byte-branch and FLOP-branch of the
reference bound (the reference takes max(bytes/BW, flops/F) of the SHAPE TOTALS).
"""
import ast
from pathlib import Path
import math
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
NOMINAL_HW = {"hbm_bytes_per_s": 4.8e12, "bf16_dense_flops_per_s": 989e12}   # TASK.md / the judge's SOL basis
INF = float("inf")

# reference.py file per problem key (bf16_proj lives in the repo root)
REF_PATH = {
    "decode_layer": "problems/decode_layer/reference.py",
    "prefill_layer": "problems/prefill_layer/reference.py",
    "moe_w4a16": "problems/moe_w4a16/reference.py",
    "attention_decode": "problems/attention_decode/reference.py",
    "bf16_proj": "reference.py",
}
# helper functions each reference's SOL formula calls
HELPERS = {"_shortest_share", "out_features", "_longest", "speed_of_light_ns"}


def _is_pure_const_expr(node):
    """Constants, names, tuples/dicts/lists of those, arithmetic: no calls except a few math/int helpers."""
    for n in ast.walk(node):
        if isinstance(n, ast.Call):
            f = n.func
            if not (isinstance(f, ast.Name) and f.id in ("int", "float", "max", "min", "len")):
                return False
        if isinstance(n, (ast.Attribute, ast.Subscript, ast.Lambda, ast.ListComp, ast.GeneratorExp, ast.DictComp)):
            return False
    return True


class RefModel:
    def __init__(self, problem, root=ROOT):
        self.problem = problem
        self.path = os.path.join(root, REF_PATH[problem])
        self.source = Path(self.path).read_text()
        tree = ast.parse(self.source)
        ns = {"math": math}
        # nvfp4.BLOCK (the weights' scale block) is imported from a sibling module
        nv = os.path.join(os.path.dirname(self.path), "nvfp4.py")
        if os.path.exists(nv):
            for node in ast.parse(Path(nv).read_text()).body:
                if isinstance(node, ast.Assign) and len(node.targets) == 1 and getattr(node.targets[0], "id", "") == "BLOCK":
                    ns["BLOCK"] = ast.literal_eval(node.value)
        for node in tree.body:
            if isinstance(node, ast.Assign) and _is_pure_const_expr(node.value):
                try:   # exec the whole statement so tuple targets (Q_SIZE, KV_SIZE = ...) work
                    exec(compile(ast.Module([node], []), self.path, "exec"), ns)
                except Exception:
                    pass   # a constant that needs torch etc.: not needed by the SOL formula
            elif isinstance(node, ast.FunctionDef) and node.name in HELPERS:
                exec(compile(ast.Module([node], []), self.path, "exec"), ns)
        self.ns = ns
        if "speed_of_light_ns" not in ns:
            raise RuntimeError(f"{self.path}: no speed_of_light_ns found")

    def const(self, name):
        return self.ns[name]

    def sol_ns(self, hw=None, **case):
        return self.ns["speed_of_light_ns"](hw=hw or NOMINAL_HW, **case)

    def sol_bytes_ns(self, **case):
        return self.sol_ns(hw={"hbm_bytes_per_s": NOMINAL_HW["hbm_bytes_per_s"], "bf16_dense_flops_per_s": INF}, **case)

    def sol_flops_ns(self, **case):
        return self.sol_ns(hw={"hbm_bytes_per_s": INF, "bf16_dense_flops_per_s": NOMINAL_HW["bf16_dense_flops_per_s"]}, **case)
