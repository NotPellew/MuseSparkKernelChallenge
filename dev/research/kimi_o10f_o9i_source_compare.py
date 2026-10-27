import ast
import hashlib

BASE = "problems/decode_layer/cand_o9i_frozen.py"
NEW = "problems/decode_layer/cand_o10f_frozen.py"

def constants(path):
    out = {}
    for node in ast.parse(open(path).read()).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name.endswith(("_CU", "_DECL", "_SRC", "_CPP", "_TMPL")):
                try:
                    out[name] = ast.literal_eval(node.value)
                except Exception:
                    pass
    return out

a, b = constants(BASE), constants(NEW)
for name in sorted(set(a) | set(b)):
    if name not in a or name not in b or a[name] != b[name]:
        print("DIFF", name, len(a.get(name, "")), len(b.get(name, "")))
    else:
        print("IDENTICAL", name, hashlib.sha256(a[name].encode()).hexdigest())
for name in ("_C1_CU", "_C1_DECL", "_SL_CU", "_SL_DECL", "_SL2_CU", "_SL2_DECL", "_WV8_CU", "_WV8_DECL", "_LSK_SRC"):
    assert a[name] == b[name], name
assert a["_WV9_CU"] != b["_WV9_CU"]
assert "_MT_CU" not in a and "_MT_CU" in b
print("O9I_INHERITED_SOURCES_OK")
