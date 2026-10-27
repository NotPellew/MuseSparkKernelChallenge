import ast
import os

ROOT = "/home/yannic/Documents/Repos/MuseSparkKernelChallenge"
PATHS = [os.path.join(ROOT, "problems/decode_layer/cand_o10f_frozen.py"),
         os.path.join(ROOT, "problems/decode_layer/cand_o10f_cz_frozen.py")]
BANNED = {"subprocess", "socket", "requests", "urllib", "http", "ctypes", "cupy", "nvrtc", "reference", "inspect",
          "multiprocessing", "asyncio", "pathlib"}
FROZEN_FALSE = {"TUNE", "TUNE3", "TUNE3B", "TUNE3C", "TUNE4", "TUNE5", "TUNE8", "TUNE11", "_ms_TUNE",
                "SELF_CHECK_LOCAL", "O8_MS_EXTRA", "R4_MS_EXTRA", "TUNE11_ADOPT", "TUNE11_FORCE_LOCAL"}
for path in PATHS:
    tree = ast.parse(open(path).read())
    imports = set()
    native_calls = []
    assignments = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module.split(".")[0])
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                native_calls.append(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                native_calls.append(node.func.attr)
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                assignments[node.targets[0].id] = ast.literal_eval(node.value)
            except Exception:
                pass
    assert not (imports & BANNED), (path, imports & BANNED)
    assert "load_inline" in native_calls
    for banned in ("load_library", "nvcc", "compile", "Popen", "system", "spawn"):
        assert banned not in native_calls, (path, banned)
    for name in FROZEN_FALSE:
        if name in assignments:
            assert assignments[name] is False, (path, name, assignments[name])
    kernel = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "kernel_fn")
    assert isinstance(kernel.body[0], ast.Assign) and isinstance(kernel.body[1], ast.Return)
    layer = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_layer")
    for node in ast.walk(layer):
        assert not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr in ("item", "cpu", "numpy", "tolist")), (path, node.lineno)
        assert not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "print"), (
            path, node.lineno)
        assert not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "time"), (path, node.lineno)
    syncs = [n for n in ast.walk(layer) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
             and n.func.attr == "synchronize"]
    assert len(syncs) == 1 and syncs[0].lineno, path
    print(os.path.basename(path), "imports", sorted(imports), "load_inline_calls", native_calls.count("load_inline"),
          "layer_sync_only_unreachable_debug", syncs[0].lineno)
print("RULES_STATIC_OK")
