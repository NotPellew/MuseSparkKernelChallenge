# kl_probe: pull CUDA_SRC out of cand_r19_fc.py without importing torch
import ast, sys
src = open(sys.argv[1]).read()
for node in ast.parse(src).body:
    if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "CUDA_SRC":
        open(sys.argv[2], "w").write(ast.literal_eval(node.value)); break
