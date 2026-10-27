"""Extract the CUDA source strings embedded in the board file (problems/attention_decode/cand_r10_frozen_e.py), byte-exact,
by parsing it with `ast` (the file is not imported or executed).

usage: python extract_board_sources.py OUT_DIR [BOARD_FILE]    -> OUT_DIR/_C1_CU.txt _SL_CU.txt _WV_CU.txt _WV9_CU.txt _MT_CU.txt ...
"""
import ast
import os
import sys

out = sys.argv[1]
here = os.path.dirname(os.path.abspath(__file__))
board = sys.argv[2] if len(sys.argv) > 2 else os.path.join(here, "..", "..", "..", "..", "problems", "attention_decode",
                                                          "cand_r10_frozen_e.py")
os.makedirs(out, exist_ok=True)
for node in ast.parse(open(board).read()).body:
    if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
        n = node.targets[0].id
        if n.endswith("_CU") or n.endswith("_DECL"):
            try:
                v = ast.literal_eval(node.value)
            except Exception:  # noqa: BLE001
                continue
            open(os.path.join(out, n + ".txt"), "w").write(v)
            print(n, len(v.splitlines()), "lines")
