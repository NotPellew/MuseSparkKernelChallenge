"""Extract the CUDA source the judge compiled for the MoE board file (problems/moe_w4a16/cand_r18_fb.py), byte-exact.

The board file is parsed with `ast`; only the statements that produce the source are executed (the string constants CUDA_SRC /
HOST_TMPL / PYBIND, FEATURES, the variant tables, build_source). Nothing else of the board file runs: no torch import, no GPU,
no nvfp4 import.

usage: python extract_board_sources.py OUT_DIR [BOARD_FILE]
  OUT_DIR/board_full.cu      what _build_ext() hands to load_inline: build_source(VARIANTS, MVARIANTS, FEATURES) + the PYBIND11_MODULE block
  OUT_DIR/board_device.cu    CUDA_SRC alone (the device code)
  OUT_DIR/board_variants.txt one line per instantiated moe_gemm variant: (nw, ks, rb, nt8, dss, gated, minb, sfgen, adapt)
"""
import ast
import hashlib
import os
import sys

out = sys.argv[1]
here = os.path.dirname(os.path.abspath(__file__))
board = sys.argv[2] if len(sys.argv) > 2 else os.path.join(here, "..", "..", "..", "..", "problems", "moe_w4a16", "cand_r18_fb.py")
os.makedirs(out, exist_ok=True)

KEEP_ASSIGN = {"CUDA_SRC", "HOST_TMPL", "PYBIND", "FEATURES", "_K1_SHAPES", "_K2_SHAPES", "XLD2", "VARIANTS", "MVARIANTS"}
tree = ast.parse(open(board).read())
body = []
for node in tree.body:
    if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) \
            and node.targets[0].id in KEEP_ASSIGN:
        body.append(node)
    elif isinstance(node, ast.FunctionDef) and node.name == "build_source":
        body.append(node)
    elif isinstance(node, ast.For) and isinstance(node.iter, ast.Tuple):  # the loop that fills VARIANTS
        body.append(node)
ns = {}
exec(compile(ast.Module(body=body, type_ignores=[]), board, "exec"), ns)
src = ns["build_source"](ns["VARIANTS"], ns["MVARIANTS"], ns["FEATURES"])
full = src + "\nPYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {\n" + ns["PYBIND"] + "\n}\n"
open(os.path.join(out, "board_full.cu"), "w").write(full)
open(os.path.join(out, "board_device.cu"), "w").write(ns["CUDA_SRC"])
open(os.path.join(out, "board_variants.txt"), "w").write("\n".join(repr(v) for v in ns["VARIANTS"]) + "\n")
print("extension name the board derives for sm_90: moe_w4a16_" + hashlib.sha1((src + "90").encode()).hexdigest()[:12],
      "(Kimi r18 review: build hash d543598aca1c; sha256(src) f95c3609...e535: " + hashlib.sha256(src.encode()).hexdigest() + ")")
print("features", ns["FEATURES"], "variants", len(ns["VARIANTS"]), "mega variants", len(ns["MVARIANTS"]))
print("board_full.cu", len(full.splitlines()), "lines")
