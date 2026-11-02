"""Compile the decode file's Triton _graft_route for sm_90 (the judge's H200) without launching; dump PTX. Analysis only."""
import os, sys
import triton
from triton.backends.compiler import GPUTarget
sys.path.insert(0, os.path.dirname(__file__))
import _graft_route_cut as G
fn = G._graft_route
sig = {"POOLED": "*bf16", "LOGITS": "*fp32", "ALL": "*fp32", "BIAS": "*fp32", "GPRE": "*bf16", "IDS": "*i32", "WTS": "*fp32",
       "XOUT": "*bf16", "LS": "*i32", "LIDS": "*i32", "SPLIT": "constexpr", "EARLY": "constexpr", "PACKED": "constexpr"}
const = {("SPLIT",): True, ("EARLY",): False, ("PACKED",): 0}
try:
    src = triton.compiler.ASTSource(fn=fn, signature=sig, constexprs={(10,): True, (11,): False, (12,): 0})
except Exception as e:
    print("ASTSource variant 1 failed:", e)
    raise
k = triton.compile(src, target=GPUTarget("cuda", 90, 32), options={"num_warps": 1})
open(os.path.join(os.path.dirname(__file__), "graft_route_sm90.ptx"), "w").write(k.asm["ptx"])
open(os.path.join(os.path.dirname(__file__), "graft_route_sm90.ttgir"), "w").write(k.asm["ttgir"])
print("sm90 ptx lines", k.asm["ptx"].count("\n"))
