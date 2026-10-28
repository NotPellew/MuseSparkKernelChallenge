"""Warm the torch extension cache for a rebase candidate (box --cpu lane, ahead of its GPU jobs): the candidate's own
build functions with its own flags (no extra flags, so the GPU jobs find identical builds in TORCH_EXTENSIONS_DIR),
attention, the four MoE builds (judge weights: PRMT-exact scales) and bf16_proj. Nothing is launched.
usage: python3 warm_build.py <candidate.py> [att] [moe] [bfp]"""
import importlib.util
import pathlib
import sys
import time

cand = pathlib.Path(sys.argv[1]).resolve()
which = set(sys.argv[2:]) or {"att", "moe", "bfp"}
t0 = time.time()
spec = importlib.util.spec_from_file_location("cand_mod", cand)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
if "att" in which:
    mod._att7()
if "moe" in which:
    mod._MA_SFX = mod._MA_SFX_IF_PRMT
    for d in (mod.MOE_TINY_DEFINES, mod.MOE_TINY2_DEFINES, mod.MOE_MID_DEFINES, mod._main_defines(mod._MA_SFX)):
        mod._moe_build(d)
if "bfp" in which:
    mod.bfp__get_ext()
if "glue" in which and hasattr(mod, "_np_glue_ext"):
    mod._np_glue_ext()
if "glue" in which and hasattr(mod, "_np_glue2_ext"):
    mod._np_glue2_ext()
print(f"WARM BUILD OK {cand.name} {sorted(which)} in {time.time() - t0:.0f}s", flush=True)
