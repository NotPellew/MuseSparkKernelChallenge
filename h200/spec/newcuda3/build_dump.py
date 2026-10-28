"""Build one rebase candidate's CUDA extensions exactly as the judge would (sm_90a, the file's own flags),
then dump per-kernel SASS + ptxas resource usage for every extension it built.

Nothing is launched (compile only), so this runs on a CPU lane / GPU-less box; only nvcc differs between hosts.

usage: build_dump.py <candidate.py> <outdir> [att] [moe] [bfp] [main] [tiny]
  default sets: att moe main  (bfp only with the decode file)
Each extension lands in <outdir>/ext/<name>/, its build log in <outdir>/log/<name>.log and its SASS in
<outdir>/sass/<extname>/<kernel>.sass (one file per kernel, cuobjdump -sass of that elf symbol).
"""
import importlib.util
import json
import os
import pathlib
import re
import subprocess
import sys
import time

cand = pathlib.Path(sys.argv[1]).resolve()
out = pathlib.Path(sys.argv[2]).resolve()
which = set(sys.argv[3:]) or {"att", "moe", "main"}
out.mkdir(parents=True, exist_ok=True)
os.environ["TORCH_EXTENSIONS_DIR"] = str(out / "ext")
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
os.environ.setdefault("MAX_JOBS", "8")

import torch  # noqa: E402
import torch.utils.cpp_extension as ce  # noqa: E402

torch.cuda.get_device_capability = lambda *a, **k: (9, 0)
_orig = ce.load_inline
LOG = open(out / "build.log", "a")


def _li(*a, **k):
    flags = list(k.get("extra_cuda_cflags") or [])
    flags += ["-Xptxas", "-v"]
    k["extra_cuda_cflags"] = flags
    k["verbose"] = True
    print(f"==== build {k.get('name')}", flush=True)
    t0 = time.time()
    m = _orig(*a, **k)
    print(f"==== built {k.get('name')} in {time.time() - t0:.1f}s", flush=True)
    return m


ce.load_inline = _li
spec = importlib.util.spec_from_file_location("cand_mod", cand)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
if hasattr(mod, "load_inline"):
    mod.load_inline = _li

built = []


def note(tag, fn):
    t0 = time.time()
    try:
        fn()
    except Exception as e:                      # one bad define set must not lose the others
        built.append((tag + ":FAILED", time.time() - t0))
        print(f"#### {tag} FAILED after {built[-1][1]:.1f}s: {type(e).__name__}: {str(e).splitlines()[-1][:300]}",
              flush=True)
        return
    built.append((tag, time.time() - t0))
    print(f"#### {tag} {built[-1][1]:.1f}s", flush=True)


if "att" in which and hasattr(mod, "_att7"):
    note("att7", mod._att7)
elif "att" in which and hasattr(mod, "_module"):
    note("attn_main", mod._module)
if "main" in which and hasattr(mod, "_module"):
    note("dense_main", mod._module)
elif "main" in which and hasattr(mod, "_build"):     # problems/prefill_layer style: one TU, _build(fast_scales)
    note("prefill_main", lambda: mod._build(True))
if "moe" in which:
    if hasattr(mod, "_MA_SFX"):
        mod._MA_SFX = mod._MA_SFX_IF_PRMT      # the judge's weights: PRMT-exact scales
    if hasattr(mod, "_moe_build"):
        for nm, d in (("moe_tiny", "MOE_TINY_DEFINES"), ("moe_tiny2", "MOE_TINY2_DEFINES"),
                      ("moe_mid", "MOE_MID_DEFINES")):
            defs = getattr(mod, d, None)
            if defs:
                note(nm, lambda defs=defs: mod._moe_build(defs))
        main_defs = (mod._main_defines(mod._MA_SFX) if hasattr(mod, "_main_defines") else mod.MOE_DEFINES)
        note("moe_main", lambda: mod._moe_build(main_defs))
    elif hasattr(mod, "_ext"):                  # problems/moe_w4a16 style (_ext + named define sets)
        for nm, d in (("moe_tiny", "TINY_DEFINES"), ("moe_tiny2", "TINY2_DEFINES"), ("moe_mid", "MID_DEFINES")):
            defs = getattr(mod, d, None)
            if defs:
                note(nm, lambda defs=defs: mod._ext(defs))
        # their own rule (kernel_fn): _ext(_main_defines(sfx) + sfx); sfx is ("-DOKC_PRMTSC=1",) or ()
        sfx = tuple(getattr(mod, "_MA_SFX_IF_PRMT", ("-DOKC_PRMTSC=1",)))
        if hasattr(mod, "_main_defines"):        # WGS variant only builds with the PRMT scale decode
            note("moe_main_wgs", lambda: mod._ext(tuple(mod._main_defines(sfx)) + sfx))
            note("moe_main_fallback", lambda: mod._ext(mod._main_defines(())))
        else:
            note("moe_main", lambda: mod._ext(getattr(mod, "MAIN_DEFINES", None)))
elif "moe_main" in which and hasattr(mod, "_ext"):   # just the two judge-path main builds (cheap probing)
    sfx = tuple(getattr(mod, "_MA_SFX_IF_PRMT", ("-DOKC_PRMTSC=1",)))
    note("moe_main_wgs", lambda: mod._ext(tuple(mod._main_defines(sfx)) + sfx))
    note("moe_main_fallback", lambda: mod._ext(mod._main_defines(())))
if "tiny" in which and hasattr(mod, "_moe_build"):
    pass
if "bfp" in which and hasattr(mod, "bfp__get_ext"):
    note("bfp", mod.bfp__get_ext)

print("COMPILE OK", cand.name, flush=True)

# ---------------------------------------------------------------- dump
nvs = subprocess.run(["nvcc", "--version"], capture_output=True, text=True).stdout
ver = [l for l in nvs.splitlines() if "release" in l]
meta = {"candidate": str(cand), "nvcc": ver[0].strip() if ver else nvs.strip(), "builds": built,
        "cwd": os.getcwd(), "exts": {}}

sass_root = out / "sass"
for so in sorted((out / "ext").glob("*/*.so")):
    extname = so.parent.name
    dest = sass_root / extname
    dest.mkdir(parents=True, exist_ok=True)
    elf = subprocess.run(["cuobjdump", "-elf", str(so)], capture_output=True, text=True).stdout
    syms = sorted(set(re.findall(r"^\s*\d+:\s+\.text\.(\S+)", elf, re.M)))
    # fall back: nvdisasm lists nothing for .so; use cuobjdump -sass and split by header
    sass_all = subprocess.run(["cuobjdump", "-sass", str(so)], capture_output=True, text=True).stdout
    chunks = re.split(r"^\s*Function : ", sass_all, flags=re.M)
    per = {}
    for ch in chunks[1:]:
        name = ch.split("\n", 1)[0].strip()
        per[name] = ch
        safe = re.sub(r"[^A-Za-z0-9_.]", "_", name)[:180]
        (dest / (safe + ".sass")).write_text("Function : " + ch)
    meta["exts"][extname] = {"so": str(so), "n_kernels": len(per),
                             "kernels": sorted(per), "elf_text_syms": len(syms)}
    print(f"#### dumped {extname}: {len(per)} kernels", flush=True)

(out / "meta.json").write_text(json.dumps(meta, indent=1))
print("DUMP OK", flush=True)
