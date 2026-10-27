"""Cold sm_90a compile times (CPU only, MOE_ARCH=9.0, fresh extension + tmp dirs) of a candidate's MS MoE and
combined SL + WV8 + WV9 (+ merge_t) builds; used to scale the judge's measured o9i build times to the o10 lineage.
usage: OKC_NOLOCK=1 dev/gpurun .venv-judge/bin/python o11/time_builds_o11.py <cand.py> [ms,swv,csl2]"""
import importlib.util
import os
import sys
import tempfile
import time

d = tempfile.mkdtemp(prefix="o11_cold_")
os.environ["TORCH_EXTENSIONS_DIR"] = os.path.join(d, "ext")
os.environ["TMPDIR"] = os.path.join(d, "tmp")
os.makedirs(os.environ["TMPDIR"])
tempfile.tempdir = os.environ["TMPDIR"]
os.environ["MOE_ARCH"] = "9.0"
path = sys.argv[1]
which = (sys.argv[2] if len(sys.argv) > 2 else "ms,swv").split(",")
spec = importlib.util.spec_from_file_location("cand_t", path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
for w in which:
    t0 = time.time()
    if w == "ms":  # _ms_setup's own variant selection, stopped right after the build
        import types
        real = mod._ms_build_ext

        class Stop(Exception):
            pass

        def wrapped():
            real()
            raise Stop("built")

        mod._ms_build_ext = wrapped
        mod._ms_setup({"w13": types.SimpleNamespace(device="cpu")})
        print("variants", len(mod._ms_VARIANTS), flush=True)
    elif w == "swv":
        assert mod._swv_module() is not None, mod._SWV["err"]
    elif w == "csl2":
        assert mod._csl2_module() is not None, mod._CSL2["err"]
    print(f"TIME {os.path.basename(path)} {w} {time.time() - t0:.1f}", flush=True)
