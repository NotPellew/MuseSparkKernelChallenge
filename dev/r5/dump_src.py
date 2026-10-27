"""Write wg's CUDA source to a .cu file (for nvcc / cuobjdump checks)."""
import sys
ns = {"time": None, "os": None, "torch": None, "_run": None, "_fmt": None, "_try_choice": None}
src = open(sys.argv[1]).read()
i = src.index("_WG_CPP = ")
exec(src[:i], ns)
open(sys.argv[2], "w").write(ns["_WG_SRC"])
