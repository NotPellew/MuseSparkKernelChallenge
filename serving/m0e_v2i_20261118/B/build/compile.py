"""Build and load the actual pybind host and SM90a device code without executing kernels."""
import hashlib
import importlib.util
import sys
from pathlib import Path

from torch.utils.cpp_extension import load_inline

source = Path(sys.argv[1])
spec = importlib.util.spec_from_file_location("grouped_build", source)
build = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build)
cuda = build.cuda_source()
cpp = build.cpp_source()
for prmt, sc6 in ((True, True), (True, False), (False, False)):
    defines = build.kernel_defines(prmt=prmt, sc6=sc6)
    name = build.extension_name(defines, cuda, "90a")
    module = load_inline(name=name, cpp_sources=cpp, cuda_sources=cuda,
                         functions=list(build._FUNCTIONS),
                         extra_cuda_cflags=[*build._cuda_cflags(defines, "90a"), "--ptxas-options=-v"],
                         verbose=True)
    assert all(callable(getattr(module, n)) for n in build._FUNCTIONS)
    print("HOST_DEVICE_LOAD_PASS", name, hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest(), flush=True)
