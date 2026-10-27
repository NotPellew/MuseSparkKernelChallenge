"""Import an r12 lab file WITHOUT its import-time lab (on sm_90 every lab tail runs `_lab12*()` at import; under a
sanitizer that would profile the lab's own variants instead of the items asked for). The copy lives beside the original
(Triton @jit needs a real source file)."""
import importlib.util
import os
import re


def load_lab(path, name="lab_noauto"):
    s = open(path).read()
    s2, n = re.subn(r"if torch\.cuda\.is_available\(\) and torch\.cuda\.get_device_capability\(\)\[0\] == 9:\n    try:\n        _lab12",
                    "if False:\n    try:\n        _lab12", s)
    dst = os.path.join(os.path.dirname(os.path.abspath(path)), "_noauto_" + os.path.basename(path))
    open(dst, "w").write(s2)
    spec = importlib.util.spec_from_file_location(name, dst)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m._LAB_AUTORUNS_DISABLED = n
    return m
