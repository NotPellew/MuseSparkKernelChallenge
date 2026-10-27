"""Copy WS_SRC/WS_CPP from ws_kernel.py into the BEGIN_WS_SRC..END_WS_SRC block of candidate files."""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ws_kernel import WS_CPP, WS_SRC  # noqa: E402

for path in sys.argv[1:]:
    s = open(path).read()
    block = ('# BEGIN_WS_SRC (synced from dev/tough/ws_kernel.py)\n_WS_SRC = r"""' + WS_SRC + '"""\n_WS_CPP = """'
             + WS_CPP + '"""\n# END_WS_SRC')
    new, k = re.subn(r"# BEGIN_WS_SRC.*?# END_WS_SRC", lambda _: block, s, flags=re.S)
    assert k == 1, path
    open(path, "w").write(new)
    print("synced", path)
