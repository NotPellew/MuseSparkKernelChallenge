"""Put on PYTHONPATH only by full_depth_8gpu.sh --numerics-capture (its report-only diagnostic arms). Installs
capture_hook when M0_NUMERICS_CAPTURE is set; with it unset nothing is patched or written. Either way it then runs the
next sitecustomize.py found later on sys.path (the image's own, if any), as Python would have without this file."""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if os.environ.get("M0_NUMERICS_CAPTURE"):
    try:
        if _HERE not in sys.path:
            sys.path.insert(0, _HERE)
        import capture_hook

        capture_hook.install()
    except Exception as _exc:  # noqa: BLE001 - report-only hook: never block the server
        sys.stderr.write(f"[m0-capture] install failed: {type(_exc).__name__}: {_exc}\n")
for _p in list(sys.path):
    _d = os.path.abspath(_p or ".")
    _f = os.path.join(_d, "sitecustomize.py")
    if _d != _HERE and os.path.isfile(_f):
        with open(_f) as _fh:
            exec(compile(_fh.read(), _f, "exec"), {"__name__": "sitecustomize", "__file__": _f})
        break
