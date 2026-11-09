"""Run the companion CPU tests here, without pytest or an installed SGLang (local verification only, not for CI).

usage: .venv/bin/python -I -B run_local_cpu.py <reshaped tree (make_tree.sh of patch.diff)> [test file ...]

- A minimal `pytest` stand-in: raises, mark.parametrize (expanded here), mark.skipif.
- Namespace packages for `sglang.*` pointing at the tree.
- Stubs: `sglang.test.ci.ci_register` (register_* record and do nothing) and `sglang.srt.runtime_context` (attributes
  the tests patch).
Every `test_*` function runs once per parametrize case. Prints one OK / FAIL line each and a total; exit 1 on any
failure. The GPU test file is not run here.
"""
import contextlib
import importlib.util
import itertools
import sys
import traceback
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
TESTS = HERE.parent / "test/registered/unit/layers/moe/muse_spark_wgs"


def install(tree: Path):
    root = tree / "python/sglang"
    for name, path in (("sglang", root), ("sglang.srt", root / "srt"), ("sglang.srt.layers", root / "srt/layers"),
                       ("sglang.srt.layers.moe", root / "srt/layers/moe"), ("sglang.test", None), ("sglang.test.ci", None)):
        m = types.ModuleType(name)
        m.__path__ = [str(path)] if path else []
        sys.modules[name] = m
    ci = types.ModuleType("sglang.test.ci.ci_register")
    ci.register_cpu_ci = ci.register_cuda_ci = lambda *a, **k: None
    sys.modules["sglang.test.ci.ci_register"] = ci
    rc = types.ModuleType("sglang.srt.runtime_context")
    rc.get_parallel = rc.get_exec = rc.get_disagg = lambda: (_ for _ in ()).throw(ValueError("not initialized"))
    sys.modules["sglang.srt.runtime_context"] = rc
    sys.modules["sglang.srt.runtime_context"].__dict__  # noqa: B018

    pt = types.ModuleType("pytest")

    @contextlib.contextmanager
    def raises(exc):
        try:
            yield
        except exc:
            return
        raise AssertionError(f"did not raise {exc}")

    class Mark:
        @staticmethod
        def parametrize(names, values):
            def deco(fn):
                fn.__dict__.setdefault("_params", []).append((names, values))
                return fn
            return deco

        @staticmethod
        def skipif(cond, reason=""):
            def deco(fn):
                fn._skip = bool(cond)
                return fn
            return deco

    pt.raises, pt.mark = raises, Mark()
    pt.fixture = lambda *a, **k: (lambda f: f) if not (a and callable(a[0])) else a[0]
    sys.modules["pytest"] = pt


def cases(fn):
    params = getattr(fn, "_params", [])
    if not params:
        yield {}
        return
    names = [[n.strip() for n in p[0].split(",")] for p in params]
    for combo in itertools.product(*[p[1] for p in params]):
        kw = {}
        for ns, val in zip(names, combo):
            vals = val if len(ns) > 1 else (val,)
            kw.update(dict(zip(ns, vals)))
        yield kw


def main() -> int:
    tree = Path(sys.argv[1])
    files = [Path(f) for f in sys.argv[2:]] or sorted(TESTS.glob("test_*.py"))
    install(tree)
    ok = n = 0
    for f in files:
        spec = importlib.util.spec_from_file_location(f.stem, f)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        for name in sorted(k for k in vars(mod) if k.startswith("test_")):
            fn = getattr(mod, name)
            for kw in cases(fn):
                n += 1
                label = f"{f.stem}::{name}" + (f"[{kw}]" if kw else "")
                try:
                    fn(**kw)
                    ok += 1
                    print(f"OK   {label}", flush=True)
                except Exception:  # noqa: BLE001
                    print(f"FAIL {label}\n{traceback.format_exc(limit=3)}", flush=True)
    print(f"COMPANION_CPU {ok}/{n} OK")
    return 0 if ok == n else 1


if __name__ == "__main__":
    sys.exit(main())
