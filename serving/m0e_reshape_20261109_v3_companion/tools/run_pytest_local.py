"""Run the companion tests under real pytest on an assembled tree, without an installed SGLang.

Local verification only; not part of the proposal.

usage (CUDA_VISIBLE_DEVICES must be set and empty: no GPU is touched):
  python -I -B tools/run_pytest_local.py <tree> [pytest args ...]   # pytest.main(args)
  python -I -B tools/run_pytest_local.py <tree> --as-ci <test file>  # as CI's fork worker runs one file

`sglang.*` resolves to <tree>/python: a55ab7d5's files that patch cc8c9b82 touches, with the patch
applied, plus a55ab7d5's sglang/test/ci. Every sglang module outside that tree is a local stand-in.
- A permissive stub by default: attribute access, calls and subclassing succeed. This lets the real
  modules under test import their dependencies. The tests do not rely on stub behaviour.
- Explicit stand-ins where a test needs a name to exist:
  - runtime_context getters, which raise ValueError unless a test patches them;
  - ModelOptNvFp4FusedMoEMethod's two methods, which the tests patch.

Every module stubbed in the run is printed at exit. In SGLang's CI the real modules load instead.
"""

import importlib.abc
import importlib.machinery
import os
import runpy
import sys
import types
from pathlib import Path

STUBBED = []


class _Stub:
    """Stands for any attribute of a module outside the tree."""

    def __init__(self, name):
        self._name = name

    def __getattr__(self, attr):
        if attr.startswith("__"):
            raise AttributeError(attr)
        return _Stub(f"{self._name}.{attr}")

    def __call__(self, *args, **kwargs):
        return _Stub(f"{self._name}()")

    def __mro_entries__(self, bases):
        return (object,)

    def __repr__(self):
        return f"<local stub {self._name}>"


def _module_getattr(modname):
    def __getattr__(attr):
        if attr.startswith("__"):
            raise AttributeError(attr)
        return _Stub(f"{modname}.{attr}")

    return __getattr__


def _runtime_context(m):
    def not_initialized():
        raise ValueError("local stand-in: runtime context not initialized")

    for name in ("get_parallel", "get_exec", "get_disagg", "get_model", "get_flags"):
        setattr(m, name, not_initialized)


def _modelopt_quant(m):
    class ModelOptNvFp4FusedMoEMethod:
        def process_weights_after_loading(self, layer):
            raise NotImplementedError("local stand-in: the test patches this")

        def restore_weights_before_loading(self, layer):
            raise NotImplementedError("local stand-in: the test patches this")

    m.ModelOptNvFp4FusedMoEMethod = ModelOptNvFp4FusedMoEMethod


_EXPLICIT = {
    "sglang.srt.runtime_context": _runtime_context,
    "sglang.srt.layers.quantization.modelopt_quant": _modelopt_quant,
}


class _StubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Last on sys.meta_path: only sglang modules no real finder found reach it."""

    def find_spec(self, name, path=None, target=None):
        if not name.startswith("sglang."):
            return None
        return importlib.machinery.ModuleSpec(name, self, is_package=True)

    def create_module(self, spec):
        m = types.ModuleType(spec.name)
        m.__path__ = []
        m.__getattr__ = _module_getattr(spec.name)
        return m

    def exec_module(self, module):
        _EXPLICIT.get(module.__name__, lambda m: None)(module)
        STUBBED.append(module.__name__)


def _install(tree: Path):
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
        sys.exit("set CUDA_VISIBLE_DEVICES= (empty): these runs must not touch a GPU")
    py = tree / "python"
    if (py / "sglang" / "__init__.py").exists():
        sys.exit("expected the assembled partial tree (no sglang/__init__.py)")
    sys.path.insert(0, str(py))
    sys.meta_path.append(_StubFinder())


def _report():
    names = sorted(set(STUBBED))
    print(f"\n[local] {len(names)} sglang modules outside the tree were stubbed:")
    for n in names:
        print(f"[local]   {n}")


def main() -> int:
    tree = Path(sys.argv[1]).resolve()
    rest = sys.argv[2:]
    _install(tree)
    import pytest

    try:
        if rest[:1] == ["--as-ci"]:
            # fork_test_worker.py:_run_file at a55ab7d5: argv, sys.path[0], run as __main__.
            filename = rest[1]
            sys.argv = [filename, "-f"]
            sys.path.insert(0, os.path.dirname(os.path.abspath(filename)))
            try:
                runpy.run_path(filename, run_name="__main__")
                return 0
            except SystemExit as exc:
                code = exc.code
                return 0 if code is None else code if isinstance(code, int) else 1
        return int(pytest.main(rest))
    finally:
        _report()


if __name__ == "__main__":
    sys.exit(main())
