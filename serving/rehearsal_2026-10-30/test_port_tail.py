#!/usr/bin/env python3
"""Unit tests of the port's bounded extension build (_build_modules) and its default layout. No GPU, no compile.

  .venv/bin/python serving/rehearsal_2026-10-30/test_port_tail.py      # prints TEST_PORT_TAIL OK (n cases)
The child interpreter is swapped for tiny shell scripts: one that hangs (and forks), one that fails.
"""
import os
import stat
import sys
import tempfile
import time
import types

HERE = os.path.dirname(os.path.abspath(__file__))
PORT = os.path.join(HERE, "..", "sglang/python/sglang/srt/layers/moe/muse_spark_fast_moe.py")


def load():
    mod = types.ModuleType("msfm_test")
    mod.__file__ = PORT
    exec(compile(open(PORT).read(), PORT, "exec"), mod.__dict__)
    return mod


def script(d, name, body):
    p = os.path.join(d, name)
    open(p, "w").write("#!/bin/sh\n" + body + "\n")
    os.chmod(p, os.stat(p).st_mode | stat.S_IEXEC)
    return p


def alive(pidfile):
    try:
        pid = int(open(pidfile).read())
        os.kill(pid, 0)
        return True
    except (FileNotFoundError, ValueError, ProcessLookupError):
        return False


def main():
    m = load()
    n = 0
    assert m.DEFAULT_LAYOUT == "wgs" and m.LAYOUTS[0] == "wgs"
    assert m.prepare_layer.__defaults__ is None and m.prepare_layer.__kwdefaults__["layout"] == "wgs"
    assert m._modules_for("wgs", ("-DOKC_PRMTSC=1",)) == [tuple(m.MAIN_DEFINES) + ("-DOKC_PRMTSC=1",)]
    assert len(m._modules_for("split", ("-DOKC_PRMTSC=1",))) == 4
    n += 1
    print("  ok  default layout wgs; wgs builds 1 module, split 4")
    with tempfile.TemporaryDirectory() as d:
        pidf = os.path.join(d, "grandchild.pid")
        hang = script(d, "hang", f"sleep 300 & echo $! > {pidf}\nsleep 300")
        fail = script(d, "fail", "echo 'nvcc fatal: injected' >&2; exit 2")
        real = sys.executable
        m._BUILD_TIMEOUT_S = 2
        try:
            sys.executable = hang
            t0 = time.time()
            try:
                m._build_modules("wgs", ("-DOKC_PRMTSC=1",))
                msg = None
            except RuntimeError as exc:
                msg = str(exc)
            time.sleep(0.5)
            assert msg and "exceeded 2s" in msg, msg
            assert time.time() - t0 < 30
            assert not alive(pidf), "the build child's own children survived the kill"
            assert "wgs" not in m._BUILT
            n += 1
            print(f"  ok  hung build child: '{msg}', whole group killed")
            sys.executable = fail
            try:
                m._build_modules("wgs", ("-DOKC_PRMTSC=1",))
                msg = None
            except RuntimeError as exc:
                msg = str(exc)
            assert msg and "rc 2" in msg and "injected" in msg, msg
            assert "wgs" not in m._BUILT
            n += 1
            print(f"  ok  failing build child: '{msg}'")
        finally:
            sys.executable = real
    print(f"TEST_PORT_TAIL OK ({n} cases)")


if __name__ == "__main__":
    main()
