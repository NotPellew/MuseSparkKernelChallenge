"""Unit tests for the WGS runner's host side (CPU only, stub extension) and the build's source assembly."""

import contextlib

import pytest
import torch

from sglang.srt.layers.moe.muse_spark_wgs import build, runner
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _Ext:
    def __init__(self, name, seq):
        self.name, self.seq = name, seq

    def wgs_moe_forward(self, w, scratch, x, ids, tw, out, lo, nloc, grid):
        assert x.dtype == torch.bfloat16 and ids.dtype == torch.int32 and tw.dtype == torch.float32
        assert ids.is_contiguous() and ids.data_ptr() % 16 == 0
        assert out.shape == (x.shape[0], runner.HIDDEN) and x.shape[0] <= runner.CHUNK_TOKENS
        self.seq.append((self.name, x.shape[0]))
        out.fill_(1.0)


@contextlib.contextmanager
def _fast(seq):
    saved = runner.shared_state
    runner.shared_state = lambda dev: {"scratch": [], "grid": 132}
    try:
        yield runner.FastMoe(weights=[torch.empty(0)] * 5, local_start=64, defines=(),
                             ext=_Ext("main", seq), post_expert_norm=None, device=torch.device("cpu"))
    finally:
        runner.shared_state = saved


def _expected(m):
    out = []
    for m0 in range(0, m, runner.CHUNK_TOKENS):
        n = min(m, m0 + runner.CHUNK_TOKENS) - m0
        out.append(("main", n))  # one build for every width
    return out


@pytest.mark.parametrize("m", [0, 1, 3, 4, 8, 32, 33, 128, 256, 383, 384, 385, 400, 768, 1024, 16384])
def test_chunking_and_one_build_for_every_width(m):
    seq = []
    with _fast(seq) as fast:
        x = torch.zeros(m, runner.HIDDEN, dtype=torch.bfloat16)
        ids = torch.zeros(m, runner.TOP_K, dtype=torch.int64)
        tw = torch.zeros(m, runner.TOP_K, dtype=torch.float64)
        out = runner.run(fast, x=x, ids=ids, tw=tw)
    assert out.shape == (m, runner.HIDDEN) and seq == _expected(m)
    assert m == 0 or bool((out == 1.0).all())  # every chunk wrote its rows


def test_misaligned_ids_are_copied_to_an_aligned_buffer():
    seq = []
    with _fast(seq) as fast:
        base = torch.zeros(8 * runner.TOP_K + 1, dtype=torch.int32)
        ids = base[1:].view(8, runner.TOP_K)  # 4 B past an aligned start
        assert ids.data_ptr() % 16 != 0
        runner.run(fast, x=torch.zeros(8, runner.HIDDEN, dtype=torch.bfloat16), ids=ids,
                   tw=torch.zeros(8, runner.TOP_K))
    assert seq == [("main", 8)]


def test_source_assembly_refuses_a_part_without_its_header_line(tmp_path=None):
    import pathlib
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        d = pathlib.Path(td)
        for name in build._CUDA_PARTS + (build._CPP_PART,):
            (d / name).write_text((build._CSRC / name).read_text())
        saved = build._CSRC
        build._CSRC = d
        try:
            src = build.cuda_source()
            assert build._HEADER_END not in src and "fused_moe_kernel" in src
            (d / "wgs_kernel.cuh").write_text((d / "wgs_kernel.cuh").read_text().replace(build._HEADER_END, "", 1))
            with pytest.raises(RuntimeError):
                build.cuda_source()
            (d / "wgs_kernel.cuh").unlink()
            with pytest.raises(OSError):
                build.cuda_source()
        finally:
            build._CSRC = saved


def test_build_switches_and_names():
    for prmt, sc6 in ((False, False), (True, False), (True, True)):
        d = build.kernel_defines(prmt=prmt, sc6=sc6)
        assert isinstance(d, tuple) and all(isinstance(x, str) for x in d)  # one build: one define tuple
        assert d == (("-DWGS_PRMT_SCALES=1",) if prmt else ()) + (("-DWGS_SC6_SCALES=1",) if sc6 else ())
        name = build.extension_name(d, "src", "90a")
        assert name.startswith("sgl_muse_wgs_moe_") and name.endswith("_sm90a")
    assert not hasattr(runner, "SMALL_T") and not hasattr(build, "module_defines")
