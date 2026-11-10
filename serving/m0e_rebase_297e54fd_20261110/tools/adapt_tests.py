"""Adapt v4's CPU-test copies to the rebased patch (run once in this dir; every edit must match exactly once).
Edits are marked REBASE-297 in the files. Identity pins and moved base paths only, plus three added checks
(E0, J12, wgs_api.h in J10); no expectation of v4 is changed."""
import sys
from pathlib import Path
NEWDIR = "serving/m0e_rebase_297e54fd_20261110"
def rep(path, pairs):
    p = Path(path); s = p.read_text()
    for old, new in pairs:
        n = s.count(old)
        if n != 1:
            sys.exit(f"{path}: anchor {old[:70]!r} found {n} times; nothing written for this file")
        s = s.replace(old, new, 1)
    p.write_text(s)
rep("tests/fixtures_cpu.py", [
 ('      serving/m0e_reshape_20261109_v4/tests/fixtures_cpu.py --tree <M0e tree from make_tree.sh> [--quick]\n',
  f'      {NEWDIR}/tests/fixtures_cpu.py --tree <M0e tree from make_tree.sh> [--quick]\n'),
 ('two full-size (32-expert) bank fixtures.\n"""\nimport argparse\n',
  'two full-size (32-expert) bank fixtures.\n'
  'REBASE-297: stock\'s finalize on 297e54fd runs its Triton kernel at every width when given slot ids (as stock Marlin\n'
  'calls it), so the norm known answer runs that kernel in triton\'s CPU interpreter (TRITON_INTERPRET=1, set below).\n'
  '"""\nimport os\n\nos.environ["TRITON_INTERPRET"] = "1"  # REBASE-297: before triton is imported (the finalize imports it lazily)\n'
  'import argparse\n'),
 ('                       ("sglang.kernels.ops.muse_spark_v12", root / "kernels/ops/muse_spark_v12")):\n',
  '                       ("sglang.kernels.ops.moe", root / "kernels/ops/moe"),  # REBASE-297: the finalize moved here\n'
  '                       ("sglang.srt.layers.muse_spark", root / "srt/layers/muse_spark")):\n'),
 ('    ml = types.ModuleType("sglang.srt.layers.muse_spark_layers")\n    ml.MuseSpark1xRMSNormWithInputScale = StubNorm\n    sys.modules["sglang.srt.layers.muse_spark_layers"] = ml\n',
  '    ml = types.ModuleType("sglang.srt.layers.muse_spark.muse_spark_layers")  # REBASE-297: moved into layers/muse_spark/\n'
  '    ml.MuseSpark1xRMSNormWithInputScale = StubNorm\n    sys.modules["sglang.srt.layers.muse_spark.muse_spark_layers"] = ml\n'),
 ('    check("E1 norm known answer passes for the stock finalize (FP32 torch path) vs the FP64 reference",\n          raises(st._check_norm_semantics, st.AdmissionRejected, norm, eff=eff_b.double()) is None)\n',
  '    # REBASE-297: count the stock finalize\'s Triton launches, so E1 provably ran stock\'s kernel (no torch path)\n'
  '    import importlib\n'
  '    fin = importlib.import_module("sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton")\n'
  '    kern, grids = fin._post_expert_norm_weighted_sum_kernel, []\n'
  '    class _Count:\n'
  '        def __getitem__(self, grid):\n'
  '            grids.append(tuple(grid))\n'
  '            return kern[grid]\n'
  '    fin._post_expert_norm_weighted_sum_kernel = _Count()\n'
  '    try:\n'
  '        e1 = raises(st._check_norm_semantics, st.AdmissionRejected, norm, eff=eff_b.double())\n'
  '    finally:\n'
  '        fin._post_expert_norm_weighted_sum_kernel = kern\n'
  '    check("E0 the norm known answer ran stock\'s Triton finalize kernel once, on its 6 rows (CPU interpreter)",\n'
  '          grids == [(6,)], grids)\n'
  '    check("E1 norm known answer passes for the stock finalize (Triton kernel, as stock Marlin runs it) vs the FP64 reference",\n'
  '          e1 is None, e1)\n'),
 ('    src = (tree / "python/sglang/srt/layers/quantization/muse_spark_nvfp4_moe.py").read_text()\n',
  '    src = (tree / "python/sglang/srt/layers/muse_spark/muse_spark_nvfp4_moe.py").read_text()  # REBASE-297: moved\n'),
 ('    patch = (REPO / "serving/m0e_reshape_20261109_v4/patch.diff").read_text()  # RESHAPE: the reshaped patch\n',
  f'    patch = (REPO / "{NEWDIR}/patch.diff").read_text()  # REBASE-297: the rebased patch\n'),
 ('    # The files Opus\'s notice audit lists (REVIEW_final_opus.md section 5) plus runner.py. csrc/wgs_api.h is only the\n'
  '    # one-statement declaration of wgs_launch.cu\'s entry point for load_inline and carries no notice (see REPORT.md).\n'
  '    derived = ["build.py", "packing.py", "runner.py", "wgs_common.cuh", "wgs_kernel.cuh", "wgs_launch.cu", "wgs_pipeline.cuh"]\n',
  '    # The files Opus\'s notice audit lists (REVIEW_final_opus.md section 5) plus runner.py, and (REBASE-297: the\n'
  '    # follow-up v4\'s REPORT.md names) csrc/wgs_api.h, which carries the notice since v4.\n'
  '    derived = ["build.py", "packing.py", "runner.py", "wgs_api.h", "wgs_common.cuh", "wgs_kernel.cuh", "wgs_launch.cu",\n'
  '               "wgs_pipeline.cuh"]\n'),
 ('    m = re.search(r"python/sglang/srt/model_loader", patch)\n',
  '    # REBASE-297: no reference to a name 297e54fd removed or moved (the expert-TP attribute, the old module paths)\n'
  '    stale = ["expert_tp", "muse_spark_v12", "layers.muse_spark_layers", "layers.quantization.muse_spark_nvfp4_moe",\n'
  '             "layers.muse_spark_fp4_moe", "layers/muse_spark_fp4_moe", "layers/quantization/muse_spark_nvfp4_moe"]\n'
  '    pkg_src = "\\n".join(p.read_text() for p in files)\n'
  '    check("J12 the package names no module or attribute 297e54fd removed or moved", not [s for s in stale if s in pkg_src],\n'
  '          [s for s in stale if s in pkg_src])\n'
  '    m = re.search(r"python/sglang/srt/model_loader", patch)\n'),
])
rep("tests/dryrun_probe_cpu.py", [
 ('              serving/m0e_reshape_20261109_v4/tests/dryrun_probe_cpu.py --tree <M0e tree>"""\n',
  f'              {NEWDIR}/tests/dryrun_probe_cpu.py --tree <M0e tree>\n'
  'REBASE-297: run_selftest\'s norm known answer runs stock\'s Triton finalize in triton\'s CPU interpreter; fixtures_cpu\n'
  '(imported below as F) sets TRITON_INTERPRET=1 before triton is imported."""\n'),
])
rep("tests/schema_vs_dryrun.py", [
 ('  python3 -I -B serving/m0e_reshape_20261109_v4/tests/schema_vs_dryrun.py   -> tests/out/schema_vs_dryrun.log"""\n',
  f'  python3 -I -B {NEWDIR}/tests/schema_vs_dryrun.py   -> tests/out/schema_vs_dryrun.log"""\n'),
])
rep("tests/prove_device_code.py", [
 ('  .venv/bin/python -I -B serving/m0e_reshape_20261109_v4/tests/prove_device_code.py --tree <M0e tree from make_tree.sh>\n',
  f'  .venv/bin/python -I -B {NEWDIR}/tests/prove_device_code.py --tree <M0e tree from make_tree.sh>\n'),
])
md5 = sys.argv[1]
rep("box/m0e_score.py", [
 ('EXPECTED_PATCH_MD5 = "8c74d628c594bf6cc44854312005b360"  # RESHAPE-V4: the v4 patch itself (no finalizer step)\n',
  f'EXPECTED_PATCH_MD5 = "{md5}"  # REBASE-297: the patch rebased onto 297e54fd (CUDA text unchanged)\n'),
])
print("adapt_tests: ok")
