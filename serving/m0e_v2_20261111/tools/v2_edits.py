#!/usr/bin/env python3
"""v2 (host-side only) edits, applied in place to a tree of 79ee7d9d (tests/make_tree.sh of the rebase packet).

  python3 -I -B serving/m0e_v2_20261111/tools/v2_edits.py <tree>

Every edit replaces one exact old text that must occur exactly once in its file; any miss aborts before a write.
Only five files are touched (environ.py, the hook, __init__.py, admission.py, selftest.py); build.py, packing.py,
runner.py, csrc/ and muse_spark_fp4_moe.py are checked byte-unchanged afterwards (their md5 before == after).
Changes (serving/m0e_v2_20261111/REPORT.md section 1):
  C1 online weight updates: the refusal is lifted on layers whose rank-uniform preconditions rule the fast path out;
     restore_weights_before_loading refuses only on layers that still carry the refusal
  C2 ROCm guard (torch.version.hip is None) in the hook's _fast_moe_may_run and in admission.check_layer
  C3 shorter attribution block in __init__.py (pertaining upstream NOTICE items, statement of changes, license)
  C4 ruff-format: the _MIXED_TOKENS comment moves to its own line (codespell's `ue` is in compiled CUDA: left)
"""
import hashlib
import sys
from pathlib import Path

PKG = "python/sglang/srt/layers/moe/muse_spark_wgs"
HOOK = "python/sglang/srt/layers/muse_spark/muse_spark_nvfp4_moe.py"
ENV = "python/sglang/srt/environ.py"
UNTOUCHED = [f"{PKG}/build.py", f"{PKG}/packing.py", f"{PKG}/runner.py", f"{PKG}/csrc/wgs_api.h",
             f"{PKG}/csrc/wgs_common.cuh", f"{PKG}/csrc/wgs_kernel.cuh", f"{PKG}/csrc/wgs_launch.cu",
             f"{PKG}/csrc/wgs_pipeline.cuh", "python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py"]

OLD_NOTICE_START = "# Portable derivative of https://github.com/keell0renz/muse-open-kernel-challenge\n"
OLD_NOTICE_END = "# Submitted by alygg77 under the Apache License 2.0 with this notice retained.\n"
NEW_NOTICE = '''\
# Derived from https://github.com/keell0renz/muse-open-kernel-challenge, kernels/muse_moe_w4a16.py at commit
# 34352903efb5f394b6fb2fb0ba7848afc39162f0, licensed under the Apache License, Version 2.0 (the LICENSE file at the
# root of this repository). Changed for SGLang: only the WGS NVFP4 kernel is kept, with one build per scale format
# (exact LUT decode for scales PRMT cannot take) for every token count; completed GEMM outputs are rounded to BF16
# where stock Marlin rounds them; the stream-K merge has a fixed order; memory fences, an empty-route guard and
# shared-memory, occupancy and launch checks were added; the prepare-time self-check, autotuning and unused code
# paths were removed. admission.py and selftest.py (load-time checks, per-layer stock Marlin fallback) are new.
#
# Attribution notices from the upstream NOTICE file that pertain to this code:
#
# muse-open-kernel-challenge
# Copyright 2026 team keell0renz (Bohdan Agarkov)
#
# - vjeux/okc-2026 (https://github.com/vjeux/okc-2026, commit f35a41e):
#   "Portions Copyright vjeux, from https://github.com/vjeux/okc-2026 (commit f35a41e), licensed under the Apache License 2.0."
# - alygg77/okc-muse-spark-kernels (commit 6cae49a), the MoE kernel this one derives from:
#   "Submitted by alygg77 under the Apache License 2.0 with this notice retained."
'''

EDITS = [
    # ---------------------------------------------------------------- C1 + C2: the quantization hook (base file)
    (HOOK, '''\
        if _fast_moe_may_run():
            # Before local admission and on every layer, so all ranks refuse online updates alike.
            layer._derived_weight_cache_error = _FAST_MOE_UPDATE_ERROR
''', '''\
        if _fast_moe_may_run():
            # Set before local admission, so all ranks refuse online updates alike; admission lifts it
            # only where its rank-uniform preconditions rule the fast path out on every rank.
            layer._derived_weight_cache_error = _FAST_MOE_UPDATE_ERROR
'''),
    (HOOK, '''\
    def restore_weights_before_loading(self, layer):
        if _fast_moe_may_run():
            raise RuntimeError(_FAST_MOE_UPDATE_ERROR)
        super().restore_weights_before_loading(layer)
''', '''\
    def restore_weights_before_loading(self, layer):
        # Also guards update sessions: begin_weight_update restores without asking the update guard.
        reason = getattr(layer, "_derived_weight_cache_error", None)
        if reason is not None:
            raise RuntimeError(reason)
        super().restore_weights_before_loading(layer)
'''),
    (HOOK, '''\
_FAST_MOE_UPDATE_ERROR = (
    "Online weight updates are not supported while SGLANG_ENABLE_MUSE_SPARK_FAST_MOE is on for "
    "Marlin experts on SM90: fast-MoE banks are derived at load and not refreshed. Restart with "
    "SGLANG_ENABLE_MUSE_SPARK_FAST_MOE=0 to allow online updates."
)
''', '''\
_FAST_MOE_UPDATE_ERROR = (
    "Online weight updates are not supported while SGLANG_ENABLE_MUSE_SPARK_FAST_MOE can run these "
    "Muse Spark Marlin experts on SM90: fast-MoE banks are derived at load and not refreshed, and all "
    "ranks refuse alike, also where a layer fell back to Marlin. Restart with "
    "SGLANG_ENABLE_MUSE_SPARK_FAST_MOE=0 to allow online updates."
)
'''),
    (HOOK, '''\
    """Startup facts every rank shares (the switch, one GPU type per node), never a local admission
    result: whether any layer of this process could take the fast MoE."""
    return (
        envs.SGLANG_ENABLE_MUSE_SPARK_FAST_MOE.get()
        and torch.cuda.is_available()
''', '''\
    """Startup facts every rank shares (the switch, one GPU type per node), never a local admission
    result: whether any layer of this process could take the fast MoE. CUDA only: ROCm reports
    gfx90a as compute capability 9.0 too."""
    return (
        envs.SGLANG_ENABLE_MUSE_SPARK_FAST_MOE.get()
        and torch.version.hip is None
        and torch.cuda.is_available()
'''),
    # ---------------------------------------------------------------- C1: the switch's documentation
    (ENV, '''\
    # a layer that fails its load-time checks keeps Marlin.
    SGLANG_ENABLE_MUSE_SPARK_FAST_MOE = EnvBool(True)
''', '''\
    # a layer that fails its load-time checks keeps Marlin. Online weight updates are refused where it
    # can run; set it to 0 to allow them.
    SGLANG_ENABLE_MUSE_SPARK_FAST_MOE = EnvBool(True)
'''),
    # ---------------------------------------------------------------- C1: admission
    (f"{PKG}/admission.py", '''\
- Device moves and offload after admission are unsupported (FastMoe.forward refuses replaced banks).
"""
''', '''\
- Device moves and offload after admission are unsupported (FastMoe.forward refuses replaced banks).
- Online weight updates: the quantization hook refuses them on every layer before admission. A
  layer that check_layer refuses gets them back (its verdict is the same on every rank); any other
  outcome keeps the refusal, so all ranks refuse alike whatever their local results.
"""
'''),
    (f"{PKG}/admission.py", '''\
    t0 = time.monotonic()
    if _GIVE_UP:
        raise RuntimeError(f"fast path disabled earlier in this process: {_GIVE_UP[0]}")
    reason = check_layer(layer, group_size=group_size)
    if reason is not None:
        raise selftest.AdmissionRejected(reason, kind="precondition")
''', '''\
    t0 = time.monotonic()
    reason = check_layer(layer, group_size=group_size)
    if reason is not None:
        # No rank can take the fast path on this layer: lift the hook's online-update refusal.
        layer._derived_weight_cache_error = None
    if _GIVE_UP:
        raise RuntimeError(f"fast path disabled earlier in this process: {_GIVE_UP[0]}")
    reason = reason or _check_global_scales(layer)
    if reason is not None:
        raise selftest.AdmissionRejected(reason, kind="precondition")
'''),
    # ---------------------------------------------------------------- C1 + C2: check_layer
    (f"{PKG}/admission.py", '''\
    """None if the WGS kernel can run this layer on its contract, else the reason it cannot."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
''', '''\
    """None if the WGS kernel can run this layer on its contract, else the reason it cannot. The verdict is
    the same on every rank: it reads the device type, the shapes, the EP layout, the replicated post-expert
    norm and the server mode, not the rank's own expert weights (see _check_global_scales)."""
    if torch.version.hip is not None:
        return "needs CUDA: ROCm is not supported (gfx90a also reports compute capability 9.0)"
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
'''),
    (f"{PKG}/admission.py", '''\
        return f"gate_up_proj_weight_scale_2: want float32 [{n}, 2] or [{n}]"
    for t in (s13, layer.down_proj_weight_scale_2):
        if not bool(torch.isfinite(t).all()) or not bool((t > 0).all()):
            return "global scales must be finite and positive"
    return None
''', '''\
        return f"gate_up_proj_weight_scale_2: want float32 [{n}, 2] or [{n}]"
    return None


def _check_global_scales(layer) -> Optional[str]:
    """The one precondition on the rank's own expert weights (EP-local values, so not in check_layer)."""
    for t in (layer.gate_up_proj_weight_scale_2, layer.down_proj_weight_scale_2):
        if not bool(torch.isfinite(t).all()) or not bool((t > 0).all()):
            return "global scales must be finite and positive"
    return None
'''),
    # ---------------------------------------------------------------- C4: ruff-format
    (f"{PKG}/selftest.py", '''\
_MIXED_TOKENS = 784  # chunks 384 + 384 + 16 on one scratch set: a short tail after two full chunks
''', '''\
# Chunks 384 + 384 + 16 on one scratch set: a short tail after two full chunks.
_MIXED_TOKENS = 784
'''),
]


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def main() -> int:
    tree = Path(sys.argv[1])
    before = {f: md5(tree / f) for f in UNTOUCHED}
    texts = {}
    for f, old, new in EDITS:
        t = texts.setdefault(f, (tree / f).read_text(encoding="utf-8"))
        n = t.count(old)
        if n != 1:
            print(f"EDIT MISS {f}: old text occurs {n} times:\n{old}", file=sys.stderr)
            return 2
        texts[f] = t.replace(old, new, 1)
    init = f"{PKG}/__init__.py"
    t = (tree / init).read_text(encoding="utf-8")
    i, j = t.find(OLD_NOTICE_START), t.find(OLD_NOTICE_END)
    if i != 0 or j < 0 or t.count(OLD_NOTICE_END) != 1:
        print(f"EDIT MISS {init}: attribution block not found at the top", file=sys.stderr)
        return 2
    texts[init] = NEW_NOTICE + t[j + len(OLD_NOTICE_END):]
    for f, t in texts.items():
        (tree / f).write_text(t, encoding="utf-8")
    after = {f: md5(tree / f) for f in UNTOUCHED}
    if before != after:
        print("UNTOUCHED FILES CHANGED", file=sys.stderr)
        return 3
    print(f"V2_EDITS OK: {len(EDITS)} replacements + the attribution block in {len(texts)} files; "
          f"{len(UNTOUCHED)} files byte-unchanged")
    return 0


if __name__ == "__main__":
    sys.exit(main())
