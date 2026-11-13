#!/usr/bin/env python3
"""v2d (host-side only) edits, applied in place to a tree of v2c (75f5bab8; tests/make_tree.sh of the v2c packet).

  python3 -I -B serving/m0e_v2d_20261113/tools/v2d_edits.py <tree>

The memory fix of dev/research/memory_gap_v2c_20261113/DECISION_fable.md section 5: PyTorch's caching allocator carves a
new tensor out of the smallest cached block that fits and keeps the rest of that block reserved while the tensor lives;
SGLang counts such reserved-but-unallocated memory as weight memory and sizes the KV pool without it. v2c's down bank
(280 MiB) took the previous layer's freed 512 MiB gate/up code block, 59 times, and the scratch a 256 MiB temporary.
  M-a packing.py: build_banks allocates both banks first, at sizes from a formula (_expert_bytes); _fill_bank fills the
      given bank and keeps its per-expert size assert (expert 0 included); on_expert still runs before experts 1..31
  M-b admission.py _prepare: empty_cache, then the scratch (runner.shared_state), then build_banks
  M-c muse_spark_nvfp4_moe.py _process_weights_for_marlin: one empty_cache after the checkpoint tensors are deleted, and
      the same call on a rejected layer before the stock repack (both only when _fast_moe_may_run())
Every edit replaces one exact old text that must occur exactly once; any miss aborts before a write. verify_banks,
csrc/, build.py, runner.py, selftest.py, __init__.py, environ.py and muse_spark_fp4_moe.py are checked byte-unchanged.
"""
import hashlib
import sys
from pathlib import Path

PKG = "python/sglang/srt/layers/moe/muse_spark_wgs"
HOOK = "python/sglang/srt/layers/muse_spark/muse_spark_nvfp4_moe.py"
UNTOUCHED = [f"{PKG}/build.py", f"{PKG}/runner.py", f"{PKG}/selftest.py", f"{PKG}/__init__.py", f"{PKG}/csrc/wgs_api.h",
             f"{PKG}/csrc/wgs_common.cuh", f"{PKG}/csrc/wgs_kernel.cuh", f"{PKG}/csrc/wgs_launch.cu",
             f"{PKG}/csrc/wgs_pipeline.cuh", "python/sglang/srt/environ.py",
             "python/sglang/srt/layers/muse_spark/muse_spark_fp4_moe.py"]

EDITS = [
    # ------------------------------------------------------------------ M-a packing.py: allocate, then fill
    (f"{PKG}/packing.py", '''\
def _fill_bank(dev, pack, on_expert: Optional[Callable[[], None]]) -> torch.Tensor:
    """Pack local experts 0..31 into one preallocated bank (no list + cat transient)."""
    first = pack(0)
    per = first.numel()
    bank = torch.empty(per * _LOCAL_EXPERTS, dtype=torch.uint8, device=dev)
    bank[:per] = first
    del first
    for e in range(1, _LOCAL_EXPERTS):
        if on_expert is not None:
            on_expert()
        part = pack(e)
        assert part.numel() == per, (part.numel(), per)
        bank[e * per : (e + 1) * per] = part
        del part
    return bank


def build_banks(
    layer, *, sc6: bool, on_expert: Optional[Callable[[], None]] = None
) -> tuple:
    """(gate/up bank, down bank) from the layer's checkpoint-layout tensors."""
    dev = layer.gate_up_proj.device
    w13, s13 = layer.gate_up_proj, layer.gate_up_proj_weight_scale
    w2, s2 = layer.down_proj, layer.down_proj_weight_scale
    rows_a, rows_b = _gate_up_rows(dev), torch.arange(_HIDDEN, device=dev)
    wa = _fill_bank(dev, lambda e: _wgs_copy(w13[e], s13[e], rows_a, sc6), on_expert)
    wb = _fill_bank(dev, lambda e: _wgs_copy(w2[e], s2[e], rows_b, sc6), on_expert)
    return wa, wb
''', '''\
def _expert_bytes(codes: torch.Tensor, sc6: bool) -> int:
    """Bytes of one local expert in a bank: its codes, then its block scales (768 per 1,024 bytes with SC6)."""
    rows, code_bytes = codes.shape[1], codes.shape[2]
    scale_bytes = _UNIT_SCALE_BYTES_SC6 if sc6 else _UNIT_SCALE_BYTES
    scales = rows * (code_bytes // 8) * scale_bytes // _UNIT_SCALE_BYTES
    return rows * code_bytes + scales


def _fill_bank(
    bank: torch.Tensor, pack, on_expert: Optional[Callable[[], None]]
) -> torch.Tensor:
    """Pack local experts 0..31 into the preallocated bank (no list + cat transient)."""
    per = bank.numel() // _LOCAL_EXPERTS
    for e in range(_LOCAL_EXPERTS):
        if e and on_expert is not None:
            on_expert()
        part = pack(e)
        assert part.numel() == per, (part.numel(), per)
        bank[e * per : (e + 1) * per] = part
        del part
    return bank


def build_banks(
    layer, *, sc6: bool, on_expert: Optional[Callable[[], None]] = None
) -> tuple:
    """(gate/up bank, down bank) from the layer's checkpoint-layout tensors."""
    dev = layer.gate_up_proj.device
    w13, s13 = layer.gate_up_proj, layer.gate_up_proj_weight_scale
    w2, s2 = layer.down_proj, layer.down_proj_weight_scale
    # Both banks before any packing temporary: each then gets a cached block of its own size, never the
    # rest of a larger one (see admission._prepare).
    wa = torch.empty(
        _LOCAL_EXPERTS * _expert_bytes(w13, sc6), dtype=torch.uint8, device=dev
    )
    wb = torch.empty(
        _LOCAL_EXPERTS * _expert_bytes(w2, sc6), dtype=torch.uint8, device=dev
    )
    rows_a, rows_b = _gate_up_rows(dev), torch.arange(_HIDDEN, device=dev)
    _fill_bank(wa, lambda e: _wgs_copy(w13[e], s13[e], rows_a, sc6), on_expert)
    _fill_bank(wb, lambda e: _wgs_copy(w2[e], s2[e], rows_b, sc6), on_expert)
    return wa, wb
'''),
    # ------------------------------------------------------------------ M-b admission.py: long-lived first, on an emptied cache
    (f"{PKG}/admission.py", '''\
    check = lambda step: _check_time(deadline, step)  # noqa: E731
    banks = packing.build_banks(layer, sc6=sc6, on_expert=lambda: check("repack"))
''', '''\
    check = lambda step: _check_time(deadline, step)  # noqa: E731
    # What this layer keeps on the device (its banks; once per device, the scratch) is allocated first, on an
    # emptied allocator cache. Carved out of a larger cached block (the previous layer's freed gate/up codes fit
    # the down bank), an allocation pins the rest of that block: empty_cache() cannot return it, and SGLang
    # sizes the KV pool from the device's free memory.
    torch.cuda.empty_cache()
    runner.shared_state(layer.gate_up_proj.device)
    banks = packing.build_banks(layer, sc6=sc6, on_expert=lambda: check("repack"))
'''),
    # ------------------------------------------------------------------ M-c the hook: one empty_cache for both outcomes
    (HOOK, '''\
                # The layer owns the packed banks now; free the checkpoint layout.
                for _, native in self._MARLIN_PARAM_ALIASES:
                    del layer._parameters[native]
                return None
        for alias, native in self._MARLIN_PARAM_ALIASES:
''', '''\
                # The layer owns the packed banks now; free the checkpoint layout.
                for _, native in self._MARLIN_PARAM_ALIASES:
                    del layer._parameters[native]
                # Return the freed checkpoint blocks and this layer's temporaries to the device, so that no
                # later allocation is carved out of them (SGLang counts cached memory as weight memory).
                torch.cuda.empty_cache()
                return None
            # The same for a layer that keeps stock Marlin: its banks and temporaries are cached now, and
            # the stock repack below would otherwise take part of a larger block.
            torch.cuda.empty_cache()
        for alias, native in self._MARLIN_PARAM_ALIASES:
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
    # verify_banks must stay byte-identical: everything from its definition to the end of packing.py
    pk = f"{PKG}/packing.py"
    old_vb = (tree / pk).read_text(encoding="utf-8").split("def verify_banks(", 1)[1]
    new_vb = texts[pk].split("def verify_banks(", 1)[1]
    if old_vb != new_vb:
        print("verify_banks changed", file=sys.stderr)
        return 3
    for f, t in texts.items():
        (tree / f).write_text(t, encoding="utf-8")
    if before != {f: md5(tree / f) for f in UNTOUCHED}:
        print("UNTOUCHED FILES CHANGED", file=sys.stderr)
        return 3
    print(f"V2D_EDITS OK: {len(EDITS)} replacements in {len(texts)} files; verify_banks byte-identical; "
          f"{len(UNTOUCHED)} files byte-unchanged")
    return 0


if __name__ == "__main__":
    sys.exit(main())
