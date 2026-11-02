"""Phase B generator: cand_keell_p.py + the SOW small-T kernel (sow_src.py) at M <= SOW_MAX_M. Deterministic.

Outputs (beside this script):
  cand_sow8_v1.py            candidate: SOW at M <= 8, WGS main above (the base's single WGS bank for every M)
  cand_sow16_v1.py           same, SOW at M <= 16
  local/cand_sow8_v1_sm120.py   TEST FIXTURE ONLY (never submit): no WGS build (wgmma is sm_90a only), 2-slot ring
                                 (sm_120 has 99 KB of smem per block); only M <= SOW_MAX_M can run.
  compile_sow_v1.py          compile-only adapter for dev/tools/preflight.py (all three SOW scale regimes + natural WGS)
Every anchor must match exactly once. Run: python3 -I make_phaseB.py
"""
import hashlib
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
BASE = HERE.parents[0] / "pubbase_20261102" / "keell" / "cand_keell_p.py"
BASE_MD5 = "4e48974e59cfeb27bda5ba43813d6986"
sys.path.insert(0, str(HERE))
from sow_src import SOW_SRC  # noqa: E402


def sub1(text, old, new, what):
    n = text.count(old)
    if n != 1:
        sys.exit(f"anchor '{what}' matched {n} times (need exactly 1)")
    return text.replace(old, new)


def build(max_m, ns, local=False):
    raw = BASE.read_bytes()
    if hashlib.md5(raw).hexdigest() != BASE_MD5:
        sys.exit("base md5 mismatch")
    s = raw.decode()
    hdr = [
        f"smallt_onelayout_20261102 SOW v1 (team NotPellew, 2026-11-02): base cand_keell_p.py md5 4e48974e plus SOW,",
        f"a small-T kernel for 1 <= M <= {max_m} that reads the same single WGS/KPERM3 NVFP4 bank (state['w'][12], [13]):",
        "tiny-build structure (16-row x full-K units, 8 mma.sync warps + 1 helper warp, first units issued before routing,",
        "per-job phase-B / final readiness counters with launch parity, column-parallel final pass, fixed-order sums).",
        "Weights: no second layout or copy; 6 TMA tensor-map descriptors per call view the existing bank.",
        "Numerics as the base: BF16 gate/up before SiLU, BF16 SiLU product, BF16 GEMM2 x BF16(1 + w), FP32 y and norm.",
        f"M > {max_m}: unchanged base path. Generator: make_phaseB.py; kernel source: sow_src.py.",
    ]
    if local:
        hdr = ["TEST FIXTURE FOR THE LOCAL sm_120 SOAK ONLY - NEVER SUBMIT: no WGS build, 2-slot SOW ring."] + hdr
    first, rest = s.split("\n", 1)
    assert first == "# okc: problem=muse_moe_w4a16"
    s = first + "\n" + "".join(f"# {h}\n" for h in hdr) + rest

    # 1. the SOW source and its dispatch constants, registered through the base's ALT_SRCS hook
    s = sub1(s, "# B3: all token counts consume the same WGS bank. No skinny builds.\nTINY_DEFINES = TINY2_DEFINES = MID_DEFINES = ()\n",
             "# B3: all token counts consume the same WGS bank. No skinny builds.\nTINY_DEFINES = TINY2_DEFINES = MID_DEFINES = ()\n\n"
             "# ---------------------------------------------------------------- SOW (smallt_onelayout_20261102)\n"
             "# Small-T kernel on the same WGS bank: M <= SOW_MAX_M runs it, larger M runs the WGS main build above.\n"
             f"SOW_MAX_M = {max_m}\n"
             f"SOW_NS = {ns}            # weight ring slots of one 16-row x full-K unit each (35 / 36 KB)\n"
             "SOW_DEFINES = (\"@sow\", f\"-DOKS_NS={SOW_NS}\")\n"
             "SOW_SRC = r'''" + SOW_SRC.strip("\n") + "\n'''\n"
             "ALT_SRCS[\"sow\"] = SOW_SRC\n\n\n"
             "def _sow_scratch(dev):\n"
             "    \"\"\"SOW scratch: [0] int32 launch counter + per-job doneA / doneB (two parities), [1] fp32 y rows (128 x 4096)\n"
             "    + per-tile sums of squares (128 x 256), [2] bf16 inter rows (128 x 4096). Zeroed once here; the kernel re-zeroes\n"
             "    the next launch's counters itself.\"\"\"\n"
             "    return [torch.zeros(64 + 4 * 64, dtype=torch.int32, device=dev),\n"
             "            torch.zeros(128 * HIDDEN + 128 * 256, dtype=torch.float32, device=dev),\n"
             "            torch.zeros(128 * HIDDEN, dtype=torch.bfloat16, device=dev)]\n",
             "B3 placeholder line")

    # 2. prepare builds the SOW module for this layer's scale regime (same suffix as the WGS module) and its scratch
    main_build = "    state[\"ext\"] = _ext(tuple(MAIN_DEFINES) + state[\"sfxm\"])\n    torch.cuda.synchronize()\n    return state\n"
    sow_build = ("    state[\"sow_ext\"] = _ext(tuple(SOW_DEFINES) + state[\"sfxm\"]) if SOW_MAX_M > 0 else None\n"
                 "    state[\"sow_scratch\"] = _sow_scratch(dev)\n")
    if local:
        s = sub1(s, main_build, "    state[\"ext\"] = None  # TEST FIXTURE: no WGS build on sm_120\n" + sow_build +
                 "    torch.cuda.synchronize()\n    return state\n", "prepare tail")
    else:
        s = sub1(s, main_build, "    state[\"ext\"] = _ext(tuple(MAIN_DEFINES) + state[\"sfxm\"])\n" + sow_build +
                 "    torch.cuda.synchronize()\n    return state\n", "prepare tail")

    # 3. kernel_fn: shape-based dispatch (M and prepare-time state only)
    s = sub1(s, "    out = torch.empty((M, HIDDEN), dtype=torch.bfloat16, device=x.device)\n    ext = state[\"ext\"]  # already compiled for THIS layer\n",
             "    out = torch.empty((M, HIDDEN), dtype=torch.bfloat16, device=x.device)\n"
             "    if M <= SOW_MAX_M and state.get(\"sow_ext\") is not None:  # small T: SOW on the same bank\n"
             "        state[\"sow_ext\"].okc_run(state[\"w\"], state[\"sow_scratch\"], x, ids, tw, out, state[\"lo\"], state[\"cnt\"], state[\"grid\"])\n"
             "        return out\n"
             "    ext = state[\"ext\"]  # already compiled for THIS layer\n",
             "kernel_fn dispatch")
    return s


ADAPTER = '''"""Compile-only adapter for dev/tools/preflight.py: cand_sow8_v1.py with every SOW scale regime exposed as the
preflight's tiny / tiny2 / mid build slots, and the natural SC6W+PRMT WGS main build. NEVER submit."""
from pathlib import Path
import importlib.util
p = Path(__file__).with_name('cand_sow8_v1.py')
spec = importlib.util.spec_from_file_location('sow8_v1_compile', p)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
_ext = m._ext
TINY_DEFINES = tuple(m.SOW_DEFINES) + ('-DOKC_PRMTSC=1', '-DOKC_SC6W=1')   # judge weights: SC6 + PRMT
TINY2_DEFINES = tuple(m.SOW_DEFINES) + ('-DOKC_PRMTSC=1',)                 # plain PRMT bytes
MID_DEFINES = tuple(m.SOW_DEFINES)                                         # generic exact LUT


def prepare(weights):
    return m.prepare(weights)


def kernel_fn(data, state):
    return m.kernel_fn(data, state)


def _main_defines(sfx):
    return tuple(m.MAIN_DEFINES) + ('-DOKC_SC6W=1',) + (() if sfx else ('-DOKC_PRMTSC=1',))
'''


def main():
    outs = {
        "cand_sow8_v1.py": build(8, 3),
        "cand_sow16_v1.py": build(16, 3),
        "local/cand_sow8_v1_sm120.py": build(8, 2, local=True),
        "compile_sow_v1.py": ADAPTER,
    }
    (HERE / "local").mkdir(exist_ok=True)
    for name, text in outs.items():
        path = HERE / name
        path.write_text(text)
        print(name, hashlib.md5(text.encode()).hexdigest())


if __name__ == "__main__":
    main()
