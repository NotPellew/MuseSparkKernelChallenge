"""Decode drop-ins of the SOW small-T expert kernel (team NotPellew, 2026-11-02). Deterministic generator.

  trx/cand_trx_p2.py   (md5 05cad7d2...)  -> trx/cand_trx_p2_sow.py
  keell/cand_keell_p3.py (md5 fd7092e0...) -> keell/cand_keell_p3_sow.py
  + compile-only preflight adapters trx/compile_sow_trx_p2.py, keell/compile_sow_keell_p3.py (NEVER submit)

Each output = the parent, byte for byte, plus a header comment after line 1 and one appended block:
- SOW_SRC (byte-identical to sow_src.py, the kernel of problems/moe_w4a16/smallt_onelayout_20261102/cand_sow8_v1.py);
- _sow_ext: its own load_inline builder (the layer's scale regime: plain PRMT bank or SC6 + PRMT bank);
- _SowRun: the agent MoE call contract (okc_run(w, scratch, x, ids, tw, out, lo, nloc, grid), okc_set_pdl) with SOW's own
  scratch, so the parent's MoE call sites stay unchanged;
- _sow_install(st): after the parent's whole prepare, only for a layer that holds the WGS bank (bank size decides the
  regime; anything else leaves the parent path);
- wrappers of the parent's final _moe(M, state) (T <= SOW_MAX_T -> SOW) and final prepare.
No existing line changes. Run: python3 -I make_decode_sow.py
"""
import hashlib
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[2]
DEC = REPO / "problems" / "decode_layer" / "pubbase_20261102"
sys.path.insert(0, str(HERE))
from sow_src import SOW_SRC  # noqa: E402

PARENTS = [
    ("trx/cand_trx_p2.py", "05cad7d23c91660eba19b672a84203e3", "trx/cand_trx_p2_sow.py", "trx/compile_sow_trx_p2.py"),
    ("keell/cand_keell_p3.py", "fd7092e0fd372d4fe40daba6927104f1", "keell/cand_keell_p3_sow.py", "keell/compile_sow_keell_p3.py"),
]

HEADER = [
    "NotPellew SOW drop-in (generator problems/moe_w4a16/smallt_onelayout_20261102/make_decode_sow.py, 2026-11-02):",
    "parent {parent} (md5 {md5}) byte for byte, plus one appended block at the end. At T <= 8 the routed experts run SOW,",
    "a small-T kernel that reads this layer's single WGS/KPERM3 bank (ma_w[12], ma_w[13]) and nothing else (no second",
    "layout); larger T and Marlin-only layers keep the parent's path. Kernel = smallt_onelayout_20261102/sow_src.py.",
]

BLOCK = r'''


# ======================================================================================================================
# NotPellew SOW drop-in (problems/moe_w4a16/smallt_onelayout_20261102). T <= SOW_MAX_T: the routed experts run SOW on
# this layer's single WGS/KPERM3 bank, same call contract as the agent build (okc_run / okc_set_pdl), with its own small
# scratch. Numerics as the agent WGS build: FP32 accumulation, BF16 gate/up before SiLU, BF16 product, BF16 GEMM2 times
# BF16(1 + w), FP32 y and norm, BF16 output. Cooperative launch; PDL-aware (griddepcontrol.wait before any input read).
SOW_MAX_T = 8
SOW_NS = 3   # weight ring slots, one 16-row x full-K unit (36 / 35 KB) each
SOW_SRC = r"""__SOW_SRC__"""
_SOW_CPP = r"""
#include <torch/extension.h>
void okc_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
             torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid);
void okc_set_pdl(int64_t on);
std::vector<int64_t> okc_attrs();
"""
_SOW_EXTS = {}


def _sow_ext(defs):
    """SOW module for one scale regime (cached by source and defines: compiled code only)."""
    defs = tuple(defs)
    if defs not in _SOW_EXTS:
        import hashlib as _sow_hash
        major, minor = torch.cuda.get_device_capability()
        arch = f"{major}{minor}" + ("a" if major == 9 else "")
        tag = _sow_hash.md5((_SOW_CPP + SOW_SRC + repr((defs, SOW_NS))).encode()).hexdigest()[:16]
        _SOW_EXTS[defs] = load_inline(
            name=f"np_sow_{tag}_sm{arch}", cpp_sources=_SOW_CPP, cuda_sources=SOW_SRC,
            functions=["okc_run", "okc_set_pdl", "okc_attrs"],
            extra_cuda_cflags=["-O3", f"-gencode=arch=compute_{arch},code=sm_{arch}", "-lineinfo", f"-DOKS_NS={SOW_NS}", *defs],
            verbose=False)
    return _SOW_EXTS[defs]


def _sow_scratch(dev):
    """[0] int32 launch counter + per-job readiness counters (two parities), [1] fp32 y rows + per-tile sums of squares,
    [2] bf16 inter rows; 128 routes (T <= 16)."""
    return [torch.zeros(64 + 4 * 64, dtype=torch.int32, device=dev),
            torch.zeros(128 * 4096 + 128 * 256, dtype=torch.float32, device=dev),
            torch.zeros(128 * 4096, dtype=torch.bfloat16, device=dev)]


class _SowRun:
    """okc_run(w, scratch, x, ids, tw, out, lo, nloc, grid) / okc_set_pdl of the agent build, on SOW. The agent scratch
    passed by the parent's call sites is not touched; SOW uses its own."""

    def __init__(self, ext, scratch):
        self._ext, self._scratch = ext, scratch

    def okc_run(self, w, scratch, x, ids, tw, out, lo, nloc, grid):
        return self._ext.okc_run(w, self._scratch, x, ids, tw, out, lo, nloc, grid)

    def okc_set_pdl(self, on):
        return self._ext.okc_set_pdl(on)

    def __deepcopy__(self, memo):
        return self


def _sow_install(st):
    """SOW for a layer that holds the WGS bank with PRMT-exact scales; the bank's size decides plain vs SC6 packing."""
    st["sow"] = None
    w = st.get("ma_w")
    if SOW_MAX_T <= 0 or not st.get("ma_ok") or "-DOKC_PRMTSC=1" not in tuple(st.get("ma_sfx") or ()) or not w or len(w) < 14:
        return st
    na, nb = w[12].numel() * w[12].element_size(), w[13].numel() * w[13].element_size()
    if (na, nb) == (32 * 512 * 36864, 32 * 256 * 36864):
        defs = ("-DOKC_PRMTSC=1",)
    elif (na, nb) == (32 * 512 * 35840, 32 * 256 * 35840):
        defs = ("-DOKC_PRMTSC=1", "-DOKC_SC6W=1")
    else:
        return st
    st["sow"] = _SowRun(_sow_ext(defs), _sow_scratch(w[12].device))
    return st


_sow_parent_moe = _moe


def _moe(M=None, state=None):
    if state is not None and M is not None and M <= SOW_MAX_T and state.get("sow") is not None:
        return state["sow"]
    return _sow_parent_moe(M, state)


_sow_parent_prepare = prepare


def prepare(weights):
    st = _sow_parent_prepare(weights)
    _sow_install(st)
    torch.cuda.synchronize()
    return st
'''

KEELL_HEADER = [
    "Size (the 1,000,000-byte file limit; the parent is 993,850 bytes): the inline helper-warp-zero twin source of the",
    "skinny tiny / tiny2 / mid MoE builds (_MA_ALT_SRCS['moe_helper0'], one 141 KB line) is dropped with the one",
    "import-time _df_patch call that reads it, and MOE_TINY/TINY2/MID_DEFINES are () (B3). The parent's active policy",
    "(its final prepare and _moe) never builds those variants: they were reachable only from its superseded prepare chain.",
]
KEELL_LINE_PREFIX = '_MA_ALT_SRCS["moe_helper0"] = \'\\n// muse_moe_w4a16 v2: one persistent kernel'
KEELL_DF = '_MA_ALT_SRCS["moe_helper0df"] = _df_patch(_MA_ALT_SRCS["moe_helper0"])\n'
KEELL_TAIL = '''


# NotPellew (B3, 1 MB): no skinny MoE builds; their helper-warp-zero twin source is not in this file.
MOE_TINY_DEFINES = MOE_TINY2_DEFINES = MOE_MID_DEFINES = ()
'''


def keell_trim(body):
    lines = body.split("\n")
    hits = [i for i, ln in enumerate(lines) if ln.startswith(KEELL_LINE_PREFIX)]
    if len(hits) != 1 or len(lines[hits[0]]) < 100000:
        sys.exit(f"keell: helper0 line matched {len(hits)} times")
    lines[hits[0]] = ("# NotPellew SOW drop-in (1 MB limit): the inline helper-warp-zero twin source of the skinny MoE builds "
                      "(_MA_ALT_SRCS['moe_helper0']) was here; the active policy never builds those variants.")
    body = "\n".join(lines)
    if body.count(KEELL_DF) != 1:
        sys.exit("keell: _df_patch application not found exactly once")
    return body.replace(KEELL_DF, "# (dropped with that source: the moe_helper0df variant derived from it)\n")


ADAPTER = '''"""Compile-only adapter for dev/tools/preflight.py: builds ONLY the SOW module of {out} (regime {regime}),
through that file's own _sow_ext, in the preflight's moe_tiny slot. NEVER submit."""
from pathlib import Path
import importlib.util
p = Path(__file__).with_name('{outname}')
spec = importlib.util.spec_from_file_location('{modname}', p)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
MOE_TINY_DEFINES = ('@sowpf',) + {defs!r}


def _moe_build(defines):
    assert defines and defines[0] == '@sowpf'
    return m._sow_ext(tuple(defines[1:]))


def prepare(weights):
    return m.prepare(weights)


def kernel_fn(data, state):
    return m.kernel_fn(data, state)
'''


def main():
    assert '"""' not in SOW_SRC
    for parent, md5, out, adapter in PARENTS:
        raw = (DEC / parent).read_bytes()
        got = hashlib.md5(raw).hexdigest()
        if got != md5:
            sys.exit(f"{parent}: md5 {got} != {md5}")
        text = raw.decode()
        first, rest = text.split("\n", 1)
        assert first == "# okc: problem=muse_decode_layer", first
        hdr = "".join("# " + h.format(parent=parent, md5=md5[:8]) + "\n" for h in HEADER)
        body = rest if rest.endswith("\n") else rest + "\n"
        tail = ""
        if "keell" in parent:
            hdr += "".join("# " + h + "\n" for h in KEELL_HEADER)
            body = keell_trim(body)
            tail = KEELL_TAIL
        new = first + "\n" + hdr + body.rstrip("\n") + BLOCK.replace("__SOW_SRC__", SOW_SRC.strip("\n")) + tail
        (DEC / out).write_text(new)
        regime = "plain PRMT" if "trx" in parent else "SC6 + PRMT"
        defs = ("-DOKC_PRMTSC=1",) if "trx" in parent else ("-DOKC_PRMTSC=1", "-DOKC_SC6W=1")
        ad = ADAPTER.format(out=out, outname=pathlib.Path(out).name, modname=pathlib.Path(out).stem + "_pf",
                            regime=regime, defs=defs)
        (DEC / adapter).write_text(ad)
        print(out, hashlib.md5(new.encode()).hexdigest())
        print(adapter, hashlib.md5(ad.encode()).hexdigest())


if __name__ == "__main__":
    main()
