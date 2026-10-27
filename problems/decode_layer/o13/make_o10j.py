"""o10j (decode round 13) = o10i + two small robustness fixes, nothing else. No CUDA source, plan or table changes: every
CUDA source string is byte-identical to o10i (the generator asserts the diff is exactly the hunks below).

1. DFL self-check counters (Kimi pre-submit review, BLOCKER, dev/research/kimi_presubmit_decode_o10i.md): the except
   branch of _ms_df_check did not clear st["rdy"]. If an exception fires after K1 (and maybe K2) of a DFL call launched
   but before ext.combine, the combine's counter reset never runs, the handler turned that bucket DF-off and went on with
   stale counts (30 of 32 counters nonzero, sum 1920 in the review's probe); a later DFL call (the next bucket's, or a
   scored T32 call) then read `inter` before its producers finished (relative L2 0.43 with 40 us slow producers). Fix:
   st["rdy"].zero_() after the handler's synchronize.
2. Cold-container prepare (H200 rental, h200/results/adhoc_1027/A_decode_prep_trace.log): _warm_plans builds its SAFE_PLAN
   reference only when FA3 and Marlin import, and that reference runs SGLang's moe_wna16_marlin_gemm, which JIT-compiles
   its module with ninja on first use (~217 s on the H200; the judge image ships an empty JIT cache, prepare reached
   407 s against the 300 s limit; the judge run was fast only because the baseline had already built the module).
   Fix: _marlin_jit_ready() checks WITHOUT compiling whether that module is already usable (built in this process, or a
   built .so with the module's name in SGLang's JIT cache); if not, the warm checks run with ref=None (as when FA3 /
   Marlin are absent) and one line says so. When the module is built the behaviour is unchanged.
usage: python o13/make_o10j.py <cand_o10i_frozen.py | cand_o10i_cz_frozen.py> <out.py>"""
import difflib
import hashlib
import sys

BASES = {"7ac7b65d6ed8adcd2f4bb8b7d23b5f3d": "cz", "4350d2be52788ca09eebf0f6114a3cc7": "plain"}

# ---- edit 1: DFL self-check exception handler clears the release counters
OLD_RDY = '''            ok, msg = False, msg + f" ERR {type(ex).__name__}: {str(ex)[:80]}"
            torch.cuda.synchronize()
'''
ADD_RDY = '''            # o10j: an exception before the combine kernel leaves the K1 release counters nonzero (only a completed DFL
            # call's combine resets them); clear them so a later DFL call polls against zero, not stale counts.
            st["rdy"].zero_()
'''

# ---- edit 2: no Marlin JIT compile in prepare
OLD_DEF = "def _warm_plans(state):\n"
HELPER = '''def _marlin_jit_ready():
    """o10j: True only if SGLang's Marlin-MoE JIT module can be used WITHOUT compiling it: already built in this process,
    or a built .so with the module's name in SGLang's JIT cache (SGLANG_JIT_CACHE_DIR, else ~/.cache/sglang/jit). The
    judge image ships an empty cache and the first moe_wna16_marlin_gemm call compiles the module with ninja (~217 s on
    the H200, over the 300 s prepare limit). Any doubt or error answers False."""
    try:
        import os

        import sglang.kernels.ops.moe.moe_wna16_marlin as mm

        info = getattr(getattr(mm, "_jit_moe_wna16_marlin_module", None), "cache_info", None)
        if info is not None and info().currsize > 0:
            return True
        roots = [os.environ.get("SGLANG_JIT_CACHE_DIR"), os.path.join(os.path.expanduser("~"), ".cache", "sglang", "jit")]
        try:
            from sglang.kernels.jit.utils.compile.cache import cache_root

            roots.append(str(cache_root()))
        except Exception:  # noqa: BLE001
            pass
        seen = set()
        for root in roots:
            if not root or root in seen or not os.path.isdir(root):
                continue
            seen.add(root)
            base = root.rstrip(os.sep).count(os.sep)
            for dp, dn, files in os.walk(root):
                if dp.count(os.sep) - base >= 4:
                    dn[:] = []
                for f in files:
                    p = os.path.join(dp, f)
                    if f.endswith(".so") and "moe_wna16_marlin" in p[len(root):] and os.path.getsize(p) > 0:
                        return True
        return False
    except Exception:  # noqa: BLE001
        return False


'''
OLD_BUD = "    _BUDGET.update(t=None, warm_dts=[])\n"
ADD_BUD = '''    # o10j: the SAFE_PLAN reference runs SGLang's Marlin experts, whose JIT build would be compiled here (~217 s cold)
    marlin_ref = _HAS_FA3 and _HAS_MARLIN and _marlin_jit_ready()
    if _HAS_FA3 and _HAS_MARLIN and not marlin_ref:
        lines.append("[warm] marlin JIT not built: SAFE_PLAN reference skipped (no compile in prepare)")
'''
OLD_IF = "            if (_HAS_FA3 and _HAS_MARLIN) or SELF_CHECK_LOCAL:\n"
NEW_IF = "            if marlin_ref or SELF_CHECK_LOCAL:\n"


def main():
    base_path, out_path = sys.argv[1:3]
    raw = open(base_path, "rb").read()
    kind = BASES.get(hashlib.md5(raw).hexdigest())
    assert kind, "base is not cand_o10i_frozen.py / cand_o10i_cz_frozen.py"
    src = raw.decode()
    new = src
    for old, rep in ((OLD_RDY, OLD_RDY + ADD_RDY), (OLD_DEF, HELPER + OLD_DEF), (OLD_BUD, OLD_BUD + ADD_BUD), (OLD_IF, NEW_IF)):
        c = new.count(old)
        assert c == 1, ("anchor matches", c, old[:80])
        new = new.replace(old, rep)
    # diff discipline: exactly the inserted hunks and the one rewritten condition, in file order
    d = [ln for ln in difflib.unified_diff(src.splitlines(True), new.splitlines(True), n=0) if not ln.startswith(("---", "+++", "@@"))]
    assert [ln[1:] for ln in d if ln.startswith("-")] == [OLD_IF], d
    assert "".join(ln[1:] for ln in d if ln.startswith("+")) == ADD_RDY + HELPER + ADD_BUD + NEW_IF, d
    open(out_path, "w").write(new)
    print("wrote", out_path, kind, hashlib.md5(new.encode()).hexdigest())


main()
