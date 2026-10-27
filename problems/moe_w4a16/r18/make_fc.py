"""r18 fc = cand_r18_fb.py + one exceptional-path fix, nothing else (Kimi pre-submit review of decode o10i, which embeds
these kernels, found the pattern; the Opus review of r18_fb called the MoE copy L1): the except branch of _validate_table
did not clear state["rdy"]. If the validating call raises after K1 (and maybe K2) of a DFL choice launched but before the
combine kernel, the combine's counter reset never runs and the next DFL call would poll against stale counts. The fix is
state["rdy"].zero_() after the handler's synchronize. No CUDA source, table or driver changes.
usage (from problems/moe_w4a16): python r18/make_fc.py cand_r18_fb.py cand_r18_fc.py"""
import difflib
import hashlib
import sys

BASE_MD5 = "4b2445a9862b8419286579a73a1b12b5"   # cand_r18_fb.py

OLD = '''        except Exception as e:  # noqa: BLE001
            torch.cuda.synchronize()
            if _dfl(ch[4]):
'''
ADD = '''            # r18 fc: an exception before the combine kernel leaves the K1 release counters nonzero (only a completed DFL
            # call's combine resets them); clear them so the next DFL call polls against zero, not stale counts.
            state["rdy"].zero_()
'''
SPLIT = "            torch.cuda.synchronize()\n"


def main():
    base_path, out_path = sys.argv[1:3]
    raw = open(base_path, "rb").read()
    assert hashlib.md5(raw).hexdigest() == BASE_MD5, "base is not cand_r18_fb.py"
    src = raw.decode()
    c = src.count(OLD)
    assert c == 1, ("anchor matches", c)
    a, b = OLD.split(SPLIT)
    new = src.replace(OLD, a + SPLIT + ADD + b)
    d = [ln for ln in difflib.unified_diff(src.splitlines(True), new.splitlines(True), n=0) if not ln.startswith(("---", "+++", "@@"))]
    assert d == ["+" + ln for ln in ADD.splitlines(True)], d
    assert len(new) == len(src) + len(ADD)
    open(out_path, "w").write(new)
    print("wrote", out_path, hashlib.md5(new.encode()).hexdigest())


main()
