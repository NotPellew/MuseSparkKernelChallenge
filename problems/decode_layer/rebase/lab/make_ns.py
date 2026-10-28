"""LAB: deeper phase-B ring in decode's small MoE builds (A->B bubble, MoE lane, 2026-10-28 ~18:40 UTC).
Phase spread 0443: at T <= 16 every CTA idles from its own phase-A end until the slowest CTA's (2.5–2.6 µs), plus a
~1.5 µs handoff at bs1, with DRAM idle. Phase-B weight units are already pre-issued into the skinny ring at phase A's
end (BFLAG / preissuedB), but the ring has OKC_NS = 3 slots (_ma_ext's default). The fat-path smem reservation
(3 x 36 KB + 66 KB of x stages) dominates these builds, so OKC_NS 4 costs no smem and 5 needs 184 KB of ring
(~221 KB in total, under the 227 KB opt-in; the kernel allows NS <= 5). More slots = more W2 streamed during the
bubble, no extra DRAM bytes.
lab/v_ns4.py / v_ns5.py = cand_vj_np2w.py with -DOKC_NS=4 / 5 appended to MOE_TINY_DEFINES, MOE_TINY2_DEFINES and
MOE_MID_DEFINES (T <= 16; the WGS main build at T >= 17 is untouched). The extension tags carry the define.
usage: python3 problems/decode_layer/rebase/lab/make_ns.py"""
import hashlib
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
NP2W_MD5 = "f94e8b59fd6080533f379383e6506085"
base = (HERE.parent / "cand_vj_np2w.py").read_text()
if hashlib.md5(base.encode()).hexdigest() != NP2W_MD5:
    sys.exit("cand_vj_np2w.py is not the np2w this generator was written for")
for ns in (4, 5):
    s = base
    for name in ("MOE_TINY_DEFINES", "MOE_TINY2_DEFINES", "MOE_MID_DEFINES"):
        pat = re.compile(r"^(%s = \()(.*?)(\)\s*#.*)$" % name, re.M)
        m = pat.search(s)
        if not m or s.count(name + " = (") != 1:
            sys.exit(f"{name} not found once")
        items = m.group(2).rstrip().rstrip(",")
        s = s[:m.start()] + m.group(1) + items + f', "-DOKC_NS={ns}"' + m.group(3) + s[m.end():]
    (HERE / f"v_ns{ns}.py").write_text(s)
    print(f"wrote v_ns{ns}.py md5 {hashlib.md5(s.encode()).hexdigest()}")
