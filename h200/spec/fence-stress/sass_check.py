#!/usr/bin/env python3
"""SASS gate for h200/spec/fence-stress.

Answers three questions per kernel instantiation, from `cuobjdump -sass` of the cubin:

  1. does the variant have a proxy fence (MEMBAR.ALL.CTA + FENCE.VIEW.ASYNC.S) or not?
  2. how many generic shared reads (LDS/LDSM) sit between the last full-barrier wait and the empty-barrier
     ARRIVE, i.e. how deep the in-flight read batch actually is?  (ptxas CSEs duplicate-address loads, so this
     is not always the source-level BATCH -- that is why we measure it)
  3. did ptxas move any read AFTER the arrive?  If yes the variant is INVALID for the fence question: its loads
     are ordered after the release by the compiler, not by hardware.

The kernel is built so that the compare loop after the arrive emits NO LDS, therefore any LDS after the ARRIVE
inside the loop body is a reordered load.

usage: sass_check.py CUDA_OBJDUMP CUBIN [--json OUT] [--dump VARIANT_FILTER]
"""
import json
import re
import subprocess
import sys

INSTR_RE = re.compile(r'/\*([0-9a-f]{4,})\*/\s+(@!?U?P\d+\s+)?([A-Z][A-Z0-9_.]*)')


def demangle(name):
    try:
        out = subprocess.run(["c++filt", name], capture_output=True, text=True, check=False).stdout.strip()
        return out or name
    except FileNotFoundError:
        return name


def parse_sass(path):
    txt = open(path, "r", errors="replace").read()
    chunks = re.split(r"\n\s*Function : ", txt)
    kernels = []
    for ch in chunks[1:]:
        name = ch.split("\n")[0].strip()
        instrs = []
        for line in ch.split("\n"):
            m = INSTR_RE.search(line)
            if m:
                instrs.append((int(m.group(1), 16), m.group(3)))
        if instrs:
            kernels.append((name, instrs))
    return kernels


def variant_of(name):
    d = demangle(name)
    m = re.search(r"stress_kernel<([-0-9, ]+)>", d)
    if not m:
        return None
    args = [int(x) for x in m.group(1).split(",")]
    if len(args) != 9:
        return None
    nwg, reader, fence, clob, batch, ns, pwait, pos, conf = args
    return dict(nwg=nwg, reader=reader, fence=fence, clobber=clob, batch=batch, ns=ns, pwait=pwait, posctrl=pos,
                conf=conf)


# a scan must not cross control flow or a barrier op; a MEMBAR/FENCE/NOP/WARPSYNC does not end the window
# (it is between the reads and the release on purpose in the fenced variants)
STOP = ("BRA", "BSSY", "BSYNC", "EXIT", "RET", "KILL", "BAR", "SYNCS", "UBLKCP", "BPT")


def _stop(op):
    """true when the scan must not cross this instruction: control flow or another barrier op"""
    return op.startswith(STOP)


def analyse(instrs):
    n_membar = sum(1 for _, op in instrs if op.startswith("MEMBAR"))
    n_view = sum(1 for _, op in instrs if "VIEW.ASYNC" in op or "FENCE" in op)
    # SASS names: mbarrier.arrive -> ARRIVES / SYNCS.ARRIVE ; mbarrier.arrive.expect_tx -> UBLKCP
    arrives = [i for i, (_, op) in enumerate(instrs) if op.startswith("ARRIVE") or ".ARRIVE" in op]
    lds = [i for i, (_, op) in enumerate(instrs) if op.startswith("LDS") or op.startswith("LDSM")]
    # the read batch + arrive live in the same basic block; take the widest window that ends at an arrive
    # achieved in-flight depth = the largest read batch that sits immediately before an arrive;
    # INVALID = any arrive that is followed by loads (the release overtook the reads)
    best_before = 0
    worst_after = 0
    for a in arrives:
        before = 0
        for j in range(a - 1, max(-1, a - 96), -1):
            op = instrs[j][1]
            if op.startswith("LDS") or op.startswith("LDSM"):
                before += 1
            elif _stop(op):
                break
        after = 0
        for j in range(a + 1, min(len(instrs), a + 97)):
            op = instrs[j][1]
            if op.startswith("LDS") or op.startswith("LDSM"):
                after += 1
            elif _stop(op):
                break
        best_before = max(best_before, before)
        worst_after = max(worst_after, after)
    return dict(membar=n_membar, fence_view=n_view, n_arrive=len(arrives), lds_total=len(lds),
                lds_before_arrive=best_before, lds_after_arrive=worst_after)


def main():
    args = sys.argv[1:]
    if len(args) < 2:
        print(__doc__)
        return 2
    objdump, cubin = args[0], args[1]
    json_out = None
    dump = None
    i = 2
    while i < len(args):
        if args[i] == "--json":
            json_out = args[i + 1]
            i += 2
        elif args[i] == "--dump":
            dump = args[i + 1]
            i += 2
        else:
            i += 1
    sass = subprocess.run([objdump, "-sass", cubin], capture_output=True, text=True)
    if sass.returncode != 0:
        print("cuobjdump failed:", sass.stderr[:400])
        return 1
    txt = sass.stdout
    kernels = parse_sass_text(txt)
    rows = []
    for name, instrs in kernels:
        v = variant_of(name)
        if v is None:
            continue
        a = analyse(instrs)
        a.update(v)
        a["symbol"] = name
        a["verdict"] = "POSCTRL(deliberate)" if v["posctrl"] else (
            "INVALID(loads after arrive)" if a["lds_after_arrive"] else "ok")
        rows.append(a)
        if dump and dump in name:
            for addr, op in instrs:
                print("%04x %s" % (addr, op))
    rows.sort(key=lambda r: (r["nwg"], r["reader"], r["fence"], r["clobber"], r["batch"], r["conf"], r["ns"],
                             r["pwait"], r["posctrl"]))
    hdr = ("nwg reader       fence          clob batch conf ns pw pos | MEMBAR VIEW LDSbefore LDSafter ARRIVES verdict")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print("%3d %-12s %-14s %4d %5d %4d %2d %2d %3d | %6d %4d %9d %8d %7d %s" %
              (r["nwg"], ["lds.asm", "ldmatrix", "lds.cpp"][r["reader"]],
               ["nofence", "fence.full", "fence.readonly", "fence.nop"][r["fence"]], r["clobber"], r["batch"], r["conf"], r["ns"],
               r["pwait"], r["posctrl"], r["membar"], r["fence_view"], r["lds_before_arrive"],
               r["lds_after_arrive"], r["n_arrive"], r["verdict"]))
    if json_out:
        json.dump(rows, open(json_out, "w"), indent=1)
        print("\nwrote", json_out)
    return 0


def parse_sass_text(txt):
    chunks = re.split(r"\n\s*Function : ", txt)
    kernels = []
    for ch in chunks[1:]:
        name = ch.split("\n")[0].strip()
        instrs = []
        for line in ch.split("\n"):
            m = INSTR_RE.search(line)
            if m:
                instrs.append((int(m.group(1), 16), m.group(3)))
        if instrs:
            kernels.append((name, instrs))
    return kernels


if __name__ == "__main__":
    sys.exit(main())
