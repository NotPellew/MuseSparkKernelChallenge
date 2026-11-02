"""Classify compute-sanitizer synccheck reports of the attention kernels against the built extension's SASS.

For every "Barrier error detected" report it finds the instruction at the reported kernel offset and classifies it:
  ROLE-SPLIT-CTA-BARRIER  a `BAR.SYNC.DEFER_BLOCKING 0x0` (CTA-wide bar.sync 0) inside a warp-specialized flat kernel
                          (attn_kernel<L, true, 0>), in the producer region (after USETMAXREG.DEALLOC) or the consumer
                          region (after USETMAXREG.TRY_ALLOC): the per-segment __syncthreads that both roles execute
                          from their own inlined segment() copies (cand: segment start / producer end / consumer end).
                          Known class: same count per segment on both roles, data correct; spec issue (aligned
                          bar.sync from different PCs), reproduced by synccheck/role_barrier_repro.cu.
  OTHER                   anything else: investigate before any submit.
Usage: python3 classify_synccheck.py <synccheck log> <extension .so | saved .sass text>   (exit 1 if any OTHER)
"""
import collections
import re
import subprocess
import sys


def sass_by_kernel(so):
    if so.endswith(".sass"):   # a saved `cuobjdump -sass` / preflight PREFLIGHT_DUMP_SASS text
        out = open(so, errors="replace").read()
    else:
        out = subprocess.run(["cuobjdump", "-sass", so], capture_output=True, text=True, check=True).stdout
    kern, cur = {}, None
    for line in out.splitlines():
        m = re.match(r"\s+Function : (\S+)", line)
        if m:
            cur = m.group(1)
            kern[cur] = []
            continue
        m = re.match(r"\s+/\*([0-9a-f]{4,})\*/\s+(.*?);", line)
        if m and cur:
            kern[cur].append((int(m.group(1), 16), m.group(2).strip()))
    return kern


def demangled_key(name):
    m = re.search(r"attn_kernel<\(int\)(\d), \(bool\)(\d), \(int\)(\d+)>", name) or \
        re.search(r"attn_kernel<(\d), (true|false|1|0), (\d+)>", name)
    if not m:
        return None
    flat = m.group(2) in ("1", "true")
    return f"ILi{m.group(1)}ELb{int(flat)}ELi{m.group(3)}E"


def main():
    log, so = sys.argv[1], sys.argv[2]
    kern = sass_by_kernel(so)
    reports = collections.Counter()
    text = open(log, errors="replace").read()
    for m in re.finditer(r"Barrier error detected\.([^\n]*)\n=+\s+at (?:\[clone )?(.*?attn_kernel<[^\]]*?>)[^+\n]*\+0x([0-9a-f]+)", text):
        reports[(m.group(1).strip(), m.group(2), int(m.group(3), 16))] += 1
    other = 0
    for (what, kname, off), n in sorted(reports.items()):
        key = demangled_key(kname)
        sass = next((v for k, v in kern.items() if key and key in k), None)
        ins, region = "?", "?"
        if sass:
            ins = next((s for a, s in sass if a == off), "?")
            dealloc = next((a for a, s in sass if s.startswith("USETMAXREG.DEALLOC")), None)
            alloc = next((a for a, s in sass if s.startswith("USETMAXREG.TRY_ALLOC")), None)
            region = ("producer" if dealloc is not None and off > dealloc else
                      "consumer" if alloc is not None and off > alloc else "shared")
        flat = key is not None and "ELb1E" in key
        known = flat and ins.startswith("BAR.SYNC.DEFER_BLOCKING 0x0") and region in ("producer", "consumer")
        other += 0 if known else 1
        print(f"{'ROLE-SPLIT-CTA-BARRIER' if known else 'OTHER':22s} x{n:<6d} {kname} +0x{off:x}: {ins} "
              f"[{region}] ({what})")
    print(f"SYNC_CLASSIFY reports {sum(reports.values())} sites {len(reports)} other {other}")
    return 1 if other else 0


if __name__ == "__main__":
    sys.exit(main())
