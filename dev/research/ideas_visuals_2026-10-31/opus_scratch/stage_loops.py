"""Stage-loop census (static SASS): backward-branch loops with 16 HGMMA and < 400 instructions, i.e. the WGS consumer
stage loop (one 256-K stage = 16 k16 steps = 16 code words per lane). Based on dev/research/moe_math_2026-10-30/sass_loops.py.
usage: python3 stage_loops.py <file.sass> [...]"""
import re, sys, collections
VEC = ("LOP3", "HMUL2", "IMAD", "SHF", "PRMT")
for path in sys.argv[1:]:
    funcs = {}; cur = None
    for ln in open(path):
        m = re.search(r'Function : (\S+)', ln)
        if m:
            cur = m.group(1); funcs[cur] = []; continue
        m = re.match(r'\s+/\*([0-9a-f]{4,})\*/\s+(.*?);', ln)
        if m and cur:
            funcs[cur].append((int(m.group(1), 16), m.group(2).strip()))
    rows = collections.Counter()
    for fn, ins in funcs.items():
        addr = {a: i for i, (a, _) in enumerate(ins)}
        for i, (a, t) in enumerate(ins):
            m = re.search(r'\bBRA\b.*?(0x[0-9a-f]+)', t)
            if not m:
                continue
            tgt = int(m.group(1), 16)
            if tgt >= a or tgt not in addr:
                continue
            body = ins[addr[tgt]:i + 1]
            ops = collections.Counter()
            for _, x in body:
                x = re.sub(r'^@!?U?P\w+\s+', '', x)
                ops[x.split()[0].split('.')[0]] += 1
            if ops['HGMMA'] != 16 or len(body) >= 400:
                continue
            vec = sum(ops[k] for k in VEC)
            key = (fn[-28:], len(body), ops['LOP3'], ops['HMUL2'], ops['IMAD'], ops['SHF'], ops['PRMT'], ops['LDS'], vec)
            rows[key] += 1
    print(f"== {path.split('/')[-1][:16]}")
    print("   count  func                          instr LOP3 HMUL2 IMAD SHF PRMT LDS  vec  vec/word instr/word")
    for k, n in sorted(rows.items(), key=lambda kv: -kv[1]):
        fn, L, lop, hm, im, sh, pr, lds, vec = k
        print(f"   {n:5d}  {fn:28s} {L:5d} {lop:4d} {hm:5d} {im:4d} {sh:3d} {pr:4d} {lds:3d} {vec:4d}  {vec/16:6.2f}  {L/16:6.2f}")
