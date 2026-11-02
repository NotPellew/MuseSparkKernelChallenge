import sys, re, collections
def parse(fn):
    k = {}; cur=None
    for line in open(fn):
        m = re.match(r'\s+Function : (\S+)', line)
        if m:
            n = m.group(1); s = re.sub(r'.*attn_kernelILi(\d)ELb(\d)ELi(\d+)E.*', r'<\1,\2,\3>', n)
            cur = s if s != n else None
            if cur: k[cur]=collections.Counter()
            continue
        m = re.match(r'\s+/\*[0-9a-f]{4,}\*/\s+(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9_]*)(\.[A-Z0-9_.]*)?', line)
        if m and cur:
            op = m.group(1)
            if op == 'NOP': continue
            k[cur][op]+=1
            if op=='F2FP': k[cur]['F2FP'+(m.group(2) or '')]+=1
    return k
files = sys.argv[1:]
res = [parse(f) for f in files]
for n in sorted(res[0]):
    row=[]
    for r in res:
        c=r.get(n, collections.Counter())
        tot = sum(v for kk,v in c.items() if not kk.startswith('F2FP.'))
        bf = c['F2FP.BF16.F32.PACK_AB']
        row.append(f"{tot:5d} F2F{c['F2F']:3d} F2FP{c['F2FP']:4d}(bf{bf:3d}) PRMT{c['PRMT']:3d} IMAD{c['IMAD']:4d} LOP3{c['LOP3']:4d} SHF{c['SHF']:3d}")
    print(f"{n:9s}", ' | '.join(row))
