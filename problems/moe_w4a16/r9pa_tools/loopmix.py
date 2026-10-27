import re, sys, collections, subprocess
sass = open(sys.argv[1]).read()
funcs = re.split(r'\n\s*Function : ', sass)
want = sys.argv[2:]
def demangle(n):
    return subprocess.run(['c++filt'], input=n, capture_output=True, text=True).stdout.strip()
PIPE = {'LOP3':'alu','SHF':'alu','PRMT':'alu','ISETP':'alu','LEA':'alu?','IADD3':'alu?','SEL':'alu','FSEL':'alu','PLOP3':'alu','IMAD':'fmaH','HMUL2':'fma','HFMA2':'fma','FMUL':'fma','FADD':'fma','FFMA':'fma','HMMA':'tensor','LDG':'lsu','LDS':'lsu','STS':'lsu','STG':'lsu','MOV':'mov','LDGSTS':'lsu','IADD':'alu?'}
for f in funcs[1:]:
    name = f.split('\n',1)[0].strip()
    dn = demangle(name)
    if want and not any(w in dn for w in want): continue
    ins = []
    for line in f.split('\n'):
        m = re.match(r'\s*/\*([0-9a-f]{4,})\*/\s+(.*?);', line)
        if m: ins.append((int(m.group(1), 16), m.group(2).strip()))
    loops = []
    for addr, txt in ins:
        m = re.search(r'BRA\s+(?:\S+,\s*)?0x([0-9a-f]+)', txt)
        if m:
            tgt = int(m.group(1), 16)
            if tgt < addr:
                body = [t for a, t in ins if tgt <= a <= addr]
                nh = sum(1 for t in body if t.split()[0].startswith('HMMA') or re.sub(r'^@!?U?P\w+\s+','',t).startswith('HMMA'))
                if nh: loops.append((nh, tgt, addr, body))
    loops.sort(key=lambda x: (-x[0]))
    print('==', dn[:80], '| %d instrs %.1f KB' % (len(ins), len(ins)*16/1024))
    seen = set()
    for nh, s, e, body in loops[:3]:
        c = collections.Counter(); pipes = collections.Counter()
        for t in body:
            t2 = re.sub(r'^@!?U?P\w+\s+', '', t)
            op = t2.split()[0]; base = op.split('.')[0]
            if base == 'IMAD' and ('.MOV' in op): base = 'IMAD.MOV'
            if base == 'IMAD' and ('.SHL' in op): base = 'IMAD.SHL'
            if base == 'IMAD' and ('.HI' in op): base = 'IMAD.HI'
            c[base] += 1
        tot = len(body)
        print('  loop %x-%x: %d instrs, %d HMMA, %.2f instr/HMMA' % (s, e, tot, nh, tot/nh))
        print('    ', ', '.join('%s %d' % (k, v) for k, v in c.most_common()))
