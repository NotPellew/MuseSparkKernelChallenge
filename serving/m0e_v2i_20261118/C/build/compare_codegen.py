"""Disassemble SC6 gate/up and down from both compiled extensions and count static opcodes."""
import csv
import hashlib
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

packet = Path(__file__).resolve().parents[1]
if sys.argv[1] == "extract":
    base = packet.parent/'B/patch.diff'
    assert hashlib.md5(base.read_bytes()).hexdigest() == '8f97133774f5acf97cd6e2a034392291'
    source = Path(sys.argv[2])
    for block in base.read_bytes().split(b'diff --git ')[1:]:
        name = block.splitlines()[0].split(b' b/')[1].decode()
        if '/muse_spark_wgs/' in name:
            assert b'--- /dev/null\n' in block
            dest = source/name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(b''.join(s[1:] for s in block.splitlines(keepends=True) if s.startswith(b'+') and not s.startswith(b'+++ ')))
else:
    root = Path(sys.argv[2])
    with (packet/'evidence/codegen.csv').open('w') as f:
        w = csv.writer(f)
        w.writerow(['patch','projection','opcode','static_count'])
        for arm, build in [('B','baseline'),('C','compiler')]:
            lib, = (root/build/'ext').glob('*_wgs_sc6_scales1_sm90a/*.so')
            sass = subprocess.check_output(['cuobjdump','--dump-sass',str(lib)],text=True)
            matching=0
            for body in sass.split('Function : ')[1:]:
                sym=body.splitlines()[0].strip()
                if 'grouped_projectionILb' not in sym: continue
                matching+=1
                instr = re.findall(r'/\*[0-9a-f]+\*/\s+(?:@!?U?P[0-9T]+\s+)?([A-Z][\w.]*)\s',body)
                assert instr
                for op,n in sorted(Counter(instr).items()):
                    w.writerow([arm,'down' if 'ILb1E' in sym else 'gate/up',op,n])
            assert matching==2
