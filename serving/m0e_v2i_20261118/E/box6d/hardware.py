"""Physical rank, fabric, supported clocks and measured busy clocks."""
import collections
from datetime import datetime, timezone
import csv
import json
from pathlib import Path
import re
import sys

from setup import require

def platform(out):
    rows=list(csv.reader((out/'gpus.csv').read_text().splitlines()))
    require(len(rows)==8 and {int(i) for i,_,_ in rows}==set(range(8)) and
            all('H200' in model and int(mem)>130*1024 for _,model,mem in rows),'8 full H200 devices required')
    links={}
    for ln in (out/'topology.txt').read_text().splitlines():
        words=ln.split()
        if words and re.fullmatch(r'GPU[0-7]',words[0]):
            links[int(words[0][3:])]=words[1:9]
    for i in range(8):
        require(len(links[i])==8 and all(x=='X' if j==i else re.fullmatch(r'NV[1-9][0-9]*',x) for j,x in enumerate(links[i])),'full NVLink fabric required')
    supported=[]
    for i in range(8):
        supported.append({(int(m),int(sm)) for m,sm in csv.reader((out/f'steps-{i}.csv').read_text().splitlines())})
    common=set.intersection(*supported)
    mem=max(m for m,_ in common)
    sm=max(s for m,s in common if m==mem and s<=1320)
    return sm,mem

def p4(path,clocks,window):
    busy=collections.defaultdict(list)
    for r in csv.reader(path.read_text().splitlines()):
        require(len(r)==7,('P4 columns',path))
        stamp=datetime.strptime(r[1].strip(),"%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=timezone.utc)
        if not window[0] <= int(stamp.timestamp()*1e9) <= window[1]:
            continue
        i=int(r[0]);util=int(r[5].split()[0])
        if util>0:
            busy[i].append((int(r[2].split()[0]),int(r[3].split()[0]),int(r[4],16),util))
    require(set(busy)==set(range(8)),'P4 missing busy rank')
    for i,rows in busy.items():
        require(len(rows)>=1 and max(r[3] for r in rows)>=50 and
                all((sm,mem)==tuple(clocks) and not bits & 0x6ec for sm,mem,bits,_ in rows),('P4 invalid',path.name,i))
    return {i:len(rows) for i,rows in busy.items()}

if __name__=='__main__':
    print(*platform(Path(sys.argv[1])))
