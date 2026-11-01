"""Independent root proof of append-only boundary delta; stdlib, no operations."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import datetime

R=Path(__file__).resolve().parents[3];D=R/'h200/batches/testfirst_live_append_20261101'
checks=[]
def need(x,n):
    if not x:raise AssertionError(n)
    checks.append(n)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
need(sha(D/'ARTIFACTS.sha256')=='07f56ce22599eff46cb8f49d5f6a5558b659d89cec86443717ed3c8e2f201f99','sealed envelope')
for line in (D/'ARTIFACTS.sha256').read_text().splitlines():
    s,n=line.split(maxsplit=1);p=D/n.lstrip('*')
    if not p.is_file():p=R/n.lstrip('*')
    need(sha(p)==s,'payload '+n)
source=(D/'testfirst_window_live_append_v1.py').read_text();tree=ast.parse(source)
original=ast.parse((R/'h200/batches/testfirst_timing_adapter_20261101/testfirst_window_timing_v1.py').read_text())
nodes={n.name:n for n in tree.body if isinstance(n,ast.FunctionDef)}
prior={n.name:n for n in original.body if isinstance(n,ast.FunctionDef)}
for name in prior.keys()-{'window_run'}:
    need(ast.dump(nodes[name])==ast.dump(prior[name]),'unchanged '+name)
old=prior['window_run'];new=nodes['window_run']
ot=next(n for n in old.body if isinstance(n,ast.Try));nt=next(n for n in new.body if isinstance(n,ast.Try))
need(ast.dump(ast.Module(body=ot.finalbody,type_ignores=[]))==ast.dump(ast.Module(body=nt.finalbody,type_ignores=[])),'entire finally unchanged')
ol=next(n for n in ot.body if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='job');nl=next(n for n in nt.body if isinstance(n,ast.While))
need(ast.dump(ast.Module(body=ol.body,type_ignores=[]))==ast.dump(ast.Module(body=nl.body[4:],type_ignores=[])),'job body unchanged')
scope={'json':json,'Path':Path,'need':lambda x,m: (_ for _ in ()).throw(ValueError(m)) if not x else None}
exec(compile(ast.Module(body=[nodes['extend_plan']],type_ignores=[]),'<isolated extend_plan>','exec'),scope)
base={'jobs':[{'label':'a','out':'h200/results/a','manifest':'m','manifest_md5':'x','argv':['true'],'limit_s':90}],'sum_hard_caps_s':90,'guard':'pinned'}
with tempfile.TemporaryDirectory(dir=R/'h200/results/.testfirst_source_tmp') as td:
    p=Path(td)/'append.json'
    def run(candidate,valid,label):
        p.write_text(json.dumps(candidate));ok=True
        try:scope['extend_plan'](base,p)
        except (ValueError,TypeError,KeyError):ok=False
        need(ok==valid,label)
    run(base,True,'exact repeat')
    candidate=copy.deepcopy(base);candidate['jobs'].append({**base['jobs'][0],'label':'b','out':'h200/results/b'})
    run(candidate,True,'append accepted')
    for field,val in [('limit_s',91),('argv',['false']),('label','changed')]:
        bad=copy.deepcopy(candidate);bad['jobs'][0][field]=val;run(bad,False,'reject prefix '+field)
    for label,mut in [('delete',lambda x:x['jobs'].clear()),('reverse',lambda x:x['jobs'].reverse()),('duplicate',lambda x:x['jobs'].__setitem__(1,copy.deepcopy(x['jobs'][0]))),('metadata',lambda x:x.__setitem__('sum_hard_caps_s',180)),('boolcap',lambda x:x['jobs'][1].__setitem__('limit_s',True)),('nan',lambda x:x['jobs'][1].__setitem__('limit_s',float('nan')))]:
        bad=copy.deepcopy(candidate);mut(bad);run(bad,False,'reject '+label)
    p.write_text('{"jobs":[],"jobs":[]}')
    try:scope['extend_plan'](base,p);raise AssertionError('duplicate accepted')
    except ValueError:checks.append('reject duplicate JSON key')
need(not any(isinstance(n,ast.Call) and ast.unparse(n.func).endswith(('sleep','Popen')) for n in ast.walk(nodes['extend_plan'])),'boundary helper no wait/process')
out={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'status':'FOCUSED_ROOT_CLEAR','checks':checks,'count':len(checks),'driver_md5':hashlib.md5((D/'testfirst_window_live_append_v1.py').read_bytes()).hexdigest(),'condition':'Root/operator review and stage exact newly admitted sources BEFORE atomic append publication; immutable metadata; cumulative cap ledger inside remaining fuse; no idle wait; adopt only before window launch.'}
Path(__file__).with_suffix('.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:out[k] for k in ['status','count','driver_md5']}))
