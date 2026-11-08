"""CPU-only final audit: syntax, parent immutability, exact weight plan subset, and real operator preparation on a clone."""
import ast,hashlib,json,math,pathlib,shutil,subprocess,sys,tempfile
P=pathlib.Path(__file__).resolve().parents[1]; R=P.parents[1]; parent=R/'serving/m0e_offline_20261108'
expected={'patch.diff':'6afbe2f6bdd6579f4c71f4873abf3877','PREREG.md':'26b66e113e74735980b016483d2db69e','PINS.md5':'dbeceabd9fd5a196aba9934aa6e0a8e2','MD5SUMS':'e60b26c6fce839cc939bf0df36555eb8'}
for name,md5 in expected.items():assert hashlib.md5((parent/name).read_bytes()).hexdigest()==md5
subprocess.run(['md5sum','-c','--quiet','MD5SUMS'],cwd=parent,check=True)
parent2=R/'serving/m0e_offline_20261108_v2'
expected2={'patch.diff':'6afbe2f6bdd6579f4c71f4873abf3877','PREREG.md':'2d62e841565d4555ebc988796274e2dd','PINS.md5':'2464ac37e64260c5d416a37be87b0c86','MD5SUMS':'4597b66e69a0546865079f3a3a51dc39'}
for name,md5 in expected2.items():assert hashlib.md5((parent2/name).read_bytes()).hexdigest()==md5
subprocess.run(['md5sum','-c','--quiet','MD5SUMS'],cwd=parent2,check=True)
for name in ('box/idle_guard.sh','box/operator/bounded.py'):
 assert (P/name).read_bytes()==(parent2/name).read_bytes(), 'retained note code must stay unchanged'
assert (P/'REVIEW_opus_v2.md').read_bytes()==(parent2/'REVIEW_opus.md').read_bytes()
assert hashlib.md5((P/'patch.diff').read_bytes()).hexdigest()==expected['patch.diff']
proof=json.loads((P/'tests/out/device_code_proof.json').read_text()); assert proof['verdict']=='IDENTICAL'
ka=json.loads((P/'tests/out/ka_reference_after.json').read_text())
assert ka['producer_sha256']==hashlib.sha256((P/'qualify_offline.py').read_bytes()).hexdigest()
assert ka['total_zero_tokens']==0 and ka['total_tokens']==288 and ka['passed']==6
assert all(c['pass_'] and all(n==1 for n in c['nonzero_per_token']) for c in ka['cases'])
py=list(P.rglob('*.py')); sh=list(P.rglob('*.sh'))
for f in py:ast.parse(f.read_text(),filename=str(f))
for f in sh:subprocess.run(['bash','-n',str(f)],check=True)
plan=json.loads((P/'manifest/fetch_plan.json').read_text()); old=json.loads((R/'serving/m0e_20261105_v4/manifest/fetch_plan.json').read_text()); byid={i['id']:i for i in old['items']}
assert all(i==byid[i['id']] for i in plan['items'])
assert all(i['end']-i['start']==math.prod(i['shape'])*{'U8':1,'F8_E4M3':1,'BF16':2,'F32':4}[i['dtype']] for i in plan['items'])
assert sum(i['end']-i['start'] for i in plan['items'])==plan['total_bytes']==1811961856
with tempfile.TemporaryDirectory() as td:
 c=pathlib.Path(td)/'repo'; shutil.copytree(P,c/P.relative_to(R))
 for line in (P/'PINS.md5').read_text().splitlines():
  _,name=line.split(None,1); dest=c/name
  if not dest.exists():dest.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(R/name,dest)
 out=c/'h200/results/m0e_ops_fixture'
 subprocess.run([sys.executable,'-B',str(c/P.relative_to(R)/'tools/prepare_operator.py'),str(out)],cwd=c,check=True)
 subprocess.run(['bash','-n',str(out/'check_pins.sh')],check=True)
 subprocess.run(['bash',str(out/'check_pins.sh')],cwd=c,check=True)
 subprocess.run(['sha256sum','-c','--quiet',str(out/'local_sync_sha256.txt')],cwd=c,check=True)
 cfg=json.loads((out/'paths.json').read_text());assert cfg['owner_go'] is False and cfg['numerics_only_confirmed'] is False and cfg['earliest_utc']==''
 for name in ('bounded.py','emergency_stop.py'):
  original=(out/name).read_bytes(); (out/name).write_bytes(original+b'\n# CPU drift\n')
  assert subprocess.run(['bash',str(out/'check_pins.sh')],cwd=c,capture_output=True).returncode!=0
  (out/name).write_bytes(original)
rec=dict(parent_seals='V1 AND V2 UNCHANGED',idle_guard='BYTE-IDENTICAL V2',bounded_note_N2='BYTE-IDENTICAL V2',patch='UNCHANGED',device_proof='IDENTICAL',known_answer_source='FINAL SHA256 MATCH',known_answer_tokens='288/288 NONZERO',python_ast=len(py),shell_syntax=len(sh),preparation='PASS',helper_drift_refused=True,start_disabled_by_default=True,weight_plan='EXACT V4 SUBSET',ranges=len(plan['items']),bytes=plan['total_bytes'],no_gpu=True,no_network=True)
(P/'tests/out/audit_v3_final.json').write_text(json.dumps(rec,indent=2)+'\n');print(json.dumps(rec,indent=2))
