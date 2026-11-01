import json, os, pathlib, subprocess, sys
S=pathlib.Path(__file__).resolve().parent
tmp=pathlib.Path(os.environ['TMPDIR'])
script=pathlib.Path('dev/research/kperm3_imad_prof_2026-10-31/v2_4/run_prof_v24.sh')
seal='a029b7796a5e175a917375fa5d2bd08b'
fake=tmp/'entry_fake_python'
fake.write_text('#!'+sys.executable+'\nimport json, os, sys\nprint(json.dumps({"argv":sys.argv[1:],"out":os.environ.get("OUT"),"seal":os.environ.get("KPIP_V2_SEAL"),"reduced":os.environ.get("KPIP_REDUCED")}))\n')
fake.chmod(0o700)
checks=[]
base=dict(os.environ,PY=str(fake),OUT='h200/results/kpip_v24_attempt1')
for key in ('ARMS','LAUNCHES','DEADLINE_S','ARM_TIMEOUT','KPIP_FLUSH_MB','KPIP_REDUCED','KPIP_V24_SEAL'): base.pop(key,None)
for name,changes,rc,text in [('missing seal',{},3,'v24_seal_required'),('wrong seal',{'KPIP_V24_SEAL':'0'*32},3,'v24_seal_mismatch'),('nonreduced',{'KPIP_V24_SEAL':seal,'KPIP_REDUCED':'0'},3,'v24_requires_reduced'),('exact seal fake exec',{'KPIP_V24_SEAL':seal},0,None)]:
 r=subprocess.run(['bash',str(script)],env=dict(base,**changes),capture_output=True,text=True,timeout=10)
 ok=r.returncode==rc
 if text: ok=ok and text in r.stdout
 else:
  payload=json.loads(r.stdout)
  ok=ok and payload=={'argv':['-I','-B','kpip_supervisor.py'],'out':'h200/results/kpip_v24_attempt1','seal':seal,'reduced':'1'}
 checks.append({'name':name,'pass':ok,'rc':r.returncode,'stdout':r.stdout})
 print(('PASS ' if ok else 'FAIL ')+name)
 assert ok,checks[-1]
(S/'entry_guard_results.json').write_text(json.dumps(checks,indent=2)+'\n')
print('ENTRY_GUARD_CPU PASS',len(checks),'checks')
