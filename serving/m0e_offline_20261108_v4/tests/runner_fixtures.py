"""Run the actual shell runner with CPU fakes. Never invoke a GPU, Docker, network, VM or secrets."""
import importlib.util,json,os,pathlib,shutil,subprocess,sys,tempfile,time,unittest
P=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(P)); from fixtures import records
REAL=sys.executable
STUB=r'''#!/usr/bin/env python3
import json,os,pathlib,subprocess,sys,tempfile
name=pathlib.Path(sys.argv[0]).name; a=sys.argv[1:]; base=pathlib.Path(os.environ['FAKE_ROOT'])
with (base/'calls.jsonl').open('a') as f: f.write(json.dumps([name]+a)+'\n')
if name=='md5sum': sys.exit(0)
if name=='mktemp':
 print(tempfile.mkdtemp(dir=base)); sys.exit(0)
if name=='nvidia-smi':
 if any('query-gpu=name' in x for x in a): print('NVIDIA H200')
 sys.exit(0)
if name=='sudo':
 # test-owned paths only, do not run privileged tools
 sys.exit(0)
if name=='python3':
 if any('hfrange.py' in x or 'watchdog.py' in x for x in a): sys.exit(0)
 os.execv(os.environ['REAL_PYTHON'],[os.environ['REAL_PYTHON']]+a)
if name=='docker':
 if a[0]=='run': print('fake-container'); sys.exit(0)
 if a[0]!='exec': sys.exit(0)
 if any('make_overlay.py' in x for x in a): sys.exit(5 if os.environ['FAKE_MODE']=='overlayfail' else 0)
 idx=next((i for i,x in enumerate(a) if 'qualify_offline.py' in x),None)
 if idx is None: sys.exit(2)
 check=a[idx+1]; out=pathlib.Path(a[a.index('--out')+1]); mode=os.environ['FAKE_MODE']
 if mode=='timeout' and check=='handoffs': sys.exit(124)
 if mode=='warmfail' and check=='warm': sys.exit(3)
 r=json.loads((base/'input.json').read_text())[check]
 if mode=='fail' and check=='widths': r['rows'][0]['zero_nonzero']=1
 (out/(check+'.json')).write_text(json.dumps(r))
 sys.exit(1 if mode=='fail' and check=='widths' else 0)
sys.exit(2)
'''
class Runner(unittest.TestCase):
 def run_case(self,mode):
  with tempfile.TemporaryDirectory() as td:
   root=pathlib.Path(td); clone=root/'repo/serving/m0e_offline_20261108_v4'; shutil.copytree(P,clone); (root/'repo/h200/results').mkdir(parents=True); fake=root/'bin'; fake.mkdir(); op=root/'op'; op.mkdir()
   for n in ('docker','nvidia-smi','md5sum','mktemp','sudo','python3'):
    f=fake/n; f.write_text(STUB.replace('#!/usr/bin/env python3','#!'+REAL,1)); f.chmod(0o755)
   recs=records(); proof=json.loads((P/'tests/out/device_code_proof.json').read_text()); recs['warm']={'builds':[{'family':f,'defines':b['defines'],'name':b['name']} for f,r in proof['builds'].items() for b in r['builds']]}
   (root/'input.json').write_text(json.dumps(recs))
   # Never alter the real idle flag; shortened expiry operates on private CPU files only.
   env=dict(os.environ,FAKE_ROOT=td,FAKE_MODE=mode,REAL_PYTHON=REAL,PATH=str(fake)+':'+os.environ['PATH'],IDLE_FLAG=str(root/'idle'),IDLE_GUARD_EVERY='1',IDLE_GUARD_GRACE='0',PYTHONDONTWRITEBYTECODE='1')
   r=subprocess.run(['bash',str(clone/'box/run_offline.sh'),'--op-dir',str(op),'--hard-end-epoch',str(int(time.time())+20)],env=env,capture_output=True,text=True,timeout=25)
   out=pathlib.Path((op/'results_path').read_text().strip())
   calls=[json.loads(l) for l in (root/'calls.jsonl').read_text().splitlines()]
   self.assertTrue((out/'summary.json').exists(),r.stdout+r.stderr)
   d=json.loads((out/'summary.json').read_text())
   # Explicit release and reap refresher/expiry before deleting owned scratch.
   subprocess.run(['bash',str(P/'box/idle_guard.sh'),'release'],env=env,capture_output=True,timeout=2)
   return r.returncode,d,calls
 def test_setup_failure_still_summarizes(self):
  rc,d,c=self.run_case('overlayfail'); self.assertEqual(rc,5); self.assertEqual(d['verdict'],'INCOMPLETE')
  self.assertFalse(any('warm' in a for a in c))
 def test_success_order(self):
  rc,d,c=self.run_case('ok'); self.assertEqual(rc,0); self.assertEqual(d['verdict'],'PASS')
  checks=[a[a.index('--out')-1] for a in c if a[0]=='docker' and any('qualify_offline.py' in v for v in a)]
  self.assertEqual(checks,['warm','widths','handoffs','decode-ka','global-scale','mutants'])
  for a in c:
   if a[0]=='docker' and len(a)>1 and a[1]=='run': self.assertIn('--pull=never',a); self.assertIn('--network=none',a)
 def test_real_fail_preserved(self):
  rc,d,c=self.run_case('fail'); self.assertEqual(rc,1); self.assertEqual(d['checks']['widths']['verdict'],'FAIL'); self.assertEqual(d['verdict'],'FAIL')
 def test_timeout_stops_container_and_lower_work(self):
  rc,d,c=self.run_case('timeout'); self.assertEqual(rc,3); self.assertEqual(d['checks']['handoffs']['verdict'],'INCOMPLETE')
  self.assertFalse(any('decode-ka' in a for a in c)); self.assertTrue(any(a[0:3]==['docker','rm','-f'] for a in c))
 def test_warm_fail_no_check(self):
  rc,d,c=self.run_case('warmfail'); self.assertEqual(rc,3); self.assertTrue(all(v['verdict']=='INCOMPLETE' for v in d['checks'].values()))
if __name__=='__main__': unittest.main(verbosity=2)
