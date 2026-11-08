"""Execute extracted cleanup with fake cloud/ssh/clock; all file changes are temporary and CPU-only."""
import ast,pathlib,sys,tempfile,types,unittest
P=pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0,str(P/'box/operator')); import stop_plan as SP
class Operator(unittest.TestCase):
 def cleanup_case(self,fetch_fails=False,state='STOPPED'):
  with tempfile.TemporaryDirectory() as td:
   root=pathlib.Path(td); (root/'h200').mkdir(); ops=root/'ops'; ops.mkdir(); (ops/'hold_original').write_bytes(b'owner\noriginal\x00')
   calls=[]
   def fetch(final):
    calls.append('fetch')
    if fetch_fails: raise RuntimeError('injected transport failure')
   def stop_sequence(*a): calls.append('stop'); return state,1
   env=dict(ssh=['fake-ssh'],remote='/fake',armed=True,started=True,remoteop='remote',hold=True,root=root,ops=ops,final_verified=False,newresult='result',start_epoch=1,fuse='fake',
     SP=types.SimpleNamespace(release_timeout=lambda *a:1,stop_sequence=stop_sequence,command_timeout=SP.command_timeout),time=types.SimpleNamespace(time=lambda:1,sleep=lambda s:None),
     fetch_all=fetch,cleanup_remote_operator=lambda:calls.append('remote-clean'),event=lambda *a,**k:calls.append('event'),
     mark=lambda *a:None,cmd=lambda label,*a:(calls.append(label) or (0,b'',b'')),cloud=lambda *a:state,print=lambda *a,**k:None)
   import shutil; env['shutil']=shutil; import shlex; env['shlex']=shlex
   tree=ast.parse((P/'box/operator/session.py').read_text()); fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='cleanup')
   exec(compile(ast.Module(body=[fn],type_ignores=[]),'session.py','exec'),env); env['cleanup']()
   self.assertEqual((root/'h200/HOLD_START').read_bytes(),b'owner\noriginal\x00')
   self.assertLess(calls.index('fetch'),calls.index('stop')); self.assertLess(calls.index('release_idle_flag'),calls.index('stop'))
   return calls
 def test_normal_fetch_before_stop(self): self.assertIn('fuse_disarm',self.cleanup_case())
 def test_failed_fetch_still_before_stop(self): self.assertIn('stop',self.cleanup_case(True))
 def test_unknown_keeps_fuse(self): self.assertNotIn('fuse_disarm',self.cleanup_case(state='UNKNOWN'))
 def test_fake_absolute_stop_bound(self):
  for start in (1500,1675,1800,1900):
   now=[float(start)]; calls=[]
   def stop(k,t): calls.append((now[0],t)); now[0]+=t; return 124
   def status(k,t): now[0]+=t; return 'UNKNOWN'
   st,n=SP.stop_sequence(0,lambda:now[0],lambda s:now.__setitem__(0,now[0]+s),stop,status,lambda *a,**k:None)
   self.assertLessEqual(n,2); self.assertTrue(all(s+t<=1675 for s,t in calls)); self.assertLessEqual(now[0],max(start,1800)); self.assertNotEqual(st,'STOPPED')
 def test_release_reserve(self):
  self.assertEqual(SP.release_timeout(100,1590),10); self.assertEqual(SP.release_timeout(100,1600),0)
  self.assertEqual(SP.retry_end(100,0,1575,'fetch',20),5)
 def test_arm_and_single_start_launch(self):
  s=(P/'box/operator/session.py').read_text()
  self.assertLess(s.index("must('fuse_readback'"),s.index("must('start'"))
  self.assertEqual(s.count("must('start'"),1); self.assertEqual(s.count("cmd('launch_once'"),1)
  self.assertIn("timeout 15 bash",s)
  self.assertIn('numerics_only_confirmed',s)
if __name__=='__main__': unittest.main(verbosity=2)
