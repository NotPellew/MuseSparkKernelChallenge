"""Absolute command-deadline tests: fake services/clocks, plus one real CPU-only subprocess timeout."""
import ast,importlib.util,os,pathlib,shlex,shutil,sys,tempfile,time,types,unittest
from unittest import mock
P=pathlib.Path(__file__).resolve().parents[1]; sys.path[:0]=[str(P/'box/operator'),str(P)]
import bounded,emergency_stop,stop_plan as SP
class Deadline(unittest.TestCase):
 def test_no_spawn_at_or_after_end(self):
  for now in (1800,1801,1900):
   with mock.patch.object(bounded.time,'time',return_value=now),mock.patch.object(bounded.subprocess,'Popen',side_effect=AssertionError('must not spawn')):
    self.assertEqual(bounded.run(['FORBIDDEN'],30,deadline=1800)[0],124)
 def test_clipped_timeout_and_process_group(self):
  proc=mock.Mock(pid=12345); proc.communicate.side_effect=[bounded.subprocess.TimeoutExpired('fake',2), (b'out',b'err')]
  with mock.patch.object(bounded.time,'time',return_value=1798),mock.patch.object(bounded.subprocess,'Popen',return_value=proc) as create,mock.patch.object(bounded.os,'killpg') as kill:
   rc,out,err=bounded.run(['FAKE'],30,deadline=1800)
   self.assertEqual(rc,124); self.assertEqual(proc.communicate.call_args_list[0].kwargs['timeout'],2)
   self.assertTrue(create.call_args.kwargs['start_new_session']); kill.assert_called_once_with(12345,bounded.signal.SIGKILL)
 def test_real_cpu_subprocess_timeout(self):
  start=time.monotonic(); rc,out,err=bounded.run([sys.executable,'-c','import time; print("CPU_SENTINEL",flush=True); time.sleep(10)'],1)
  self.assertEqual(rc,124); self.assertIn(b'CPU_SENTINEL',out); self.assertIn(b'OPERATOR_COMMAND_TIMEOUT',err)
  self.assertLess(time.monotonic()-start,5)
 def emergency(self,at):
  with tempfile.TemporaryDirectory() as td:
   root=pathlib.Path(td); ops=root/'ops'; ops.mkdir(); (root/'h200').mkdir(); (ops/'hold_original').write_bytes(b'exact owner bytes\x00')
   now=[float(at)]; calls=[]
   def run(args,cap,data=None,deadline=None):
    left=deadline-now[0]
    if left<1: return 124,b'',b'budget'
    actual=min(cap,left); calls.append((args,now[0],actual)); now[0]+=actual
    return 124,b'',b'timeout'
   with mock.patch.object(emergency_stop.bounded,'run',side_effect=run):emergency_stop.execute(root,ops,0)
   self.assertEqual((root/'h200/HOLD_START').read_bytes(),b'exact owner bytes\x00')
   self.assertTrue(all(s<1800 and s+t<=1800 for _,s,t in calls)); self.assertLessEqual(now[0],max(at,1800))
   return calls
 def test_emergency_early(self):
  calls=self.emergency(1680); labels=[a[0][-1] for a in calls]; self.assertLess(labels.index('stop'),labels.index('status'))
  self.assertTrue('fuse_fetch.sh' in str(calls[1][0]))
 def test_emergency_late(self):
  for at in (1700,1798,1799,1800,1801): self.emergency(at)
 def cleanup(self,state,at):
  with tempfile.TemporaryDirectory() as td:
   root=pathlib.Path(td); ops=root/'ops'; ops.mkdir(); (root/'h200').mkdir(); (ops/'hold_original').write_bytes(b'owner'); calls=[]; events=[]; now=[float(at)]
   def cmd(label,args,timeout=30):
    calls.append((label,now[0],timeout)); now[0]+=timeout; return 0,b'',b''
   env=dict(armed=True,started=True,remoteop=None,hold=True,root=root,ops=ops,start_epoch=0,fuse='fake',
    SP=types.SimpleNamespace(command_timeout=SP.command_timeout,stop_sequence=lambda *a:(state,1)),
    time=types.SimpleNamespace(time=lambda:now[0],sleep=lambda s:None),event=lambda *a,**kw:events.append(a),mark=lambda *a:None,cmd=cmd,print=lambda *a,**kw:None,shutil=shutil)
   tree=ast.parse((P/'box/operator/session.py').read_text()); fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='cleanup')
   exec(compile(ast.Module(body=[fn],type_ignores=[]),'cleanup','exec'),env); env['cleanup']()
   self.assertTrue(all(s<1800 and s+t<=1800 for _,s,t in calls)); self.assertLessEqual(now[0],max(at,1800))
   self.assertEqual((root/'h200/HOLD_START').read_bytes(),b'owner')
   if state=='UNKNOWN' or at>=1800:self.assertTrue(env['armed'])
 def test_unknown_cleanup_boundary_sweep(self):
  for at in (1795,1799,1799.5,1800,1801): self.cleanup('UNKNOWN',at)
 def test_stopped_cleanup_boundary_sweep(self):
  for at in (1795,1799,1799.5,1800,1801): self.cleanup('STOPPED',at)
 def test_cmd_logging_cannot_launch_date_after_end(self):
  tree=ast.parse((P/'box/operator/session.py').read_text()); funcs=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('budget_end','utc','event','cmd')]
  with tempfile.TemporaryDirectory() as td,mock.patch.object(bounded.time,'time',return_value=1800),mock.patch.object(bounded.subprocess,'Popen',side_effect=AssertionError('no external command after end')):
   env=dict(start_epoch=0,SP=SP,bounded=bounded,ops=pathlib.Path(td),json=__import__('json'),time=types.SimpleNamespace(time=lambda:1800,monotonic=lambda:1800))
   exec(compile(ast.Module(body=funcs,type_ignores=[]),'session','exec'),env)
   self.assertEqual(env['cmd']('fake',['FORBIDDEN'])[0],124)
 def test_all_ka_row_codes_exclude_both_zeros(self):
  tree=ast.parse((P/'qualify_offline.py').read_text()); fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='ka_code'); env={}
  exec(compile(ast.Module(body=[fn],type_ignores=[]),'ka','exec'),env); code=env['ka_code']
  self.assertEqual({code(i) for i in range(8192)},set(range(1,8))|set(range(9,16)))
  self.assertEqual({code(i,5) for i in range(4096)},set(range(1,8))|set(range(9,16)))
if __name__=='__main__':unittest.main(verbosity=2)
