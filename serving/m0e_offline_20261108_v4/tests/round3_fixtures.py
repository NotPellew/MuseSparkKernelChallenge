"""Opus scorer and restore failure regressions. CPU only; --packet selects untouched v2 or fixed v3."""
import argparse,ast,importlib.util,json,pathlib,shutil,sys,tempfile,types,unittest
from unittest import mock
ap=argparse.ArgumentParser(); ap.add_argument('--packet',type=pathlib.Path,required=True); a,rest=ap.parse_known_args();sys.argv=[sys.argv[0]]+rest
P=a.packet.resolve();sys.path[:0]=[str(P),str(P/'tests'),str(P/'box/operator')]
import summary as S,emergency_stop,stop_plan as SP
from fixtures import records
class Round3(unittest.TestCase):
 def test_every_token_required(self):
  d=records()['decode-ka']
  for row in d['rows']:row['nonzero_elements']=1
  self.assertEqual(S.judge('decode-ka',d),'FAIL')
 def test_incomplete_token_signal_rejected(self):
  d=records()['decode-ka']
  for row in d['rows']:row['nonzero_elements']=row['T']-1
  self.assertEqual(S.judge('decode-ka',d),'FAIL')
 def test_excess_token_signal_rejected(self):
  d=records()['decode-ka']
  for row in d['rows']:row['nonzero_elements']=row['T']+1
  self.assertEqual(S.judge('decode-ka',d),'FAIL')
 def test_exact_token_signal_accepted(self):
  d=records()['decode-ka']
  for row in d['rows']:row['nonzero_elements']=row['T']
  self.assertEqual(S.judge('decode-ka',d),'PASS')
 def test_fuse_restore_failure_still_stops(self):
  with tempfile.TemporaryDirectory() as td:
   root=pathlib.Path(td);ops=root/'ops';ops.mkdir();(root/'h200').mkdir();(ops/'hold_original').write_text('held');calls=[]
   def run(args,*a,**k):calls.append(args);return 0,b'',b''
   with mock.patch.object(emergency_stop.shutil,'copy2',side_effect=PermissionError('injected')),mock.patch.object(emergency_stop.bounded,'run',side_effect=run):
    emergency_stop.execute(root,ops,0)
   labels=[r[-1] for r in calls];self.assertIn('stop',labels);self.assertIn('status',labels)
   self.assertTrue('fuse_fetch.sh' in str(calls[1]));self.assertIn('HOLD_START_RESTORE_FAILED',(ops/'emergency_stop.log').read_text())
 def test_session_restore_failure_still_stops(self):
  for state in ('UNKNOWN','STOPPED'):
   with tempfile.TemporaryDirectory() as td:
    root=pathlib.Path(td);ops=root/'ops';ops.mkdir();(root/'h200').mkdir();(ops/'hold_original').write_text('held');calls=[];events=[];marks=[]
    def stop(*a):calls.append('stop');return state,1
    env=dict(armed=True,started=True,remoteop=None,hold=True,root=root,ops=ops,start_epoch=1,fuse='fake',
      SP=types.SimpleNamespace(command_timeout=SP.command_timeout,stop_sequence=stop),time=types.SimpleNamespace(time=lambda:1,sleep=lambda s:None),
      event=lambda *a,**kw:events.append(a),mark=lambda *a:marks.append(a),cmd=lambda label,*a:(calls.append(label) or (0,b'',b'')),print=lambda *a,**kw:None,
      shutil=types.SimpleNamespace(copy2=mock.Mock(side_effect=PermissionError('injected'))))
    tree=ast.parse((P/'box/operator/session.py').read_text());fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='cleanup')
    exec(compile(ast.Module(body=[fn],type_ignores=[]),'cleanup','exec'),env);env['cleanup']()
    self.assertIn('stop',calls);self.assertTrue(any('HOLD_START_RESTORE_FAILED' in e for e in events));self.assertTrue(env['armed'])
    self.assertFalse(any(m[0]=='CLEANUP_COMPLETE' for m in marks))
if __name__=='__main__':unittest.main(verbosity=2)
