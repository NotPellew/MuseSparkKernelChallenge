"""Execute the real safety/inventory snippets on private files; rsync/ssh are CPU fakes, never network."""
import argparse,ast,hashlib,json,pathlib,shlex,shutil,subprocess,sys,tempfile,time,unittest
ap=argparse.ArgumentParser();ap.add_argument('--packet',type=pathlib.Path,required=True);a,rest=ap.parse_known_args();sys.argv=[sys.argv[0]]+rest
P=a.packet.resolve()
class Transient(unittest.TestCase):
 def exercise(self,final=False,extra=None):
  with tempfile.TemporaryDirectory() as td:
   root=pathlib.Path(td);remote=root/'repo';dest=root/'fetched';dest.mkdir();ops=root/'ops';ops.mkdir()
   rel='h200/results/m0e_20261108T000000Z_ABC123';data=remote/rel;data.mkdir(parents=True)
   (data/'widths.json').write_text('{"rows": []}');(data/'widths.tmp').write_text('partial')
   (data/'fetch').mkdir();(data/'fetch/fetch_state.tmp').write_text('partial')
   if extra:extra(data)
   def retry(label,args,*unused):
    if label.endswith('_safety'):
     script=shlex.split(args[-1])[-1]
     proc=subprocess.run([sys.executable,'-c',script],capture_output=True,timeout=5)
     if proc.returncode:raise RuntimeError('SAFETY_REFUSED')
     return proc.stdout
    if label.endswith('_sha256'):
     # Remove only the privilege wrapper on this private CPU replay; execute the actual find/hash expression.
     proc=subprocess.run(['bash','-c',args[-1].replace('sudo -n ', '')],capture_output=True,check=True,timeout=5)
     return proc.stdout
    target=dest/'raw';target.mkdir(exist_ok=True)
    for f in data.rglob('*'):
     if f.is_file() and f.suffix in {'.json','.jsonl','.txt','.log','.err','.rc','.pid','.exitcode'}:
      out=target/f.relative_to(data);out.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(f,out)
    return b''
   env=dict(re=__import__('re'),dest=dest,remote=str(remote),ssh=['fake-ssh'],ssh_e='fake',ops=ops,retry=retry,
            json=json,shlex=shlex,time=time,Path=pathlib.Path,hashlib=hashlib,shutil=shutil)
   tree=ast.parse((P/'box/operator/session.py').read_text());fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='fetch_result')
   exec(compile(ast.Module(body=[fn],type_ignores=[]),'fetch','exec'),env);env['fetch_result'](rel,'raw',final)
   self.assertFalse(list((dest/'raw').rglob('*.tmp')))
   if final:
    audit=json.loads((ops/'final_fetch_inventory_audit.json').read_text());self.assertEqual(audit['missing'],[]);self.assertEqual(audit['changed'],[])
    self.assertEqual(audit['expected_files'],1)
 def test_incremental_tmp_tolerated(self):self.exercise()
 def test_final_tmp_excluded_from_inventory(self):self.exercise(final=True)
 def test_unexpected_binary_still_refused(self):
  with self.assertRaisesRegex(RuntimeError,'SAFETY_REFUSED'):self.exercise(extra=lambda p:(p/'weights.bin').write_bytes(b'not transferred'))
 def test_symlink_tmp_still_refused(self):
  with self.assertRaisesRegex(RuntimeError,'SAFETY_REFUSED'):self.exercise(extra=lambda p:(p/'unsafe.tmp').symlink_to(p/'widths.json'))
if __name__=='__main__':unittest.main(verbosity=2)
