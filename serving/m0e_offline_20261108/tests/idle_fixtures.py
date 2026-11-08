import os,pathlib,subprocess,tempfile,time,unittest,sys
P=pathlib.Path(__file__).resolve().parents[1]
SCRIPT=pathlib.Path(sys.argv.pop(1)) if len(sys.argv)>1 else P/'box/idle_guard.sh'
class Guard(unittest.TestCase):
 def test_pre_owner_write_failure_is_transactional(self):
  with tempfile.TemporaryDirectory() as td:
   root=pathlib.Path(td); f=root/'idle'
   suffix='.m0e3' if 'm0e_20261105_v4' in str(SCRIPT) else '.m0e_offline'
   pathlib.Path(str(f)+suffix+'.guard').symlink_to('/dev/full')
   e=dict(os.environ,IDLE_FLAG=str(f),IDLE_GUARD_GRACE='0',IDLE_GUARD_EVERY='1')
   p=subprocess.run(['bash',str(SCRIPT),'start',td,str(int(time.time())+1)],env=e,capture_output=True,timeout=3)
   self.assertNotEqual(p.returncode,0)
   self.assertFalse(f.exists(),'failed acquisition must not strand idle flag')
   self.assertFalse(pathlib.Path(str(f)+suffix).exists(),'failed acquisition must not strand state')
 def test_expiry_no_operator(self):
  with tempfile.TemporaryDirectory() as td:
   f=pathlib.Path(td)/'idle'; e=dict(os.environ,IDLE_FLAG=str(f),IDLE_GUARD_GRACE='0',IDLE_GUARD_EVERY='1')
   r=subprocess.run(['bash',str(SCRIPT),'start',td,str(int(time.time())+1)],env=e,capture_output=True,timeout=3); self.assertEqual(r.returncode,0)
   time.sleep(2); self.assertFalse(f.exists())
 def test_restore_preexisting(self):
  with tempfile.TemporaryDirectory() as td:
   f=pathlib.Path(td)/'idle'; f.write_bytes(b'prior'); os.utime(f,(1000000000,1000000000))
   e=dict(os.environ,IDLE_FLAG=str(f),IDLE_GUARD_GRACE='0',IDLE_GUARD_EVERY='1')
   subprocess.run(['bash',str(SCRIPT),'start',td,str(int(time.time())+1)],env=e,capture_output=True,check=True,timeout=3)
   time.sleep(2); self.assertEqual(f.read_bytes(),b'prior'); self.assertEqual(f.stat().st_mtime,1000000000)
if __name__=='__main__': unittest.main(verbosity=2)
