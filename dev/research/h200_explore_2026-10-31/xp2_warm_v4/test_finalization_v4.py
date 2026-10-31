"""CPU-only actual CLI old-v3/new-v4 boundary tests; pinned fake payload, no CUDA."""
import json
import os
import signal
import subprocess
import sys
import tempfile
import unittest
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / 'xp2_warm_v3'
sys.path.insert(0, str(OLD))
import test_warm_v3_cpu as T

WRAPPER = '''import os,pathlib,runpy,signal,sys,time
target=str(pathlib.Path(sys.argv.pop(1)).resolve())
mode=os.environ['BOUNDARY']; signum=int(os.environ.get('SIGNUM','15')); fired=False
real=time.monotonic; offset=[0.0]; time.monotonic=lambda: real()+offset[0]
write=pathlib.Path.write_text
def write_hook(p,data,*args,**kwargs):
 global fired
 value=write(p,data,*args,**kwargs)
 if p.name=='launcher_receipt.json' and not fired:
  if mode=='signal_write': fired=True;os.kill(os.getpid(),signum)
  elif mode=='deadline_write': fired=True;offset[0]=1000.0
 return value
pathlib.Path.write_text=write_hook
lines=pathlib.Path(target).read_text().splitlines()
closure_line=next(i for i,l in enumerate(lines,1) if 'w = recheck("final")' in l)
setup_line=next(i for i,l in enumerate(lines,1) if l.strip()=='x1 = load_x1()')
def trace(frame,event,arg):
 global fired
 if event=='line' and frame.f_code.co_filename==target and not fired:
  if mode=='signal_closure' and frame.f_lineno==closure_line:
   fired=True;os.kill(os.getpid(),signum)
  elif mode=='setup_delay' and frame.f_lineno==setup_line:
   fired=True;offset[0]=1000.0
 return trace
sys.settrace(trace)
runpy.run_path(target,run_name='__main__')
'''


class Boundaries(unittest.TestCase):
    def run_case(self, version, mode='control', signum=signal.SIGTERM):
        with tempfile.TemporaryDirectory(prefix='xp2v4_boundary_') as td:
            root = Path(td)
            tree = T.Tree(root)
            if version == 4:
                (tree.v3 / 'xp2_warm_launcher.py').write_bytes((HERE / 'xp2_warm_launcher.py').read_bytes())
            if mode == 'foreign_cells':
                p = tree.v2 / 'xp2_run.py'
                p.write_text(p.read_text() + '''
import json
from pathlib import Path
p=Path(sys.argv[sys.argv.index('--out')+1])/'warm_timing.json'
d=json.loads(p.read_text());d['cells']={'foreign'+str(i):v for i,v in enumerate(d['cells'].values())};p.write_text(json.dumps(d))
''')
            tree.manifest()
            wrapper = root / 'boundary.py'
            wrapper.write_text(WRAPPER)
            out = root / 'out'
            mark = 'XP2V4BOUND' + uuid.uuid4().hex[:12]
            env = {**os.environ, 'FAKE_DIR': str(tree.fakes), 'FAKE_V2': str(tree.v2), 'FAKE_RUN': 'ok', 'FAKE_BUILD': 'ok',
                   'FAKE_MUT': '', 'FAKE_MARK': mark, 'NVSMI_FAIL': '', 'BOUNDARY': mode, 'SIGNUM': str(signum),
                   'CUDA_VISIBLE_DEVICES': '', 'PYTHONDONTWRITEBYTECODE': '1'}
            try:
                result = subprocess.run([sys.executable, '-B', str(wrapper), str(tree.v3 / 'xp2_warm_launcher.py'),
                                         '--seal', tree.seal, '--out', str(out), '--nvidia-smi', str(tree.stub)],
                                        capture_output=True, text=True, timeout=45, env=env, cwd=tree.repo)
                receipt = json.loads((out / 'launcher_receipt.json').read_text())
                self.assertEqual(T.pgrep(mark), [], 'proof descendant survived')
                return result.returncode, receipt, result.stdout + result.stderr
            finally:
                T.kill_mark(mark)

    def test_old_then_new_real_signals_in_final_closure_and_receipt(self):
        for mode in ('signal_closure', 'signal_write'):
            for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
                with self.subTest(mode=mode, signal=sig):
                    old = self.run_case(3, mode, sig)
                    self.assertEqual((old[0], old[1]['verdict']), (0, 'OK'), old[2])
                    new = self.run_case(4, mode, sig)
                    self.assertEqual(new[0], 3, new[2])
                    self.assertIn('INVALID', new[1]['verdict'])
                    self.assertEqual(new[1]['signal_received'], sig)

    def test_old_then_new_delay_during_publication_and_initial_setup(self):
        for mode in ('deadline_write', 'setup_delay'):
            with self.subTest(mode=mode):
                old = self.run_case(3, mode)
                self.assertEqual((old[0], old[1]['verdict']), (0, 'OK'), old[2])
                new = self.run_case(4, mode)
                self.assertEqual(new[0], 3, new[2])
                self.assertTrue(new[1]['deadline_overrun'])

    def test_foreign_cell_keys_rejected_and_valid_cli_controls_pass(self):
        old = self.run_case(3, 'foreign_cells')
        self.assertEqual(old[0], 0, old[2])
        new = self.run_case(4, 'foreign_cells')
        self.assertEqual(new[0], 3, new[2])
        self.assertIn('exactly the 8', new[1]['verdict'])
        for version in (3, 4):
            control = self.run_case(version)
            self.assertEqual((control[0], control[1]['verdict']), (0, 'OK'), control[2])


if __name__ == '__main__':
    unittest.main(verbosity=2)
