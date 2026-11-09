import importlib.util
import json
import os
import tempfile
from pathlib import Path

P = Path('/home/yannic/Documents/Repos/MuseSparkKernelChallenge/serving/m0e_20261109_v13')
OUT = Path(os.environ['DEV_JOB_ARTIFACTS'])
spec = importlib.util.spec_from_file_location('stop_fixtures', P / 'tests/test_stop_plan.py')
t = importlib.util.module_from_spec(spec)
spec.loader.exec_module(t)
SP = t.SP


class HangingLocal(t.SessionWorld):
    def run(self, args, input=None, capture_output=False, timeout=None, stdout=None, check=False):
        if args[0] == 'systemctl':
            t0 = self.t
            kind = 'fuse_disarm' if 'stop' in args else 'final_timer'
            self.t += timeout
            self.cmds.append((kind, t0, self.t, timeout))
            raise t.Expired(args, timeout)
        return super().run(args, input=input, capture_output=capture_output, timeout=timeout,
                           stdout=stdout, check=check)


with tempfile.TemporaryDirectory() as td:
    w = HangingLocal(SP.CONFIRM_END - 1, fuse_ok=False)
    w.stopped_at = t.S
    ns, ops = t.session_cleanup(Path(td), w, final_verified=False)
    post = [(k, t.rel(a), t.rel(b), cap) for k, a, b, cap in w.cmds if k in ('fuse_disarm', 'final_timer')]
    end = max([t.rel(b) for _, _, b, _ in w.cmds] + [0])
    row = {'entry_rel_s': SP.CONFIRM_END - 1, 'post_watch_commands': post,
           'last_command_end_rel_s': end, 'last_command_end_gpu_min': end / 60,
           'under_90_gpu_min': end <= 5400,
           'final_state': (ops / 'final_vm_state.log').read_text().strip()}
    (OUT / 'post_watch_audit.json').write_text(json.dumps(row, indent=2) + '\n')
    print(json.dumps(row, indent=2))
