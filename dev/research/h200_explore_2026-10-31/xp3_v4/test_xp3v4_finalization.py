"""CPU-only old-then-new proofs of the two v3 release findings; no CUDA imports."""
import contextlib
import hashlib
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
V3 = HERE.parent / 'xp3_v3'
sys.path[:0] = [str(HERE), str(V3), str(HERE.parent / 'xp3_v2')]
import xp3v3_fixtures as fx
import xp3v3_job as old
import xp3v4_job as new


class Finalization(unittest.TestCase):
    def drive(self, module, terminal, event, sig=signal.SIGTERM):
        with tempfile.TemporaryDirectory(prefix='xp3v4_final_') as td:
            out = Path(td) / 'results'
            holder, writes, clock = {}, [], [0.0]
            saved_write, saved_closure = Path.write_text, module.closure
            seal = hashlib.md5((module.HERE / 'MD5SUMS').read_bytes()).hexdigest()
            prefix = 'XP3V3' if module is old else 'XP3V4'

            def payload(a, att, output):
                holder['attempt'] = att
                clock[0] = 1199.0
                return prefix + ' ' + terminal

            def write(path, data, *args, **kwargs):
                value = saved_write(path, data, *args, **kwargs)
                if path.name == 'final_receipt.json':
                    writes.append(clock[0])
                    if len(writes) == 1:
                        if event == 'signal_write':
                            os.kill(os.getpid(), sig)
                        elif event == 'deadline_write':
                            clock[0] = 1201.0
                return value

            def closure(seal):
                value = saved_closure(seal)
                self.assertTrue(value['ok'], value)
                if event == 'signal_closure':
                    os.kill(os.getpid(), sig)
                return value

            handlers = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}
            stdout = io.StringIO()
            try:
                with mock.patch.object(module, 'run', payload), mock.patch.object(module.time, 'monotonic', lambda: clock[0]), \
                     mock.patch.object(module, 'closure', closure), mock.patch.object(Path, 'write_text', write), \
                     mock.patch.object(sys, 'argv', ['job', '--seal', seal, '--out', str(out)]), contextlib.redirect_stdout(stdout):
                    with self.assertRaises(SystemExit) as ex:
                        module.main()
            finally:
                for s, h in handlers.items():
                    signal.signal(s, h)
            return ex.exception.code, json.loads((out / 'final_receipt.json').read_text()), holder['attempt'].stop_sig, stdout.getvalue()

    def test_real_signals_during_final_closure_and_write(self):
        for terminal in ('VERDICT COMP_EQUIVALENT', 'STOP unsupported'):
            for event in ('signal_closure', 'signal_write'):
                for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
                    with self.subTest(terminal=terminal, event=event, sig=sig):
                        before = self.drive(old, terminal, event, sig)
                        self.assertEqual(before[0], 0)
                        self.assertEqual(before[2], sig)
                        self.assertNotIn('INVALID', before[1]['verdict_line'])
                        after = self.drive(new, terminal, event, sig)
                        self.assertEqual(after[0], 3)
                        self.assertEqual(after[1]['signal_received'], sig)
                        self.assertTrue(after[1]['verdict_line'].startswith('XP3V4 INVALID'))

    def test_deadline_write_still_invalid_and_controls_still_pass(self):
        for module in (old, new):
            for terminal in ('VERDICT COMP_EQUIVALENT', 'STOP unsupported'):
                control = self.drive(module, terminal, 'control')
                self.assertEqual(control[0], 0)
                self.assertFalse(control[1]['deadline_overrun'])
                late = self.drive(module, terminal, 'deadline_write')
                self.assertEqual(late[0], 3)
                self.assertTrue(late[1]['deadline_overrun'])
                self.assertIn('INVALID', late[1]['verdict_line'])


class ExactTemplate(unittest.TestCase):
    def cli(self, version, target):
        script = (V3 / 'xp3v3_nsys_report.py') if version == 3 else (HERE / 'xp3v4_nsys_report.py')
        return subprocess.run([sys.executable, '-B', '-I', str(script), str(target)], capture_output=True, text=True,
                              timeout=45, env={**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONDONTWRITEBYTECODE': '1'})

    def test_actual_reporter_cli_old_accepts_each_wrong_integer_new_rejects(self):
        names = [
            fx.REDUCE_NAME.replace('(int)512', '(int)256', 1),
            fx.REDUCE_NAME.replace('(int)1, at::native::ReduceOp', '(int)2, at::native::ReduceOp', 1),
            fx.REDUCE_NAME.replace('(int)4, (int)4', '(int)1, (int)4', 1),
            fx.REDUCE_NAME.replace('(int)4, (int)4', '(int)4, (int)1', 1),
        ]
        for name in names:
            with self.subTest(name=name), tempfile.TemporaryDirectory(prefix='xp3v4_trace_') as td:
                target = Path(td)
                fx.fab_result(target)
                fx.fab_trace(target, reduce_name=name)
                before = self.cli(3, target)
                self.assertEqual(before.returncode, 0, before.stdout + before.stderr)
                after = self.cli(4, target)
                self.assertEqual(after.returncode, 3, after.stdout + after.stderr)

    def test_cast_and_bare_controls_pass_both_reporter_clis(self):
        for name in (fx.REDUCE_NAME, fx.REDUCE_NAME.replace('(int)', '')):
            with self.subTest(name=name), tempfile.TemporaryDirectory(prefix='xp3v4_control_') as td:
                target = Path(td)
                fx.fab_result(target)
                fx.fab_trace(target, reduce_name=name)
                for version in (3, 4):
                    result = self.cli(version, target)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == '__main__':
    unittest.main(verbosity=2)
