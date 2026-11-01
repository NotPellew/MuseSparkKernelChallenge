"""Fake subprocess boundary only; no external tool is launched by these tests."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

SOURCE = Path(__file__).resolve().parent / 'testfirst_window_live_append_v1.py'
spec = importlib.util.spec_from_file_location('window', SOURCE)
w = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w)
GUARD = SOURCE.parents[3] / w.GUARD


class Boundary(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='window-test-')
        self.root = Path(self.tmp.name)
        (self.root / 'h200/results').mkdir(parents=True)
        (self.root / 'manifest').write_text('sealed test data')
        seal = hashlib.md5((self.root / 'manifest').read_bytes()).hexdigest()
        self.jobs = [{'label': label, 'limit_s': 60, 'purpose': 'timing',
                      'manifest': 'manifest', 'manifest_md5': seal,
                      'argv': ['ROOT_PINNED_CONTAINER_PYTHON', 'packet.py'],
                      'out': 'h200/results/' + label} for label in ('one', 'two')]
        self.ctx = {'canary_receipt': '/host/canary.json', 'canary_sha256': 'a' * 64,
                    'container_id': 'b' * 64, 'container_python': '/env/bin/python',
                    'cuda_home': '/usr/local/cuda-13.0'}
        self.calls, self.cfg, self.guard_calls = [], {}, []
        self.quote, self.mode, self.status_mode = '0.79', 'normal', 'running'
        self.price_rc, self.fetch_rc = 0, 0
        self.existence_rc = 0
        self.patcher = patch.object(w, 'ROOT', self.root)
        self.patcher.start()
        self.boundary = patch.object(w.subprocess, 'run', side_effect=self.fake)
        self.boundary.start()

    def tearDown(self):
        self.boundary.stop(); self.patcher.stop(); self.tmp.cleanup()

    def fake(self, argv, **kw):
        self.calls.append((argv, kw))
        out, rc = b'', 0
        if argv[0] == w.NEBIUS:
            out = json.dumps({'items': [{'region': 'eu-north1', 'compute_instance':
                              {'platform': 'gpu-h200-sxm'}, 'price': {'value': self.quote}}]}).encode()
            rc = self.price_rc
        elif argv[:3] == ['bash', 'h200/vmctl.sh', 'status']:
            if self.status_mode == 'timeout':
                raise subprocess.TimeoutExpired(argv, 30)
            out = b'state STOPPED' if self.status_mode == 'stopped' else b'state RUNNING'
        elif 'inspect' in argv:
            out = b'false\n'
        elif 'test' in argv and '-d' in argv:
            rc = self.existence_rc
        elif 'tee' in argv:
            self.cfg[argv[-1]] = json.loads(kw['input'])
        elif 'python3' in argv:
            self.guard_calls.append(argv[-1])
            cfg = self.cfg[argv[-1]]
            receipt = {'config_sha256': hashlib.sha256(kw['input']).hexdigest()}
            # Config provenance is the uploaded config bytes, never the guard's bytes.
            receipt['config_sha256'] = hashlib.sha256((json.dumps(cfg, indent=2) + '\n').encode()).hexdigest()
            receipt.update(container_id=self.ctx['container_id'], canary_sha256=self.ctx['canary_sha256'],
                           container_stopped=self.mode != 'unsafe', queue_submission_uncertain=False,
                           queue_state='failed' if self.mode == 'failed' else 'done',
                           inner_client_rc=4 if self.mode == 'failed' else 0, status='INVALID')
            self.receipt = receipt
            kw['stdout'].write(b'guard output and stderr\n')
            if self.mode == 'timeout':
                raise subprocess.TimeoutExpired(argv, kw['timeout'])
            rc = 3 if self.mode in ('failed', 'unsafe') else 0
        elif argv[0] == 'rsync':
            target = Path(argv[-1])
            if str(target).endswith('_host'):
                (target / 'host_receipt.json').write_text(json.dumps(self.receipt))
            else:
                (target / 'packet.json').write_text('{"numeric_status":"FAIL"}')
            rc = self.fetch_rc
        return subprocess.CompletedProcess(argv, rc, out, b'')

    def run_window(self):
        plan, ctx = self.root / 'plan.json', self.root / 'context.json'
        plan.write_text(json.dumps({'jobs': self.jobs}))
        ctx.write_text(json.dumps(self.ctx))
        rc = w.window_run(plan, 'h200/results/fresh', ctx, GUARD)
        report = json.loads((self.root / 'h200/results/fresh/BATCH_DONE.json').read_text())
        self.assertTrue((self.root / 'h200/HOLD_START').exists())
        return rc, report

    def test_success_is_operational_only_and_captures_fetches_once(self):
        rc, report = self.run_window()
        self.assertEqual(rc, 0)
        self.assertEqual(len(self.guard_calls), 2)
        self.assertEqual(len(set(self.guard_calls)), 2)
        self.assertEqual(report['scientific_status'], 'NEEDS_PACKET_RECEIPT_ANALYSIS')
        self.assertEqual(report['rows'][0]['guard_ssh_rc'], 0)
        self.assertEqual(report['rows'][0]['packet_fetch_rc'], 0)
        cfg = next(iter(self.cfg.values()))
        self.assertEqual(cfg['argv'][0], '/env/bin/python')
        self.assertEqual(cfg['env']['CUDA_HOME'], '/usr/local/cuda-13.0')
        self.assertEqual(cfg['purpose'], 'timing')
        self.assertEqual((self.root / 'h200/results/fresh/one.ssh.log').read_bytes(), b'guard output and stderr\n')
        self.assertTrue(any(a[:3] == ['bash', 'h200/vmctl.sh', 'stop'] for a, _ in self.calls))
        self.assertFalse(any('start' in a and 'vmctl.sh' in ' '.join(a) for a, _ in self.calls))

    def test_price_boundary_and_query_failure_stop_before_submission(self):
        self.quote = '2'
        rc, report = self.run_window()
        self.assertEqual(rc, 3)
        self.assertEqual(self.guard_calls, [])
        self.assertEqual(report['rows'][0]['price']['usd_per_gpu_h'], '2')

    def test_price_command_error(self):
        self.price_rc = 1
        rc, _ = self.run_window()
        self.assertEqual(rc, 3)
        self.assertEqual(self.guard_calls, [])

    def test_contained_failure_continues_independent_groups(self):
        self.mode = 'failed'
        rc, report = self.run_window()
        self.assertEqual(rc, 0)
        self.assertEqual(len(self.guard_calls), 2)
        self.assertEqual(report['rows'][0]['host_receipt']['inner_client_rc'], 4)

    def test_unknown_cleanup_aborts_after_recovery(self):
        self.mode = 'unsafe'
        rc, report = self.run_window()
        self.assertEqual(rc, 3)
        self.assertEqual(len(self.guard_calls), 1)
        self.assertEqual(report['rows'][0]['packet_fetch_rc'], 0)

    def test_contained_failure_absent_output_continues(self):
        self.mode, self.existence_rc = 'failed', 1
        rc, report = self.run_window()
        self.assertEqual(rc, 0)
        self.assertEqual(len(self.guard_calls), 2)
        self.assertEqual(report['rows'][0]['packet_fetch_rc'], 'ABSENT_CONFIRMED')

    def test_packet_existence_transport_ambiguity_aborts(self):
        self.mode, self.existence_rc = 'failed', 255
        rc, report = self.run_window()
        self.assertEqual(rc, 3)
        self.assertEqual(len(self.guard_calls), 1)
        self.assertEqual(report['rows'][0]['host_fetch_rc'], 0)

    def test_real_current_plan_paths_and_seals(self):
        root = SOURCE.parents[3]
        plan = json.loads((root / 'h200/batches/testfirst_followup2_fifteen_20261101.json').read_text())
        labels, outputs = set(), set()
        for job in plan['jobs']:
            self.assertIsNotNone(w.re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,23}', job['label']))
            self.assertNotIn(job['label'], labels); labels.add(job['label'])
            self.assertNotIn(job['out'], outputs); outputs.add(job['out'])
            self.assertEqual(w.safe_path(job['out']), job['out'])
            self.assertTrue(job['out'].startswith('h200/results/'))
            self.assertIn(job['purpose'], ('correctness', 'raw-counters', 'timing'))
            self.assertNotIn('bf16_i1', job['out'].lower())
            manifest = root / w.safe_path(job['manifest'])
            self.assertEqual(hashlib.md5(manifest.read_bytes()).hexdigest(), job['manifest_md5'])
            for arg in job['argv']:
                if arg.startswith(('dev/', 'problems/')) and arg.endswith(('.py', '.sh')):
                    self.assertTrue((root / arg).is_file(), arg)
            if 'J1B_RUN_JOB' in job.get('env', {}):
                self.assertTrue((root / job['env']['J1B_RUN_JOB']).is_file())

    def test_timeout_recovers_without_resubmission(self):
        self.mode = 'timeout'
        rc, report = self.run_window()
        self.assertEqual(rc, 3)
        self.assertEqual(len(self.guard_calls), 1)
        self.assertEqual(report['rows'][0]['guard_ssh_rc'], 'TIMEOUT')
        self.assertEqual(report['rows'][0]['host_fetch_rc'], 0)

    def test_status_failure_still_requests_stop(self):
        self.status_mode = 'timeout'
        _, report = self.run_window()
        self.assertEqual(report['vm_status_error'], 'TimeoutExpired')
        self.assertEqual(report['stop_rc'], 0)

    def test_already_stopped_api_skips_stop(self):
        self.status_mode = 'stopped'
        _, report = self.run_window()
        self.assertEqual(report['stop_status'], 'API_ALREADY_STOPPED')
        self.assertFalse(any(a[:3] == ['bash', 'h200/vmctl.sh', 'stop'] for a, _ in self.calls))


if __name__ == '__main__':
    unittest.main(verbosity=2)
