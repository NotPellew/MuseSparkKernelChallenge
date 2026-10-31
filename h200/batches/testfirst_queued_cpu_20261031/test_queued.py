"""Execute the actual guard with fake process/time/host boundaries; no actual ops."""
import builtins
import ast
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import unittest

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent/'testfirst_host_queued_20261031.py'
DIRECT = HERE.parent/'testfirst_host_packet_20261031.py'
CID = 'a'*64
IMAGE = 'sha256:'+'b'*64
LABEL = 'testfirst-cpu'
QID = '0042-'+LABEL
LOG = b'===== actual stock job\nPASS text is not acceptance\nall output\x00\n'


class Boundary:
    def __init__(self, root, **options):
        self.root = root
        self.options = options
        self.now = 10000.0
        self.calls = []
        self.unexpected = []
        self.enqueues = 0
        self.sleeps = 0
        self.running = True
        self.lock = None
        self.jobs = root/'state/jobs'
        self.jobs.mkdir(parents=True)
        self.repo = root/'repo'
        self.repo.mkdir()
        (self.repo/'manifest').write_bytes(b'fixture source identity\n')
        (root/'comm').write_text('systemd\n')
        canary = dict(status='PASS', survivors=[], exec_client_dead_while_container_children_live=True,
                      absolute_timer_target_us=123, absolute_timer_actual_us=123,
                      unrelated_control_survives=True, main_container=dict(id=CID, image=IMAGE))
        canary.update(options.get('canary', {}))
        (root/'canary.json').write_text(json.dumps(canary))
        self.cfg = dict(repo=str(self.repo), host_receipt_dir=str(root/'receipt'), limit_s=30,
                        purpose='correctness', argv=['python3','packet.py','argument with spaces'],
                        out='h200/results/fresh', label=LABEL, manifest='manifest',
                        manifest_md5=hashlib.md5((self.repo/'manifest').read_bytes()).hexdigest(),
                        canary_receipt=str(root/'canary.json'),
                        canary_sha256=hashlib.sha256((root/'canary.json').read_bytes()).hexdigest(),
                        env={'PACKET_VALUE':'literal value'})
        self.cfg.update(options.get('cfg', {}))
        self.config = root/'config.json'
        self.config.write_text(json.dumps(self.cfg))
        if options.get('pending'):
            d = self.jobs/'0001-other'
            d.mkdir()
            (d/'state').write_text(options['pending'])

    def path(self, value):
        s = str(value)
        if s == '/proc/1/comm':
            return self.root/'comm'
        prefix = '/home/okc/okc_dev'
        if s == prefix or s.startswith(prefix+'/'):
            return self.root/'state'/s[len(prefix):].lstrip('/')
        return Path(value)

    def open(self, value, *args, **kwargs):
        f = builtins.open(self.path(value), *args, **kwargs)
        if str(value) == '/home/okc/okc_dev/run.lock':
            self.lock = f
        return f

    def sleep(self, duration):
        assert 0 < duration <= .25
        self.now += duration
        self.sleeps += 1
        d = self.jobs/QID
        if self.options.get('hang'):
            (d/'state').write_text(self.options['hang'])
        elif self.sleeps == 1:
            (d/'state').write_text('running')
        else:
            (d/'rc').write_text(self.options.get('rc', '0')+'\n')
            (d/'state').write_text(self.options.get('state', 'done')+'\n')

    def copy(self, src, dst):
        assert src == self.jobs/QID/'log'
        assert dst == self.root/'receipt/packet.log'
        if self.options.get('missing_log'):
            raise FileNotFoundError('fake missing actual job log')
        shutil.copyfile(src, dst)
        self.now += self.options.get('copy_delay', 0)

    def run(self, argv, **kwargs):
        self.calls.append(argv)
        assert kwargs['timeout'] > 0
        assert kwargs['capture_output'] and kwargs['text']
        assert 'DOCKER_HOST' not in kwargs['env'] and 'DOCKER_CONTEXT' not in kwargs['env']
        out, rc = '', 0
        if argv == ['docker','context','inspect']:
            out = json.dumps([{'Endpoints':{'docker':{'Host':'unix:///var/run/docker.sock'}}}])
        elif argv[:2] == ['docker','inspect'] and argv[2] in ('okc_dev',CID):
            out = json.dumps([dict(Id=CID, Image=IMAGE, State={'Running': self.running},
                                   Config={'Cmd':['sleep','infinity']}, HostConfig={'PidMode':''})])
        elif argv == ['docker','top',CID,'-eo','pid']:
            out = 'PID\n101\n'
        elif argv == ['docker','kill',CID]:
            self.running = self.options.get('survive_cleanup', False)
        elif argv[0] == 'systemd-run':
            assert argv[-3:] == ['/usr/bin/docker','kill',CID]
            self.expiry_us = int(next(x for x in argv if x.startswith('--on-boot=')).split('=')[1][:-2])
        elif argv[:2] == ['busctl','call']:
            out = 'o "/org/fake/timer"\n'
        elif argv[:2] == ['busctl','get-property']:
            out = 't '+str(self.expiry_us + self.options.get('timer_mismatch',0))+'\n'
        elif argv[:2] == ['systemctl','show']:
            out = 'ExecStart=/usr/bin/docker kill '+CID+'\nTimeoutStartUSec=8s\n'
        elif argv[:2] == ['systemctl','stop']:
            pass
        elif argv[:1] == ['sudo']:
            prefix = ['sudo','-n','-u','okc','-H','env','-u','OKC_DEV_STATE','-u','OKC_DEV_NAME',
                      'OKC_DEV_LOCAL=1','bash',str(self.repo/'h200/remote_dev.sh')]
            assert argv[:len(prefix)] == prefix, argv
            tail = argv[len(prefix):]
            if tail[0] == 'queue':
                assert self.lock is not None and self.lock.closed, 'run.lock still held at enqueue'
                assert self.expiry_us == int((10000+self.cfg['limit_s']-15)*1000000)
                assert self.now < self.expiry_us/1000000
                assert tail[1:5] == ['--label',self.cfg['label'],'--timeout',str(self.cfg['limit_s'])]
                assert tail[tail.index('--')+1:] == self.cfg['argv']
                envs = [tail[i+1] for i,x in enumerate(tail) if x == '--env']
                assert 'OKC_OUTER_CONTROL_READY=1' in envs
                assert 'OKC_OUTER_DEADLINE_MONOTONIC='+str(self.expiry_us/1000000) in envs
                self.enqueues += 1
                assert self.enqueues == 1
                d = self.jobs/QID
                d.mkdir()
                (d/'state').write_text('queued')
                (d/'log').write_bytes(LOG)
                if self.options.get('ambiguous'):
                    (self.jobs/(QID+'-extra')).mkdir()
                if self.options.get('escape'):
                    shutil.rmtree(d)
                    outside = self.root/'outside'
                    outside.mkdir()
                    d.symlink_to(outside, target_is_directory=True)
                if self.options.get('submit_timeout'):
                    self.now += kwargs['timeout']
                    raise subprocess.TimeoutExpired(argv, kwargs['timeout'],
                        output=(QID+'\n').encode() if self.options.get('known_timeout') else None)
                out = self.options.get('stdout', QID+'\n')
                rc = self.options.get('submit_rc', 0)
            elif tail == ['cancel',QID,'--force']:
                pass
            else:
                self.unexpected.append(argv)
                raise AssertionError('unexpected stock queue invocation')
        else:
            self.unexpected.append(argv)
            raise AssertionError('unexpected process boundary: '+repr(argv))
        return subprocess.CompletedProcess(argv, rc, out, '')

    def execute(self):
        real_import = builtins.__import__
        replacements = dict(time=SimpleNamespace(monotonic=lambda:self.now,sleep=self.sleep),
            pathlib=SimpleNamespace(Path=self.path),
            os=SimpleNamespace(environ=dict(os.environ,DOCKER_HOST='ignored',DOCKER_CONTEXT='ignored'),
                               geteuid=lambda:0,getpid=lambda:12345),
            fcntl=SimpleNamespace(LOCK_EX=2,LOCK_NB=4,flock=lambda f,flags:None),
            subprocess=SimpleNamespace(run=self.run,TimeoutExpired=subprocess.TimeoutExpired),
            sys=SimpleNamespace(argv=[str(SOURCE),str(self.config)],exit=lambda rc:(_ for _ in ()).throw(SystemExit(rc))),
            shutil=SimpleNamespace(which=lambda name:'/usr/bin/'+name,copyfile=self.copy))
        def fake_import(name, *args, **kwargs):
            return replacements[name] if name in replacements else real_import(name,*args,**kwargs)
        bs = dict(vars(builtins), __import__=fake_import, open=self.open)
        try:
            exec(compile(SOURCE.read_text(),str(SOURCE),'exec'),{'__builtins__':bs,'print':lambda *a,**k:None})
        except SystemExit as e:
            self.exit_rc = e.code
        assert not self.unexpected, self.unexpected
        self.receipt = json.loads((self.root/'receipt/host_receipt.json').read_text())
        return self


class QueuedGuardTests(unittest.TestCase):
    def case(self, **options):
        temp = tempfile.TemporaryDirectory(prefix='queued-cpu-')
        self.addCleanup(temp.cleanup)
        return Boundary(Path(temp.name), **options).execute()

    def invalid(self, b, *, killed=True):
        self.assertEqual(b.exit_rc, 3)
        self.assertEqual(b.receipt['status'], 'INVALID')
        self.assertLessEqual(b.enqueues, 1)
        self.assertEqual(['docker','kill',CID] in b.calls, killed)
        self.assertFalse(any(cmd[:2] == ['docker','exec'] for cmd in b.calls))

    def test_real_queue_command_lock_release_timer_order_metadata_and_full_log(self):
        b = self.case(cfg={'limit_s':1800})
        self.assertEqual(b.exit_rc, 0)
        self.assertEqual(b.receipt['queue_id'], QID)
        self.assertEqual(b.receipt['queue_state'], 'done')
        self.assertEqual(b.receipt['inner_client_rc'], 0)
        self.assertTrue(b.receipt['container_stopped'])
        self.assertEqual(b.sleeps, 2)  # actual queued -> running -> terminal state reads
        self.assertEqual((b.root/'receipt/packet.log').read_bytes(), LOG)
        self.assertEqual(b.receipt['config_sha256'],hashlib.sha256(b.config.read_bytes()).hexdigest())
        self.assertGreaterEqual(b.expiry_us/1000000-10000,1500)

    def test_terminal_rc_mapping_not_submit_rc_or_log_positive(self):
        for state, rc in [('failed','4'),('failed','124'),('cancelled','130'),('failed','0'),('done','3'),('cancelled','0')]:
            with self.subTest(state=state, rc=rc):
                b = self.case(state=state, rc=rc)
                self.invalid(b)
                self.assertEqual(b.receipt['inner_client_rc'],int(rc))
                self.assertEqual((b.root/'receipt/packet.log').read_bytes(), LOG)

    def test_invalid_terminal_state_or_rc(self):
        for opts in [dict(state='unknown'),dict(rc=''),dict(rc='-1'),dict(rc='256'),dict(rc='0\nPASS')]:
            with self.subTest(opts=opts):self.invalid(self.case(**opts))

    def test_queued_and_running_deadline_cancel_only_exact_job(self):
        for state in ['queued','running']:
            with self.subTest(state=state):
                b = self.case(hang=state)
                self.invalid(b)
                self.assertIn('absolute workload cutoff',b.receipt['error'])
                self.assertTrue(any(cmd[-3:] == ['cancel',QID,'--force'] for cmd in b.calls))
                self.assertLess(b.receipt['elapsed_s'],b.cfg['limit_s'])

    def test_submit_timeout_may_have_enqueued_never_resubmits(self):
        for known in [False,True]:
            with self.subTest(known=known):
                b = self.case(submit_timeout=True,known_timeout=known)
                self.invalid(b)
                self.assertEqual(b.enqueues,1)
                self.assertTrue((b.jobs/QID/'state').exists())
                self.assertTrue(b.receipt['queue_submission_uncertain'])
                self.assertEqual(any(cmd[-3:] == ['cancel',QID,'--force'] for cmd in b.calls),known)

    def test_failed_submit_with_exact_id_is_invalid_and_cancelled(self):
        b = self.case(submit_rc=1)
        self.invalid(b)
        self.assertTrue(b.receipt['queue_submission_uncertain'])
        self.assertEqual(b.receipt['queue_submit_rc'],1)
        self.assertTrue(any(cmd[-3:] == ['cancel',QID,'--force'] for cmd in b.calls))

    def test_exact_stdout_and_path_validation(self):
        for output in ['0042',QID+'\nother\n',' '+QID+'\n',QID+'\n\n','../'+QID+'\n',
                       '0042-wrong\n','0000-'+LABEL+'\n','10042-'+LABEL+'\n']:
            with self.subTest(output=output):
                b = self.case(stdout=output)
                self.invalid(b)
                self.assertNotIn('queue_id',b.receipt)
        for opts in [dict(ambiguous=True),dict(escape=True)]:
            with self.subTest(opts=opts):self.invalid(self.case(**opts))

    def test_label_and_line_serialization_reject_before_enqueue(self):
        for cfg in [dict(label='a'*25),dict(label='../bad'),dict(label='-bad'),
                    dict(argv=['python3','a\nb']),dict(env={'VALUE':'a\nb'})]:
            with self.subTest(cfg=cfg):
                b = self.case(cfg=cfg)
                self.invalid(b,killed='env' in cfg)
                self.assertEqual(b.enqueues,0)

    def test_conflicting_outer_metadata_refused_after_timer_before_queue(self):
        for env in [{'OKC_OUTER_CONTROL_READY':'0'},{'OKC_OUTER_DEADLINE_MONOTONIC':'999999'}]:
            with self.subTest(env=env):
                b = self.case(cfg={'env':env})
                self.invalid(b)
                self.assertEqual(b.enqueues,0)
                self.assertTrue(any(cmd[0] == 'systemd-run' for cmd in b.calls))
        b = self.case(cfg={'env':{'OKC_OUTER_CONTROL_READY':'1','OKC_OUTER_DEADLINE_MONOTONIC':'10015.0'}})
        self.assertEqual(b.exit_rc,0)

    def test_metadata_satisfies_actual_x2_entry_check_and_late_entry_is_rejected(self):
        b = self.case(cfg={'limit_s':1800})
        x2 = HERE.parents[2]/'problems/decode_layer/porttax/x2_correctness_v2/gsrun_correctness.py'
        node = next(n for n in ast.parse(x2.read_text()).body
                    if isinstance(n,ast.FunctionDef) and n.name == 'root_control_deadline')
        ns = {'math':math}
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(x2),'exec'),ns)
        env = {'OKC_OUTER_CONTROL_READY':'1','OKC_OUTER_DEADLINE_MONOTONIC':str(b.expiry_us/1000000)}
        self.assertEqual(ns['root_control_deadline'](10000.5,1500,env),b.expiry_us/1000000)
        with self.assertRaises(ValueError):
            ns['root_control_deadline'](b.expiry_us/1000000-1499,1500,env)

    def test_timer_mismatch_and_preserved_canary_and_pending_gates(self):
        self.invalid(self.case(timer_mismatch=1))
        for opts in [dict(canary={'status':'INVALID'}),dict(pending='queued'),dict(pending='running')]:
            with self.subTest(opts=opts):
                b = self.case(**opts)
                self.invalid(b,killed=False)
                self.assertEqual(b.enqueues,0)

    def test_success_requires_log_stopped_container_and_complete_elapsed_below_cap(self):
        for opts in [dict(missing_log=True),dict(survive_cleanup=True),dict(copy_delay=30)]:
            with self.subTest(opts=opts):self.invalid(self.case(**opts))

    def test_operational_ceiling_does_not_allocate_7200_to_shorter_jobs(self):
        for cap in [900,960,1800,2460,3660,7200]:
            with self.subTest(cap=cap):
                b = self.case(cfg={'limit_s':cap})
                self.assertEqual(b.exit_rc,0)
                self.assertEqual(b.receipt['budget_s'],cap)
                self.assertEqual(b.expiry_us,int((10000+cap-15)*1000000))

    def test_cleared_direct_guard_immutable(self):
        self.assertEqual(hashlib.sha256(DIRECT.read_bytes()).hexdigest(),
                         '3780da5ef095c70e02b2a38055f24f4085e213743704eb8395c6ec93ab5b16e7')


if __name__ == '__main__':
    unittest.main(verbosity=2)
