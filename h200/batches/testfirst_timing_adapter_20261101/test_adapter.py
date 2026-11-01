"""Stdlib source/fixture controls; no GPU, native loading, compiler or external calls."""
import ast
import contextlib
import copy
import hashlib
import io
import json
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = ROOT / 'dev/research/problem_owners_2026-10-31/bf16'


def digest(path, algorithm='sha256'):
    return hashlib.new(algorithm, path.read_bytes()).hexdigest()


def dump(source):
    return ast.dump(ast.parse(source), include_attributes=False)


class OperationalIdentity(unittest.TestCase):
    def test_guard_exact_one_literal_delta_and_ast(self):
        old = ROOT / 'h200/batches/testfirst_host_queued_20261031.py'
        self.assertEqual(digest(old, 'md5'), '8a04fe0727caa19d857c405183491f44')
        raw = old.read_text()
        target = (HERE / 'testfirst_host_queued_timing_v1.py').read_text()
        before, after = "('raw-counters','correctness')", "('raw-counters','correctness','timing')"
        self.assertEqual(raw.count(before), 1)
        self.assertEqual(target, raw.replace(before, after))
        self.assertEqual(dump(raw), dump(target.replace(after, before)))

    def test_only_three_known_purposes_admitted(self):
        tree = ast.parse((HERE / 'testfirst_host_queued_timing_v1.py').read_text())
        checks = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)
                  and ast.unparse(n.test).startswith("CFG['purpose']")]
        self.assertEqual(len(checks), 1)
        code = compile(ast.Expression(checks[0].test), '<extracted-purpose-guard>', 'eval')
        for value in ('raw-counters', 'correctness', 'timing'):
            self.assertTrue(eval(code, {'CFG': {'purpose': value}}))
        for value in ('', 'Timing', 'timings', 'benchmark', 'serve', None, 1, []):
            self.assertFalse(eval(code, {'CFG': {'purpose': value}}))

    def test_window_only_guard_path_and_pin_delta_and_ast(self):
        old = ROOT / 'h200/batches/testfirst_window_20261031.py'
        self.assertEqual(digest(old, 'md5'), 'e9ef6570ffd525a8a0ee3fbdce1932a8')
        source = old.read_text()
        actual = (HERE / 'testfirst_window_timing_v1.py').read_text()
        normalized = actual.replace(
            'h200/batches/testfirst_timing_adapter_20261101/testfirst_host_queued_timing_v1.py',
            'h200/batches/testfirst_host_queued_20261031.py').replace(
                '59cd12fcdd471baaa0df4ae087055e21', '8a04fe0727caa19d857c405183491f44')
        self.assertEqual(source, normalized)
        self.assertEqual(dump(source), dump(normalized))
        self.assertEqual(digest(HERE / 'testfirst_host_queued_timing_v1.py', 'md5'), '59cd12fcdd471baaa0df4ae087055e21')

    def test_current13_unchanged(self):
        self.assertEqual(digest(ROOT / 'h200/batches/testfirst_followup2_20261101.json'),
                         'd49075dc787bb8f14f4a6247cb81b3733b472b53cf90dd5b5113e2e3e62073fc')


class ReleaseAndPlan(unittest.TestCase):
    def inventory(self, path):
        lines = path.read_text().splitlines()
        self.assertTrue(lines)
        for line in lines:
            expected, name = line.split(None, 1)
            target = path.parent / name
            if name.startswith(('dev/', 'problems/', 'h200/')) or not target.is_file():
                target = ROOT / name
            self.assertEqual(digest(target), expected, str(target))
        return len(lines)

    def test_release_review_packet_and_staging_all_hashes(self):
        release = BASE / 'graph_timing_release_v1'
        review = BASE / 'graph_timing_grok_review_v1'
        self.assertEqual(digest(release / 'ARTIFACTS.sha256'), '25ab39bbf2b329265b2c8f70ee901d59657620caf245f4aef3c66cff52fc3403')
        self.assertEqual(digest(review / 'REVIEW.md'), '40d708b73cc288427614c959fcff01a05d9f3f4593df0782099ea8b39f52be18')
        self.assertEqual(digest(review / 'ARTIFACTS.sha256'), 'c9f263dc11299563f84f96e76806bb72f0f94b58b813970d8732a936622aea59')
        self.assertEqual(self.inventory(release / 'ARTIFACTS.sha256'), 6)
        self.assertEqual(self.inventory(review / 'ARTIFACTS.sha256'), 12)
        for packet, md5, count in [('I1', '0cfcaa84f717c065bb50b3d6002886bb', 38),
                                   ('I2', '7f42f99562501863d2b99414d6bcd200', 36)]:
            manifest = BASE / f'graph_timing_v1/{packet}/MANIFEST.sha256'
            self.assertEqual(digest(manifest, 'md5'), md5)
            self.assertEqual(self.inventory(manifest), count)
        for name, expected in json.loads((release / 'DEPENDENCIES.json').read_text())['files'].items():
            self.assertEqual(digest(ROOT / name), expected, name)
        staging = json.loads((release / 'STAGING_FILES.json').read_text())
        for packet in ('I1', 'I2'):
            self.assertEqual(len(staging[packet]['files']), staging[packet]['file_count'])
            for name, expected in staging[packet]['files'].items():
                self.assertEqual(digest(ROOT / name), expected, name)

    def test_exact_commands_fresh_outputs_once_claims_and_caps(self):
        commands = json.loads((BASE / 'graph_timing_release_v1/COMMANDS.json').read_text())
        plan = json.loads((HERE / 'pending_plan.json').read_text())
        self.assertEqual(plan['root_independent_review'], 'REQUIRED_PENDING')
        self.assertEqual(len(plan['jobs']), 2)
        self.assertEqual(sum(j['limit_s'] for j in plan['jobs']), plan['sum_hard_caps_s'])
        self.assertEqual(plan['sum_hard_caps_s'], 5040)
        self.assertIsNone(plan['SIMT_compute_peak_flops_per_s'])
        self.assertIsNone(plan['observed_hbm_bytes'])
        for job, packet in zip(plan['jobs'], ('I1', 'I2')):
            self.assertEqual(job['argv'], commands[packet]['argv'])
            self.assertEqual(job['purpose'], 'timing')
            self.assertEqual(job['limit_s'], 2520)
            self.assertEqual(job['out'], job['argv'][job['argv'].index('--output') + 1])
            self.assertFalse((ROOT / job['out']).exists())
            self.assertFalse((BASE / f'graph_timing_v1/{packet}/ONCE.json').exists())
            stage = json.loads((ROOT / job['staging_manifest']['path']).read_text())[packet]['files']
            self.assertEqual({x['path']: x['sha256'] for x in job['sync_files']}, stage)

    def test_actual_intake_records_and_exact_result_sources(self):
        intake = json.loads((HERE / 'sync_intake.json').read_text())
        plan = json.loads((HERE / 'pending_plan.json').read_text())
        self.assertEqual(intake['schema'], 2)
        self.assertIsInstance(intake['files_sha256'], list)
        self.assertEqual(intake['status'], 'SOURCE_PINS_MATCH')
        self.assertEqual(intake['plan_sha256'], digest(HERE / 'pending_plan.json'))
        self.assertEqual(intake['sync_list_sha256'], digest(HERE / 'sync_files.txt'))
        self.assertEqual(intake['mismatches_or_missing'], [])
        records = {r['path']: r['sha256'] for r in intake['files_sha256']}
        self.assertEqual(sorted(records), (HERE / 'sync_files.txt').read_text().splitlines())
        for name, expected in records.items():
            self.assertEqual(digest(ROOT / name), expected, name)
        expected = {r['path'] for j in plan['jobs'] for r in j['sync_files'] if r['path'].startswith('h200/results/')}
        self.assertEqual({x for x in records if x.startswith('h200/results/')}, expected)
        self.assertEqual(sum(x.endswith('.so') for x in records), 2)
        for row in plan['operational_files']:
            self.assertEqual(records[row['path']], row['sha256'])


class IntakeFixtures(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='timing-intake-')
        self.root = Path(self.tmp.name)
        self.script = self.root / 'h200/batches/testfirst_timing_adapter_20261101/build_sync_intake.py'
        self.put(self.script.relative_to(self.root).as_posix(), (HERE / 'build_sync_intake.py').read_text())
        for name in ('h200/remote_dev.sh',
                     'h200/batches/testfirst_timing_adapter_20261101/testfirst_host_queued_timing_v1.py',
                     'h200/batches/testfirst_timing_adapter_20261101/testfirst_window_timing_v1.py'):
            self.put(name, '')
        self.binary = 'h200/results/selected/build/exact.so'
        self.put(self.binary, 'FAKE BINARY BYTES NEVER LOADED')
        self.put('h200/results/selected/build.json', '{}')
        self.put('dev/data.txt', 'sealed')
        self.put('dev/MANIFEST.sha256', digest(self.root / 'dev/data.txt') + '  dev/data.txt\n')
        self.selected = {n: digest(self.root / n) for n in (self.binary, 'h200/results/selected/build.json', 'dev/MANIFEST.sha256', 'dev/data.txt')}
        self.put('dev/STAGING_FILES.json', json.dumps({'I1': {'files': self.selected},
                    'I2': {'files': {'h200/results/UNSELECTED/other.so': '0' * 64}}}))
        self.job = {'label': 'fixture', 'manifest': 'dev/MANIFEST.sha256',
                    'manifest_md5': digest(self.root / 'dev/MANIFEST.sha256', 'md5'), 'argv': ['python3'],
                    'staging_packet': 'I1', 'staging_manifest': {'path': 'dev/STAGING_FILES.json',
                    'sha256': digest(self.root / 'dev/STAGING_FILES.json')},
                    'sync_files': [{'path': p, 'sha256': h} for p, h in self.selected.items()]}

    def tearDown(self):
        self.tmp.cleanup()

    def put(self, name, content):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)

    def intake(self):
        self.put('plan.json', json.dumps({'jobs': [self.job]}))
        args = [str(self.script), '--plan', 'plan.json', '--list-output', 'listing.txt', '--intake-output', 'intake.json']
        with patch('sys.argv', args), contextlib.redirect_stdout(io.StringIO()):
            try:
                runpy.run_path(str(self.script), run_name='__main__')
            except SystemExit as exc:
                rc = exc.code
            else:
                rc = 0
        return rc, json.loads((self.root / 'intake.json').read_text())

    def test_selected_binary_and_smallfiles_positive(self):
        rc, report = self.intake()
        self.assertEqual(rc, 0)
        self.assertEqual(report['status'], 'SOURCE_PINS_MATCH')
        files = {r['path'] for r in report['files_sha256']}
        self.assertIn(self.binary, files)
        self.assertIn('h200/results/selected/build.json', files)
        self.assertNotIn('h200/results/UNSELECTED/other.so', files)

    def test_wrong_binary_hash_blocks_and_returns_nonzero(self):
        self.put(self.binary, 'CORRUPTED FAKE BINARY')
        rc, report = self.intake()
        self.assertEqual(rc, 3)
        self.assertEqual(report['status'], 'SOURCE_INTAKE_BLOCKED')
        self.assertTrue(any(r['path'] == self.binary and not r['matches'] for r in report['mismatches_or_missing']))

    def test_wrong_staging_envelope_hash_blocks(self):
        self.job['staging_manifest']['sha256'] = '0' * 64
        rc, report = self.intake()
        self.assertEqual(rc, 3)
        self.assertEqual(report['status'], 'SOURCE_INTAKE_BLOCKED')

    def test_unselected_explicit_result_rejected(self):
        self.job['sync_files'].append({'path': 'h200/results/UNSELECTED/other.so', 'sha256': '0' * 64})
        with self.assertRaisesRegex(AssertionError, 'differ from selected'):
            self.intake()

    def test_duplicate_explicit_file_rejected(self):
        self.job['sync_files'].append(copy.deepcopy(self.job['sync_files'][0]))
        with self.assertRaisesRegex(AssertionError, 'duplicate sync file'):
            self.intake()

    def test_manifest_cannot_smuggle_unselected_result(self):
        self.put('h200/results/UNSELECTED/other.so', 'not selected')
        self.put('dev/MANIFEST.sha256', digest(self.root / 'h200/results/UNSELECTED/other.so') + '  h200/results/UNSELECTED/other.so\n')
        # Re-pin the fixture's selected manifest, leaving the result file unselected.
        self.selected['dev/MANIFEST.sha256'] = digest(self.root / 'dev/MANIFEST.sha256')
        self.job['sync_files'] = [{'path': p, 'sha256': h} for p, h in self.selected.items()]
        self.put('dev/STAGING_FILES.json', json.dumps({'I1': {'files': self.selected}}))
        self.job['staging_manifest']['sha256'] = digest(self.root / 'dev/STAGING_FILES.json')
        self.job['manifest_md5'] = digest(self.root / 'dev/MANIFEST.sha256', 'md5')
        rc, report = self.intake()
        self.assertEqual(rc, 3)
        self.assertTrue(any(r.get('error') == 'UNSELECTED_RESULT_SOURCE' for r in report['mismatches_or_missing']))

    def test_legacy_schema2_lists_md5_sha_json_and_dependency_closure(self):
        for name in ('dev/research/h200_explore_2026-10-31/xp1_warm_v2/xp1_warm_launcher.py',
                     'problems/decode_layer/stack/stack10r/cand_stack10rnx6w.py',
                     'problems/decode_layer/stack/stack10r/cand_stack10rnx6.py'):
            self.put(name, (ROOT / name).read_text())
        self.put('dev/DEPENDENCIES.json', json.dumps({'files': {'dev/data.txt': digest(self.root / 'dev/data.txt')}}))
        self.put('dev/MANIFEST_legacy.json', json.dumps({'files': {'data.txt': digest(self.root / 'dev/data.txt')}, 'external': {}}))
        self.put('dev/MD5SUMS', ''.join(digest(self.root / name, 'md5') + '  ' + name + '\n' for name in (
            'dev/MANIFEST.sha256', 'dev/MANIFEST_legacy.json', 'dev/DEPENDENCIES.json')))
        self.job = {'label': 'legacy', 'manifest': 'dev/MD5SUMS',
                    'manifest_md5': digest(self.root / 'dev/MD5SUMS', 'md5'), 'argv': ['python3']}
        rc, report = self.intake()
        self.assertEqual(rc, 0)
        self.assertEqual(report['schema'], 2)
        self.assertIsInstance(report['files_sha256'], list)
        self.assertIn('dev/data.txt', {r['path'] for r in report['files_sha256']})
        self.assertTrue(all(set(r) == {'path', 'sha256'} for r in report['files_sha256']))


if __name__ == '__main__':
    unittest.main(verbosity=2)
