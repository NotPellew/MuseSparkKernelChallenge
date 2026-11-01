"""Fake-only boundary controls. No VM, SSH, queue, GPU, compiler or model calls."""
import copy
import json
from pathlib import Path
import time
import unittest
from unittest.mock import patch

import test_window as base

w = base.w


class AppendBoundary(unittest.TestCase):
    def setUp(self):
        base.Boundary.setUp(self)
        template = self.jobs[0]
        self.jobs = [dict(copy.deepcopy(template), label=f'job{i:02}',
                          out=f'h200/results/job{i:02}') for i in range(15)]
        self.plan = {'schema': 1, 'guard_md5': w.GUARD_MD5,
                     'properties': {'exclusive': True, 'caps': [60, 60]},
                     'jobs': self.jobs}
        self.append_path = self.root / 'append.json'
        self.snapshot = copy.deepcopy(self.plan)
        self.polls = []
        self.on_guard = lambda count: None
        self.read_plan = w.extend_plan
        self.poll_patch = patch.object(w, 'extend_plan', side_effect=self.poll)
        self.poll_patch.start()
        self.sleep_patch = patch.object(time, 'sleep', side_effect=AssertionError('no idle wait'))
        self.sleep_patch.start()
        self.popen_patch = patch.object(w.subprocess, 'Popen', side_effect=AssertionError('no subprocess'))
        self.popen_patch.start()

    def tearDown(self):
        self.popen_patch.stop()
        self.sleep_patch.stop()
        self.poll_patch.stop()
        base.Boundary.tearDown(self)

    def fake(self, argv, **kw):
        result = base.Boundary.fake(self, argv, **kw)
        if 'python3' in argv:
            self.on_guard(len(self.guard_calls))
        return result

    def poll(self, plan, path):
        self.polls.append((len(self.guard_calls), len(self.calls)))
        return self.read_plan(plan, path)

    def publish(self, snapshot):
        pending = self.append_path.with_suffix('.next')
        pending.write_text(json.dumps(snapshot))
        pending.replace(self.append_path)

    def extra(self, label):
        return dict(copy.deepcopy(self.jobs[0]), label=label, out='h200/results/' + label)

    def run_window(self, enable=True, missing=False):
        path, ctx = self.root / 'plan.json', self.root / 'context.json'
        path.write_text(json.dumps(self.plan))
        ctx.write_text(json.dumps(self.ctx))
        if not missing:
            self.publish(self.snapshot)
        rc = w.window_run(path, 'h200/results/fresh', ctx, base.GUARD,
                          self.append_path if enable else None)
        report = json.loads((self.root / 'h200/results/fresh/BATCH_DONE.json').read_text())
        self.assertTrue((self.root / 'h200/HOLD_START').exists())
        stops = [a for a, _ in self.calls if a[:3] == ['bash', 'h200/vmctl.sh', 'stop']]
        self.assertEqual(len(stops), 1)
        self.assertFalse(any(a[:3] == ['bash', 'h200/vmctl.sh', 'start'] for a, _ in self.calls))
        self.assertEqual(self.plan['jobs'], self.jobs)
        return rc, report

    def test_append_at_boundary_exactly_once_and_repeat_snapshots(self):
        def publish(count):
            if count in (1, 15, 16):
                self.snapshot['jobs'].append(self.extra(f'extra{count}'))
                self.publish(self.snapshot)
        self.on_guard = publish
        rc, report = self.run_window()
        self.assertEqual(rc, 0)
        expected = [j['label'] for j in self.jobs] + ['extra1', 'extra15', 'extra16']
        self.assertEqual([r['label'] for r in report['rows']], expected)
        self.assertEqual(len(self.guard_calls), len(set(self.guard_calls)))
        self.assertEqual([n for n, _ in self.polls], list(range(19)))
        # A poll follows BOTH fetches and prior job receipt validation, never runs inside a job.
        for count, calls in self.polls[1:]:
            previous = self.guard_calls[count - 1].rsplit('/', 1)[-1][:-5]
            expected_target = self.root / 'h200/results/fresh' / (previous + '_packet')
            self.assertEqual(self.calls[calls - 1][0][-1], str(expected_target) + '/')

    def test_no_append_drain_stops_without_idle_or_extra_poll(self):
        rc, report = self.run_window()
        self.assertEqual(rc, 0)
        self.assertEqual(report['operational_status'], 'EXPLICIT_PLAN_EXHAUSTED')
        self.assertEqual(len(self.guard_calls), 15)
        self.assertEqual([n for n, _ in self.polls], list(range(16)))
        self.assertEqual(self.calls[self.polls[-1][1]][0], ['bash', 'h200/vmctl.sh', 'status'])

    def test_disabled_append_matches_original_boundary(self):
        self.snapshot = {'jobs': 'malformed but never read'}
        rc, _ = self.run_window(enable=False)
        self.assertEqual(rc, 0)
        self.assertEqual(self.polls, [])
        self.assertEqual(len(self.guard_calls), 15)

    def test_missing_optional_file_fails_closed(self):
        rc, report = self.run_window(missing=True)
        self.assertEqual(rc, 3)
        self.assertEqual(self.guard_calls, [])
        self.assertIn('FileNotFoundError', report['error'])

    def test_empty_initial_list_drains_immediately(self):
        self.jobs.clear()
        self.snapshot = copy.deepcopy(self.plan)
        rc, report = self.run_window()
        self.assertEqual(rc, 0)
        self.assertEqual(report['rows'], [])
        self.assertEqual(len(self.polls), 1)

    def test_future_accepted_record_cannot_mutate(self):
        self.snapshot['jobs'].append(self.extra('extra'))
        def change(count):
            if count == 1:
                self.snapshot['jobs'][-1]['limit_s'] = 61
                self.publish(self.snapshot)
        self.on_guard = change
        rc, report = self.run_window()
        self.assertEqual(rc, 3)
        self.assertEqual(len(self.guard_calls), 1)
        self.assertIn('accepted prefix/properties', report['error'])

    def test_contained_failure_group_skip_preserved_for_appends(self):
        self.mode = 'failed'
        self.jobs[0]['group'] = 'dependent'
        self.snapshot = copy.deepcopy(self.plan)
        job = self.extra('extra')
        job['group'] = 'dependent'
        self.snapshot['jobs'].append(job)
        rc, report = self.run_window()
        self.assertEqual(rc, 0)
        self.assertEqual(len(self.guard_calls), 15)
        self.assertEqual(report['rows'][-1]['operational_status'], 'SKIPPED_DEPENDENT_GROUP')


def reject_case(kind):
    def test(self):
        def mutate(count):
            if count != 1:
                return
            p = copy.deepcopy(self.snapshot)
            if kind == 'prefix_nested':
                p['jobs'][0]['argv'].append('mutated')
            elif kind == 'unrun_prefix':
                p['jobs'][14]['limit_s'] = 61
            elif kind == 'reorder':
                p['jobs'][1:3] = p['jobs'][1:3][::-1]
            elif kind == 'delete':
                p['jobs'].pop()
            elif kind == 'duplicate_label':
                p['jobs'].append(dict(self.extra('new'), label=self.jobs[3]['label']))
            elif kind == 'duplicate_output':
                p['jobs'].append(dict(self.extra('new'), out=self.jobs[3]['out']))
            elif kind == 'duplicate_new':
                p['jobs'].extend([self.extra('new'), self.extra('new')])
            elif kind == 'top_nested':
                p['properties']['caps'][0] = 61
            elif kind == 'top_type':
                p['properties']['exclusive'] = 1
            elif kind == 'top_added':
                p['new_property'] = True
            elif kind == 'top_removed':
                del p['guard_md5']
            elif kind == 'job_type':
                p['jobs'].append([])
            elif kind == 'job_missing_label':
                job = self.extra('new')
                del job['label']
                p['jobs'].append(job)
            elif kind == 'job_missing_argv':
                job = self.extra('new')
                del job['argv']
                p['jobs'].append(job)
            elif kind == 'job_bool_budget':
                p['jobs'].append(dict(self.extra('new'), limit_s=True))
            elif kind == 'jobs_type':
                p['jobs'] = {}
            elif kind == 'plan_type':
                p = []
            elif kind == 'nonfinite':
                p['jobs'].append(dict(self.extra('new'), limit_s=float('nan')))
            self.publish(p)
            if kind == 'malformed':
                self.append_path.write_text('{')
            elif kind == 'duplicate_json_key':
                self.append_path.write_text('{"jobs":[],"jobs":' + json.dumps(p['jobs']) + '}')
            elif kind == 'removed_file':
                self.append_path.unlink()
        self.on_guard = mutate
        rc, report = self.run_window()
        self.assertEqual(rc, 3)
        self.assertEqual(len(self.guard_calls), 1)
        self.assertEqual(report['operational_status'], 'ABORTED_RECOVERY_REQUIRED')
        self.assertEqual(report['rows'][0]['host_fetch_rc'], 0)
        self.assertEqual(report['rows'][0]['packet_fetch_rc'], 0)
    return test


for case in ('prefix_nested', 'unrun_prefix', 'reorder', 'delete', 'duplicate_label',
             'duplicate_output', 'duplicate_new', 'top_nested', 'top_type', 'top_added',
             'top_removed', 'job_type', 'job_missing_label', 'job_missing_argv',
             'job_bool_budget', 'jobs_type', 'plan_type',
             'nonfinite', 'malformed', 'duplicate_json_key', 'removed_file'):
    setattr(AppendBoundary, 'test_reject_' + case, reject_case(case))
