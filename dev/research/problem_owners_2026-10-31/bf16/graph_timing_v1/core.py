# SPDX-License-Identifier: Apache-2.0
"""Small stdlib contract shared by entry, worker and postprocessor."""
import hashlib
import importlib.util
import itertools
import json
import math
import os
from pathlib import Path
import statistics
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
BASE = HERE.parent


def need(value, reason):
    if not value:
        raise RuntimeError(reason)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, obj):
    path = Path(path)
    with path.open('x') as f:
        json.dump(obj, f, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())


def module(name, path):
    need(name not in sys.modules, 'module_collision:' + name)
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    sys.modules[name] = obj
    spec.loader.exec_module(obj)
    return obj


def contract(packet):
    need(packet in ('I1', 'I2'), 'packet')
    return read(HERE / packet / 'prereg.json')


def verify(packet, expected_md5):
    manifest = HERE / packet / 'MANIFEST.sha256'
    need(hashlib.md5(manifest.read_bytes()).hexdigest() == expected_md5, 'manifest_md5')
    for line in manifest.read_text().splitlines():
        digest, rel = line.split('  ', 1)
        path = ROOT / rel
        need(path.resolve().is_relative_to(ROOT) and sha(path) == digest, 'pin:' + rel)
    return sha(manifest)


def schedule(c):
    jobs = [('warm', -1, 'A')]
    for block, order in enumerate(itertools.permutations(('A', 'B', 'AA'))):
        jobs.extend(('clean', block, arm) for arm in order)
    jobs.extend(('profile', i, arm) for i, arm in enumerate(('A', 'B', 'B', 'A')))
    need(len(jobs) == c['counts']['workers'], 'worker_count')
    return jobs


def mode(arm):
    need(arm in ('A', 'B', 'AA'), 'arm')
    return int(arm == 'B')


def validate_path(c, arm, path):
    need(path['mode'] == mode(arm) and path['m'] == c['m'], 'mode_or_shape')
    need(path['format'] == c['format'] and path['fallback'] is False, 'format_or_fallback')
    need(path['geometry'] == c['geometry'][str(mode(arm))], 'geometry')
    need(path['symbol'] == c['symbols'][str(mode(arm))], 'symbol')


def join(c, job, row, rc):
    stage, block, arm = job
    need(rc == 0 and row['verdict'] == stage.upper() + '_PASS', 'rc_semantic_join')
    need((row['packet'], row['stage'], row['block'], row['arm']) ==
         (c['packet'], stage, block, arm), 'receipt_binding')
    need(row['evidence'] == 'MEASURED_H200', 'nonhardware_receipt')
    need(row['native_sha256'] == c['binary_sha256'], 'receipt_binary')
    need(row['mapping_before'] and row['mapping_after'], 'missing_mapping')
    need(row['checks'] and all(r['ok'] is True for r in row['checks']), 'numeric_gate')
    need([r['phase'] for r in row['checks']] ==
         ['eager', 'poisoned_graph', 'changed_graph', 'final_graph'], 'checker_coverage')
    validate_path(c, arm, row['path'])
    need(row['flush_bytes'] > row['l2_bytes'] > 0, 'cold_l2')
    need(row['sample_count'] == (c['replays'] if stage != 'warm' else 1), 'sample_count')
    if stage == 'clean':
        samples = row['gross_graph_us']
        need(len(samples) == c['replays'] and all(math.isfinite(x) and x > 0 for x in samples), 'gross_samples')


def paired_ci(values):
    """Prospective two-sided 95% Student t interval of paired log ratios; n=6."""
    need(len(values) == 6 and all(x > 0 and math.isfinite(x) for x in values), 'paired_n')
    logs = [math.log(x) for x in values]
    center = statistics.mean(logs)
    half = 2.5705818366147395 * statistics.stdev(logs) / math.sqrt(6)
    return {'estimate': math.exp(center), 'low': math.exp(center-half), 'high': math.exp(center+half),
            'ratios': values, 'method': 'paired log t95, df5, six independent process blocks'}


def clean_summary(c, rows):
    need(len(rows) == 18, 'clean_coverage')
    cells = {(r['block'], r['arm']): r for r in rows}
    need(len(cells) == 18, 'duplicate_clean')
    ab, aa = [], []
    for block in range(6):
        group = [cells[block, arm] for arm in ('A', 'B', 'AA')]
        for key in ('w_sha256', 'x_sha256', 'payload_sha256', 'tables', 'layout'):
            need(len({json.dumps(r[key], sort_keys=True) for r in group}) == 1, 'unmatched:' + key)
        med = [statistics.median(r['gross_graph_us']) for r in group]
        ab.append(med[0]/med[1]); aa.append(med[0]/med[2])
    ab, aa = paired_ci(ab), paired_ci(aa)
    stable = aa['low'] >= 1/1.01 and aa['high'] <= 1.01
    verdict = ('INCONCLUSIVE_AA' if not stable else 'GROSS_GRAPH_GAIN' if ab['low'] > 1.01
               else 'GROSS_GRAPH_REGRESSION' if ab['high'] < 1/1.01 else 'INCONCLUSIVE')
    return {'verdict': verdict, 'ab': ab, 'aa': aa, 'correctness_outcome_rate':
            {arm: {'pass': sum(len(r['checks']) for r in rows if r['arm'] == arm), 'fail': 0}
             for arm in ('A', 'B', 'AA')},
            'scope': 'complete gross single-operation CUDA graph latency; no replay-cost subtraction; no scored/serving claim'}
