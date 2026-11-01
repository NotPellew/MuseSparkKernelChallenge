# SPDX-License-Identifier: Apache-2.0
"""Judge-Python receipt and sqlite3.Row probe. Stdlib only. No torch, numpy, or native loads."""
import datetime
import importlib.util
import inspect
import json
import os
import sqlite3
import subprocess
import sys
import traceback
from pathlib import Path

REVIEW = Path(__file__).resolve().parents[1]
BF16 = REVIEW.parent
TARGET = BF16 / 'graph_timing_v1'
REPO = BF16.parents[3]
PREP = BF16 / 'prepared_v2'
OUT = REVIEW / 'probes' / 'py312_receipt_result.json'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def sha256(path):
    import hashlib
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def rel(path):
    return str(Path(path).resolve().relative_to(REPO))


def walk_types(obj, prefix=''):
    found = []
    if isinstance(obj, tuple):
        found.append(prefix or '<root>')
    if isinstance(obj, dict):
        for key, value in obj.items():
            found.extend(walk_types(value, prefix + '.' + str(key)))
    elif isinstance(obj, (list, tuple)):
        for i, value in enumerate(obj):
            found.extend(walk_types(value, prefix + f'[{i}]'))
    return found


def json_try(obj):
    try:
        text = json.dumps(obj, sort_keys=True, allow_nan=False)
    except TypeError as exc:
        return {'ok': False, 'error_type': 'TypeError', 'error': str(exc)}
    return {'ok': True, 'text': text[:500]}


def main():
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    sys.path.insert(0, str(TARGET))
    sys.path.insert(0, str(PREP))
    started = datetime.datetime.now(datetime.timezone.utc).isoformat()
    report = {
        'started_utc': started,
        'executable': sys.executable,
        'version': sys.version,
        'torch_imported': False,
        'numpy_imported': False,
        'native_loads': 0,
        'compiler_calls': 0,
        'gpu_calls': 0,
    }
    target_mtimes = {rel(p): p.stat().st_mtime_ns for p in TARGET.rglob('*') if p.is_file()}
    manifests_before = {packet: sha256(TARGET / packet / 'MANIFEST.sha256') for packet in ('I1', 'I2')}

    encoder = inspect.getsource(json.encoder._make_iterencode)
    report['json_encoder_mentions_tuple'] = 'tuple' in encoder
    report['json_encoder_list_tuple_test'] = next(
        (line.strip() for line in encoder.splitlines() if 'tuple' in line and 'list' in line), None)
    bare = json_try({'t': (1, 2)})
    report['bare_tuple_dumps'] = bare

    core = load('graph_timing_core_312', TARGET / 'core.py')
    plan = load('graph_timing_plan_312', PREP / 'plan.py')
    bundle = plan.source_bundle()

    class Backend:
        def source_bundle_sha256(self):
            return bundle

        def meta(self, tensor):
            return tensor

        def clone_weight(self, tensor):
            return plan.TensorInfo(tensor.shape, tensor.strides, tensor.dtype, tensor.device, 4096)

        def context(self):
            return (111, 0, 222)

        def empty_output(self, m, n):
            return plan.TensorInfo((m, n), (n, 1), 'bf16', 'cuda:0', 0x2000000 + (m - 1) * 0x200000)

        def inspect(self, mode, m):
            desc = dict(plan.target(mode, m))
            desc.update(kernel_pointer=0x7F000010, binary_version=90, ptx_version=87,
                        num_regs=32, local_bytes=0, cuda_context=222)
            return desc

        def finish_prepare(self):
            return None

    weight = plan.TensorInfo((8192, 1024), (1024, 1), 'bf16', 'cuda:0', 2)
    x = plan.TensorInfo((1, 1024), (1024, 1), 'bf16', 'cuda:0', 0x80000000)
    data = {'x': x, 'config': {'layer': 'o', 'm': 1, 'n': 8192, 'k': 1024}}
    state = plan.prepare_o(Backend(), weight, 'A0')
    raw = plan.require_primary(data, state)
    path = dict(raw, geometry={k: list(v) if isinstance(v, tuple) else v for k, v in raw['geometry'].items()})
    desc = dict(state.descriptors[(0, 1)])
    receipt = {
        'path': path,
        'bindings': {'kernel_descriptor': desc, 'weight_pointer': 4096},
        'tables': [],
        'layout': plan.LAYOUT,
        'gross_graph_us': [1.0],
        'checks': [],
    }
    report['tuple_paths'] = walk_types(receipt)
    report['worker_line_121_path_dumps'] = json_try(path)
    attempt = REVIEW / 'probes' / 'py312_i1_receipt_attempt.json'
    if attempt.exists():
        attempt.unlink()
    try:
        core.write(attempt, receipt)
        report['core_write'] = {'raised': False, 'bytes': attempt.stat().st_size}
    except TypeError as exc:
        report['core_write'] = {'raised': True, 'error_type': 'TypeError', 'error': str(exc),
                                 'attempt_exists': attempt.exists(), 'attempt_bytes': attempt.stat().st_size if attempt.exists() else 0}

    con = sqlite3.connect(':memory:')
    con.row_factory = sqlite3.Row
    con.execute('create table t(id int, value text, demangledName int)')
    con.execute("insert into t values (1, 'sym', 7)")
    row = con.execute('select * from t').fetchone()
    report['sqlite_row_type'] = type(row).__name__
    report['sqlite_row_has_get'] = hasattr(row, 'get')
    try:
        report['sqlite_row_get'] = {'ok': True, 'demangled': row.get('demangledName', row.get('missing', 'fallback')),
                                     'missing': row.get('no_such_column', 'fallback')}
    except Exception as exc:
        report['sqlite_row_get'] = {'ok': False, 'error_type': type(exc).__name__, 'error': str(exc)}

    analyze = load('graph_timing_analyze_312', TARGET / 'analyze.py')
    c = core.contract('I1')
    db = REVIEW / 'probes' / 'py312_synthetic_profile.sqlite'
    if db.exists():
        db.unlink()
    database = sqlite3.connect(db)
    database.executescript('''CREATE TABLE StringIds(id INTEGER,value TEXT);
    CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start INTEGER,end INTEGER,demangledName INTEGER,
    deviceId INTEGER,contextId INTEGER,streamId INTEGER,correlationId INTEGER,
    gridX INTEGER,gridY INTEGER,gridZ INTEGER,blockX INTEGER,blockY INTEGER,blockZ INTEGER,dynamicSharedMemory INTEGER);
    CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start INTEGER,end INTEGER,nameId INTEGER,globalTid INTEGER,correlationId INTEGER);''')
    symbol = c['symbols']['0']
    database.executemany('INSERT INTO StringIds VALUES(?,?)', [
        (1, 'void ' + symbol + '(args)'),
        (2, 'vectorized_elementwise_kernel<add>'),
        (3, 'cudaGraphLaunch_v10000'),
    ])
    g = c['geometry']['0']
    for i in range(c['replays']):
        for offset, name, grid, block, shared in (
            (0, 2, [1, 1, 1], [256, 1, 1], 0),
            (300, 1, g['grid'], g['block'], g['smem_bytes']),
        ):
            start = i * 1000 + offset
            database.execute('INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                             [start, start + 100, name, 0, 1, 7, i + 1] + grid + block + [shared])
        database.execute('INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES(?,?,?,?,?)',
                         [i * 1000, i * 1000 + 200, 3, 123, i + 1])
    database.commit()
    database.close()
    receipt_row = {'arm': 'A', 'flush_bytes': c['min_flush_bytes'],
                   'source_requested_bytes': {'weight_bytes': 1, 'basis': 'synthetic'}}
    try:
        rows = analyze.profile_rows(db, c, receipt_row)
        roles = {}
        for item in rows:
            roles[item['role']] = roles.get(item['role'], 0) + 1
        report['synthetic_profile_rows'] = {
            'ok': True, 'rows': len(rows), 'roles': roles,
            'note': 'SYNTHETIC sqlite in the author test schema. Not an nsys export and not CUDA evidence.',
        }
    except Exception as exc:
        report['synthetic_profile_rows'] = {'ok': False, 'error_type': type(exc).__name__, 'error': str(exc)}

    author = subprocess.run([sys.executable, str(TARGET / 'test_source.py')], capture_output=True, text=True)
    report['author_tests_312'] = {'rc': author.returncode, 'stdout_tail': author.stdout[-2000:],
                                   'stderr_tail': author.stderr[-2500:]}

    after = {rel(p): p.stat().st_mtime_ns for p in TARGET.rglob('*') if p.is_file()}
    report['target_mtime_changes'] = sorted(
        set(after) ^ set(target_mtimes) | {k for k in after if target_mtimes.get(k) != after[k]})
    report['manifests_unchanged'] = {packet: sha256(TARGET / packet / 'MANIFEST.sha256') == manifests_before[packet]
                                      for packet in ('I1', 'I2')}
    report['once_exists'] = {packet: (TARGET / packet / 'ONCE.json').exists() for packet in ('I1', 'I2')}
    report['modules'] = {'torch': 'torch' in sys.modules, 'numpy': 'numpy' in sys.modules}
    report['finished_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    OUT.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    print(json.dumps({k: report[k] for k in (
        'version', 'bare_tuple_dumps', 'core_write', 'worker_line_121_path_dumps', 'tuple_paths',
        'sqlite_row_has_get', 'sqlite_row_get', 'synthetic_profile_rows', 'author_tests_312',
        'json_encoder_list_tuple_test', 'target_mtime_changes', 'manifests_unchanged', 'once_exists', 'modules')},
        indent=2, sort_keys=True, default=str))


if __name__ == '__main__':
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
