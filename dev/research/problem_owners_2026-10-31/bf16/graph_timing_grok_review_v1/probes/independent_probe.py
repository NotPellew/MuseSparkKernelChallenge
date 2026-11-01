# SPDX-License-Identifier: Apache-2.0
"""Independent source/stdlib probes for graph_timing_v1. No torch, numpy, or native loads."""
import ast
import datetime
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

REVIEW = Path(__file__).resolve().parents[1]
BF16 = REVIEW.parent
TARGET = BF16 / 'graph_timing_v1'
REPO = BF16.parents[3]
PREP = BF16 / 'prepared_v2'
I2SRC = BF16 / 'i2_compact_source_v1'
OUT = REVIEW / 'probes' / 'probe_result.json'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def rel(path):
    return str(Path(path).resolve().relative_to(REPO))


def manifest_rows(path):
    rows = []
    for line in Path(path).read_text().splitlines():
        digest, name = line.split('  ', 1)
        full = REPO / name
        rows.append({'path': name, 'pinned': digest, 'actual': sha256(full), 'match': sha256(full) == digest,
                     'inside_repo': full.resolve().is_relative_to(REPO)})
    return rows


def run(cmd, cwd=None):
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    return {'argv': cmd, 'rc': proc.returncode, 'stdout': proc.stdout[-4000:], 'stderr': proc.stderr[-4000:]}


def json_try(obj):
    try:
        json.dumps(obj, allow_nan=False)
    except TypeError as exc:
        return {'ok': False, 'error_type': 'TypeError', 'error': str(exc)}
    return {'ok': True}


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


def listify(obj):
    if isinstance(obj, tuple):
        return [listify(v) for v in obj]
    if isinstance(obj, list):
        return [listify(v) for v in obj]
    if isinstance(obj, dict):
        return {k: listify(v) for k, v in obj.items()}
    return obj


def main():
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    sys.path.insert(0, str(TARGET))
    sys.path.insert(0, str(PREP))
    sys.path.insert(0, str(I2SRC))
    started = datetime.datetime.now(datetime.timezone.utc).isoformat()
    report = {'started_utc': started, 'torch_imported': False, 'numpy_imported': False,
              'native_loads': 0, 'compiler_calls': 0, 'gpu_calls': 0}
    pins = {}
    for packet in ('I1', 'I2'):
        manifest = TARGET / packet / 'MANIFEST.sha256'
        pins[packet] = {'manifest_md5': md5(manifest), 'manifest_sha256': sha256(manifest),
                        'bytes': manifest.stat().st_size}
    target_mtimes = {rel(p): p.stat().st_mtime_ns for p in TARGET.rglob('*') if p.is_file()}
    report['target_file_count_before'] = len(target_mtimes)

    core = load('graph_timing_core', TARGET / 'core.py')
    plan = load('graph_timing_plan', PREP / 'plan.py')
    sidecar = load('graph_timing_sidecar', I2SRC / 'sidecar.py')
    emit = load('graph_timing_emit', I2SRC / 'emit.py')
    analyze = load('graph_timing_analyze', TARGET / 'analyze.py')
    entry = load('graph_timing_entry', TARGET / 'entry.py')

    bundle = plan.source_bundle()
    header = (PREP / 'build_identity.h').read_text()
    report['i1_source_stamp'] = {
        'plan_source_bundle': bundle,
        'header_has_bundle': bundle in header,
        'prereg': core.contract('I1')['source_sha256'],
        'match': bundle == core.contract('I1')['source_sha256'] and bundle in header,
    }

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
    c1 = core.contract('I1')
    i1_paths = {}
    for arm, label in (('A0', 'A'), ('AA0', 'AA'), ('B0', 'B')):
        state = plan.prepare_o(Backend(), weight, arm)
        raw = plan.require_primary(data, state)
        converted = dict(raw, geometry={k: list(v) if isinstance(v, tuple) else v
                                        for k, v in raw['geometry'].items()})
        mode = int(label == 'B')
        desc = dict(state.descriptors[(mode, 1)])
        i1_paths[label] = {
            'mode': raw['mode'],
            'symbol': raw['symbol'],
            'fallback': raw['fallback'],
            'geometry': converted['geometry'],
            'contract_geometry': c1['geometry'][str(mode)],
            'geometry_matches_contract': converted['geometry'] == c1['geometry'][str(mode)],
            'symbol_matches_contract': raw['symbol'] == c1['symbols'][str(mode)],
            'tuple_paths_after_worker_conversion': walk_types(converted),
            'descriptor_tuple_paths': walk_types(desc),
            'path_json': json_try(converted),
            'descriptor_json': json_try(desc),
            'listified_json': json_try(listify({'path': converted, 'kernel_descriptor': desc})),
        }
    report['i1_require_primary'] = i1_paths

    # The object worker.py writes after join(). context and pybind tuples survive.
    sample = i1_paths['A']
    state = plan.prepare_o(Backend(), weight, 'A0')
    raw = plan.require_primary(data, state)
    path = dict(raw, geometry={k: list(v) if isinstance(v, tuple) else v for k, v in raw['geometry'].items()})
    desc = dict(state.descriptors[(0, 1)])
    receipt = {'path': path, 'bindings': {'kernel_descriptor': desc, 'weight_pointer': 4096},
               'tables': [], 'layout': plan.LAYOUT, 'gross_graph_us': [1.0], 'checks': []}
    try:
        core.write(REVIEW / 'probes' / 'i1_receipt_attempt.json', receipt)
        receipt_write = {'raised': False}
    except TypeError as exc:
        receipt_write = {'raised': True, 'error_type': 'TypeError', 'error': str(exc)}
    attempt = REVIEW / 'probes' / 'i1_receipt_attempt.json'
    report['i1_core_write'] = receipt_write
    report['i1_receipt_attempt_created_then_removed'] = attempt.exists()
    if attempt.exists():
        attempt.unlink()

    code, proof = emit.generate()
    cu = (I2SRC / 'generated' / 'i2_o8.cu').read_text()
    report['i2_generate'] = {
        'cuda_sha256': proof['cuda_sha256'],
        'prereg': core.contract('I2')['source_sha256'],
        'generated_file_sha256': hashlib.sha256(cu.encode()).hexdigest(),
        'match': proof['cuda_sha256'] == core.contract('I2')['source_sha256'] == hashlib.sha256(cu.encode()).hexdigest(),
        'code_bytes': len(code.encode()),
        'reverse_bytes_equal': proof['reverse_bytes_equal'],
        'native_compiler_calls': proof['native_compiler_calls'],
    }
    escape = {}
    for entries in (0, 1, 32):
        published = sidecar.sizes(4096, entries)
        escape[str(entries)] = {
            'worker_compact_bytes': (2 * 4096 + entries) * 4,
            'sidecar_compact_requested': published['compact_requested_metadata_bytes'],
            'worker_fixed_bytes': 4096 * 32 * 4,
            'sidecar_fixed_requested': published['fixed_requested_metadata_bytes'],
            'stored_compact': published['compact_stored_bytes'],
        }
    groups = [[1] for _ in range(4096)]
    words = sidecar.from_groups(groups)['words']
    escape['index_4096_equals_entry_count'] = words[4096] == 4096
    escape['offset_len'] = 4097
    report['i2_escape_bytes'] = escape

    symbol = core.contract('I2')['symbols']
    demangled = {
        '0': 'void v18s_gemv<1, 1, 1, 2, 0, 0, 256, 8, 8192, 1024, 1, 8, 2, 1, 0, false>(int4 const*, __nv_bfloat16 const*, void*)',
        '1': 'void v18s_gemv<1, 1, 1, 2, 0, 0, 256, 8, 8192, 1024, 1, 8, 2, 1, 0, true>(int4 const*, __nv_bfloat16 const*, void*)',
    }
    report['i2_symbol_match'] = {
        arm: {'matches_own': analyze.target(demangled[arm], symbol[arm]),
              'matches_other': analyze.target(demangled[arm], symbol[{'0': '1', '1': '0'}[arm]])}
        for arm in ('0', '1')}
    aten = 'void at::native::vectorized_elementwise_kernel<4, at::native::AddFunctor<unsigned char>>(int, unsigned char)'
    report['aten_add_name'] = {'sample': aten, 'contains_elementwise': 'elementwise' in aten,
                               'matches_i1_symbol': analyze.target(aten, c1['symbols']['0'])}

    caps = c1['caps']
    total = (caps['warm_s'] + 18 * caps['clean_s'] + 4 * caps['profile_s'] + 4 * caps['export_s']
             + caps['analysis_s'] + 90 * caps['clock_s'] + caps['telemetry_stop_total_s']
             + caps['operational_slack_s'])
    flush = c1['min_flush_bytes']
    report['budget'] = {
        'sum_s': total,
        'host_s': caps['host_s'],
        'match': total == caps['host_s'] == 2520,
        'workers': len(core.schedule(c1)),
        'profile_order': [job[2] for job in core.schedule(c1) if job[0] == 'profile'],
        'flush_bytes': flush,
        'model_flush_read_write_s_at_4_8TBs': 8192 * (2 * flush) / 4.8e12,
        'model_note': 'arithmetic model of one 1GiB uint8 add, read+write, at 4.8TB/s; not a measurement',
        'i1_logical_bytes': 8192 * 1024 * 2 + 1 * 1024 * 2 + 1 * 8192 * 2,
        'flop_floor_us_i1': (2 * 1 * 8192 * 1024) / 989e12 * 1e6,
        'flop_floor_us_i2': (2 * 8 * 8192 * 1024) / 989e12 * 1e6,
    }
    tree = ast.parse((TARGET / 'analyze.py').read_text())
    compares = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):
            text = ast.get_source_segment((TARGET / 'analyze.py').read_text(), node)
            if text and ('floor' in text or '989' in text):
                compares.append({'line': node.lineno, 'text': text})
    report['analyze_floor_compares'] = compares

    cuda_h = Path('/usr/local/cuda-13.4/targets/x86_64-linux/include/cuda.h').read_text(errors='replace').splitlines()
    report['l2_enum'] = next(line.strip() for line in cuda_h if 'CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE =' in line)

    manifests = {}
    for packet in ('I1', 'I2'):
        rows = manifest_rows(TARGET / packet / 'MANIFEST.sha256')
        manifests[packet] = {'count': len(rows), 'mismatches': [row['path'] for row in rows if not row['match']],
                             'outside': [row['path'] for row in rows if not row['inside_repo']]}
    report['manifests'] = manifests
    binaries = {
        'I1': REPO / core.contract('I1')['fetched_binary'],
        'I2': REPO / core.contract('I2')['fetched_binary'],
    }
    report['binaries'] = {packet: {'path': rel(path), 'sha256': sha256(path),
                                   'pinned': core.contract(packet)['binary_sha256'],
                                   'match': sha256(path) == core.contract(packet)['binary_sha256'],
                                   'bytes': path.stat().st_size}
                          for packet, path in binaries.items()}

    cli = []
    entry_py = str(TARGET / 'entry.py')
    py = sys.executable
    cli.append(run([py, entry_py]))
    cli.append(run([py, entry_py, '--packet', 'I1']))
    for packet, binary in binaries.items():
        out = REVIEW / 'probes' / f'inspect_{packet}_absent_dir'
        cmd = [py, entry_py, '--packet', packet, '--binary', str(binary),
               '--output', str(out), '--seal-md5', pins[packet]['manifest_md5'], '--inspect']
        row = run(cmd)
        row['output_created'] = out.exists()
        row['once_exists'] = (TARGET / packet / 'ONCE.json').exists()
        cli.append(row)
    bad_out = REVIEW / 'probes' / 'bad_inspect_dir'
    bad = run([py, entry_py, '--packet', 'I1', '--binary', str(binaries['I1']),
               '--output', str(bad_out), '--seal-md5', '0' * 32, '--inspect'])
    bad['output_created'] = bad_out.exists()
    cli.append(bad)
    report['cli'] = cli

    before_seal = {packet: sha256(TARGET / packet / 'MANIFEST.sha256') for packet in ('I1', 'I2')}
    seal_runs = []
    for packet in ('I1', 'I2'):
        seal_runs.append(run([py, str(TARGET / 'seal.py'), '--packet', packet]))
    report['seal_refuse'] = seal_runs
    report['seal_manifests_unchanged'] = {packet: sha256(TARGET / packet / 'MANIFEST.sha256') == before_seal[packet]
                                          for packet in ('I1', 'I2')}

    with tempfile.TemporaryDirectory() as tmp:
        proc = run([py, str(TARGET / 'analyze.py'), '--packet', 'I1', '--output', tmp, '--seal-md5', 'bad'])
        proc['invalid_exists'] = (Path(tmp) / 'analysis.invalid.json').exists()
        if proc['invalid_exists']:
            proc['invalid'] = json.loads((Path(tmp) / 'analysis.invalid.json').read_text())
        report['analyze_bad_seal'] = proc

    author = run([py, str(TARGET / 'test_source.py')])
    report['author_tests'] = {'rc': author['rc'], 'stdout_tail': author['stdout'][-2500:], 'stderr_tail': author['stderr'][-2500:]}

    # P4 first-MHz is SM because the logger query is clocks.sm,clocks.mem.
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'p4.csv'
        start = int(datetime.datetime(2026, 11, 1, tzinfo=datetime.timezone.utc).timestamp() * 1e9)
        path.write_text(''.join(
            f'2026/11/01 00:00:0{i // 10}.{i % 10}00, 3201 MHz, 1830 MHz, 0x0, 100 %\n' for i in range(12)))
        swapped = None
        try:
            entry.p4_gate(c1, path, [start, start + 2_000_000_000])
        except RuntimeError as exc:
            swapped = str(exc)
        report['p4_swapped_sm_mem'] = swapped

    after = {rel(p): p.stat().st_mtime_ns for p in TARGET.rglob('*') if p.is_file()}
    report['target_mtime_changes'] = sorted(set(after) ^ set(target_mtimes) | {k for k in after if target_mtimes.get(k) != after[k]})
    report['once_exists'] = {packet: (TARGET / packet / 'ONCE.json').exists() for packet in ('I1', 'I2')}
    report['modules'] = {'torch': 'torch' in sys.modules, 'numpy': 'numpy' in sys.modules}
    report['finished_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    OUT.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    print(json.dumps({k: report[k] for k in ('i1_source_stamp', 'i1_core_write', 'i2_generate', 'i2_escape_bytes',
                                              'i2_symbol_match', 'budget', 'manifests', 'binaries', 'author_tests',
                                              'seal_manifests_unchanged', 'analyze_bad_seal', 'p4_swapped_sm_mem',
                                              'target_mtime_changes', 'once_exists', 'modules', 'l2_enum')},
                    indent=2, sort_keys=True, default=str))


if __name__ == '__main__':
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
