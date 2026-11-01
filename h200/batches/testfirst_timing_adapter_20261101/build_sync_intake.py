"""One-off CPU-only current-plan transitive source/seal intake. No subprocesses."""
import argparse
import ast
import datetime
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[3]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--plan', default='h200/batches/testfirst_timing_adapter_20261101/pending_plan.json')
parser.add_argument('--list-output', default='h200/batches/testfirst_timing_adapter_20261101/sync_files.txt')
parser.add_argument('--intake-output', default='h200/batches/testfirst_timing_adapter_20261101/sync_intake.json')
args = parser.parse_args()
PLAN = (ROOT / args.plan).resolve()
LISTING = (ROOT / args.list_output).resolve()
INTAKE = (ROOT / args.intake_output).resolve()
assert all(p.is_relative_to(ROOT) for p in (PLAN, LISTING, INTAKE)), 'paths must remain inside repo'
files, rows, errors, expanded = set(), [], [], set()
runtime_added = []
explicit_mode = False
allowed_result_files = set()


def add(path, reason, expected=None, algorithm='md5'):
    path = path.resolve()
    if not path.is_relative_to(ROOT) or not path.is_file():
        errors.append({'path': str(path), 'reason': reason, 'error': 'MISSING_OR_OUTSIDE_REPO'})
        return
    rel = path.relative_to(ROOT).as_posix()
    if explicit_mode and rel.startswith('h200/results/') and rel not in allowed_result_files:
        errors.append({'path': rel, 'reason': reason, 'error': 'UNSELECTED_RESULT_SOURCE'})
        return
    raw = path.read_bytes()
    actual = hashlib.new(algorithm, raw).hexdigest()
    files.add(rel)
    if expected is not None:
        row = {'path': rel, 'algorithm': algorithm, 'expected': expected,
               'actual': actual, 'matches': actual == expected, 'reason': reason}
        rows.append(row)
        if actual != expected:
            errors.append(row)
    elif reason.startswith('runtime'):
        runtime_added.append({'path': rel, 'sha256': hashlib.sha256(raw).hexdigest(), 'reason': reason})
    if rel in expanded:
        return
    expanded.add(rel)
    if path.name.startswith(('MD5SUMS', 'ROOT_MD5SUMS')) or path.name in ('ARTIFACTS.sha256', 'MANIFEST.sha256', 'DEPENDENCIES.sha256'):
        algorithm = 'sha256' if path.name.endswith('.sha256') else 'md5'
        for line in raw.decode().splitlines():
            match = re.fullmatch(r'([a-f0-9]{32}|[a-f0-9]{64})\s+\*?(.+)', line)
            if not match:
                continue
            seal, name = match.groups()
            target = path.parent / name
            if name.startswith(('dev/', 'problems/', 'h200/')) or not target.is_file():
                target = ROOT / name
            add(target, rel, seal, algorithm)
    elif path.name in ('EXTERNAL_PINS.json', 'DEPENDENCIES.json'):
        data = json.loads(raw)
        for name, seal in data.get('files', data).items():
            if isinstance(seal, dict):
                seal = seal['sha256']
            add(ROOT / name, rel, seal, 'sha256')
    elif path.name.startswith('MANIFEST') and path.suffix == '.json':
        data = json.loads(raw)
        for section in ('files', 'external'):
            for name, seal in data.get(section, {}).items() if isinstance(data.get(section), dict) else []:
                if isinstance(seal, str) and re.fullmatch('[a-f0-9]{32}|[a-f0-9]{64}', seal):
                    add(path.parent / name, rel, seal, 'md5' if len(seal) == 32 else 'sha256')


plan_bytes = PLAN.read_bytes()
plan = json.loads(plan_bytes)
explicit_mode = any('sync_files' in job for job in plan['jobs'])
for job in plan['jobs']:
    if 'sync_files' not in job:
        continue
    staging = job['staging_manifest']
    add(ROOT / staging['path'], 'staging authority:' + job['label'], staging['sha256'], 'sha256')
    authority = json.loads((ROOT / staging['path']).read_bytes())
    packet = job['staging_packet']
    assert packet in ('I1', 'I2'), 'unknown staging packet'
    selected = authority[packet]['files']
    records = job['sync_files']
    assert isinstance(records, list) and all(set(r) == {'path', 'sha256'} for r in records)
    assert len(records) == len({r['path'] for r in records}), 'duplicate sync file'
    assert {r['path']: r['sha256'] for r in records} == selected, 'sync files differ from selected STAGING_FILES'
    assert all(not Path(name).is_absolute() and '..' not in Path(name).parts
               and re.fullmatch('[a-f0-9]{64}', seal) for name, seal in selected.items())
    allowed_result_files.update(name for name in selected if name.startswith('h200/results/'))
for job in plan['jobs']:
    add(ROOT / job['manifest'], 'plan:' + job['label'], job['manifest_md5'])
    for extra in job.get('sync_manifests', []):
        add(ROOT / extra['path'], 'plan additional closure:' + job['label'], extra['sha256'], 'sha256')
    for extra in job.get('sync_files', []):
        add(ROOT / extra['path'], 'explicit selected staging:' + job['label'], extra['sha256'], 'sha256')
    for arg in job['argv']:
        if arg.startswith(('dev/', 'problems/')) and arg.endswith(('.py', '.sh')):
            add(ROOT / arg, 'runtime entrypoint:' + job['label'])

# Explicit operational source dependencies and launcher/candidate pins omitted by
# the J1b package MD5SUMS. SGLang compiled warm caches are remote prerequisites,
# deliberately not copied from this local checkout.
for extra in plan.get('operational_files', []):
    add(ROOT / extra['path'], 'plan operational pin', extra['sha256'], 'sha256')
for name in ('h200/remote_dev.sh',
             'h200/batches/testfirst_timing_adapter_20261101/testfirst_host_queued_timing_v1.py',
             'h200/batches/testfirst_timing_adapter_20261101/testfirst_window_timing_v1.py'):
    add(ROOT / name, 'runtime operational wrapper')
for name, seal in {
    'dev/research/h200_explore_2026-10-31/xp1_warm_v2/xp1_warm_launcher.py': 'b99d7eb73536804e2844ad6baf9c07ca',
    'problems/decode_layer/stack/stack10r/cand_stack10rnx6w.py': '57576f4278b7f570239cd0f2631bf603',
    'problems/decode_layer/stack/stack10r/cand_stack10rnx6.py': '339a1ebc314805682291d96ea8ec5d68',
}.items():
    if not explicit_mode:
        add(ROOT / name, 'runtime J1b/J3 source pin', seal)

# Follow concrete repository filenames and local Python import modules only.
# No imports execute and no directory/cache inventory is added.
scanned = set()
while True:
    pending = sorted(x for x in files - scanned if Path(x).suffix in ('.py', '.sh'))
    if not pending:
        break
    for rel in pending:
        scanned.add(rel)
        path = ROOT / rel
        if (path.name.startswith(('test', 'make', 'gen', 'cpu', 'fake', 'selftest'))
                or any(part in ('tests', 'root_tests', 'reviews', 'review_v1', 'review_v2')
                       or part.startswith(('owner_intake', 'review_intake', 'i0_contact_reviews'))
                       for part in path.parts) or rel == 'h200/remote_dev.sh'):
            continue  # sealed proof/generator files are copied, not runtime entrypoints
        source = path.read_text()
        tree = None
        if path.suffix == '.py':
            try:
                tree = ast.parse(source)
            except SyntaxError:
                continue
            literals = [node.value for node in ast.walk(tree) if isinstance(node, ast.Constant)
                        and isinstance(node.value, str) and '\n' not in node.value]
        else:
            literals = [line.split('#', 1)[0] for line in source.splitlines()]
        for literal in literals:
            for name in re.findall(r'(?:dev|problems|h200)/[A-Za-z0-9_./-]+\.(?:py|sh|cuh|cu|cpp|json|md)', literal):
                if not name.startswith('h200/results/') and (ROOT / name).is_file() and name not in files:
                    add(ROOT / name, 'runtime literal in ' + rel)
        if tree is None:
            continue
        for node in ast.walk(tree):
            names = ([a.name for a in node.names] if isinstance(node, ast.Import) else
                     [node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
            for module in names:
                name = module.replace('.', '/') + '.py'
                for base in (path.parent, ROOT):
                    candidate = base / name
                    if candidate.is_file() and candidate.relative_to(ROOT).as_posix() not in files:
                        add(candidate, 'runtime local import in ' + rel)

listing = LISTING
listing.write_text(''.join(x + '\n' for x in sorted(files)))
report = {'schema': 2, 'generated_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
          'status': 'SOURCE_PINS_MATCH' if not errors else 'SOURCE_INTAKE_BLOCKED',
          'plan_sha256': hashlib.sha256(plan_bytes).hexdigest(), 'job_count': len(plan['jobs']),
          'labels': [j['label'] for j in plan['jobs']], 'sync_file_count': len(files),
          'sync_list_sha256': hashlib.sha256(listing.read_bytes()).hexdigest(),
          'checked_pin_count': len(rows), 'mismatches_or_missing': errors, 'checks': rows,
          'runtime_added': runtime_added,
          'files_sha256': [{'path': x, 'sha256': hashlib.sha256((ROOT / x).read_bytes()).hexdigest()} for x in sorted(files)],
          'scope': 'Exact manifested transitive files plus concrete runtime source dependencies; no directory or cache sync.',
          'remote_prerequisites': ['Current full-ID container/runtime/CUDA/clock/canary preflight.',
             ('Only selected STAGING_FILES native binaries; ABI/load failure is INVALID, no build or fallback.' if explicit_mode else
              'J1b warm cache at h200/results/j1_portable/rnx/sgl with three required SGLang .so kinds; not a local sync source.'),
             'Installed external Python/runtime dependencies such as torch, numpy, triton and sglang.'],
          'limitations': ['Static local-import and concrete-filename closure; dynamic runtime imports must be checked on the pinned container.',
                          'Manifest-required sealed reports/fixtures are included because runtime hash checks may require them.']}
INTAKE.write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps({k: report[k] for k in ('status', 'job_count', 'sync_file_count', 'checked_pin_count', 'mismatches_or_missing')}))
raise SystemExit(0 if not errors else 3)
