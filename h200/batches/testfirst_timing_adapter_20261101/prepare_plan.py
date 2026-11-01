"""Prepare the pending local plan only. Stdlib, no subprocess/native/queue actions."""
import difflib
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = 'dev/research/problem_owners_2026-10-31/bf16/'
RELEASE = BASE + 'graph_timing_release_v1/'
REVIEW = BASE + 'graph_timing_grok_review_v1/'


def sha(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def record(path, digest=None):
    actual = sha(path)
    assert digest is None or actual == digest, path
    return {'path': path, 'sha256': actual}


def write(name, data):
    (HERE / name).write_text(json.dumps(data, indent=2) + '\n')


release = record(RELEASE + 'ARTIFACTS.sha256', '25ab39bbf2b329265b2c8f70ee901d59657620caf245f4aef3c66cff52fc3403')
review = record(REVIEW + 'REVIEW.md', '40d708b73cc288427614c959fcff01a05d9f3f4593df0782099ea8b39f52be18')
review_inventory = record(REVIEW + 'ARTIFACTS.sha256', 'c9f263dc11299563f84f96e76806bb72f0f94b58b813970d8732a936622aea59')
staging = record(RELEASE + 'STAGING_FILES.json', 'c77424b36d19ae702210bfbc4220221e6708180881da2721c53db4d5075efd0e')
commands = json.loads((ROOT / RELEASE / 'COMMANDS.json').read_bytes())
staged = json.loads((ROOT / staging['path']).read_bytes())
intake = record(BASE + 'READY_FOR_H200_I1_I2_GRAPH_TIMING_V1_20261101.md')
operations = [record((HERE / name).relative_to(ROOT).as_posix()) for name in (
    'testfirst_host_queued_timing_v1.py', 'testfirst_window_timing_v1.py')]
operations.append(record('h200/remote_dev.sh'))
jobs = []
for packet, md5 in [('I1', '0cfcaa84f717c065bb50b3d6002886bb'),
                    ('I2', '7f42f99562501863d2b99414d6bcd200')]:
    cmd = commands[packet]
    argv = cmd['argv']
    manifest = BASE + f'graph_timing_v1/{packet}/MANIFEST.sha256'
    assert hashlib.md5((ROOT / manifest).read_bytes()).hexdigest() == md5
    assert cmd['host_cap_seconds'] == 2520 and cmd['reuse_binary_no_compile_fallback'] and cmd['run_once']
    output = argv[argv.index('--output') + 1]
    binary = argv[argv.index('--binary') + 1]
    assert not (ROOT / output).exists(), 'sealed output already exists: never rename or reset'
    assert not (ROOT / BASE / 'graph_timing_v1' / packet / 'ONCE.json').exists(), 'already claimed: never reset'
    assert staged[packet]['files'][binary] == cmd['selected_binary_sha256'] == sha(binary)
    jobs.append({
        'label': f'bf16-{packet.lower()}-graph-v1', 'limit_s': 2520, 'purpose': 'timing',
        'manifest': manifest, 'manifest_md5': md5, 'argv': argv, 'out': output,
        'env': {'PYTHONDONTWRITEBYTECODE': '1'},
        'staging_packet': packet, 'staging_manifest': staging,
        'sync_files': [{'path': path, 'sha256': digest}
                       for path, digest in sorted(staged[packet]['files'].items())],
        'sync_manifests': [release, review_inventory, review, intake],
        'reuse_binary_no_compile_fallback': True, 'run_once': True,
        'accept': 'Join guard SSH rc, exact config/full-container/canary provenance, actual FIFO terminal rc, '
                  'both fetch rc and stopped-container receipt; then require packet final.json plus every '
                  'declared correctness/path/ABI/clock/P4/profile/analysis gate. Operational rc0 alone '
                  'never establishes scientific acceptance. No build, fallback, retry, ONCE reset or output rename.'})
write('pending_plan.json', {
    'schema': 1, 'status': 'PENDING_ROOT_INDEPENDENT_FOCUSED_REVIEW_NOT_FOR_EXECUTION',
    'root_independent_review': 'REQUIRED_PENDING', 'jobs': jobs, 'sum_hard_caps_s': 5040,
    'operational_files': operations,
    'release_envelope': release, 'independent_packet_review': review,
    'independent_packet_review_envelope': review_inventory, 'staging_envelope': staging,
    'source_inventory_schema': 2, 'source_inventory_records': 'files_sha256: list of path/sha256 records',
    'selection': ['I1', 'I2'], 'no_schedule_no_queue': True,
    'current13_plan': 'h200/batches/testfirst_followup2_20261101.json',
    'current13_policy': 'Untouched; do not replace, append, delay or execute through this plan.',
    'qualification': 'NEW timing experiments only. No performance/scored/serving conclusion.',
    'interpretation': RELEASE + 'INTERPRETATION.md',
    'I1_B_989TFs': 'Descriptive BF16-dense model only; not an FP32 SIMT bound. Raw values unchanged.',
    'SIMT_compute_peak_flops_per_s': None, 'observed_hbm_bytes': None,
    'root_live_prerequisites': ['Independent focused operational review of this exact new adapter and plan.',
        'Recovery first; current live price strictly below $2/GPU-h; exclusive VM and full-ID container.',
        'Fresh canary/timer readback, clock admission, source intake and pinned runtime/CUDA/ABI.',
        'ALREADY RUNNING root-preflighted VM; no start command supplied by this adapter.',
        'ONCE claims and exact release output paths absent on both local and remote; never reset.',
        'Persistent HOST deadline with full-container kill/FIFO/fetch/stop as in pinned original.']})

comparisons = [('h200/batches/testfirst_host_queued_20261031.py', 'testfirst_host_queued_timing_v1.py'),
               ('h200/batches/testfirst_window_20261031.py', 'testfirst_window_timing_v1.py'),
               ('h200/batches/testfirst_window_cpu_20261031/build_sync_intake.py', 'build_sync_intake.py')]
for old, new in comparisons:
    diff = ''.join(difflib.unified_diff((ROOT / old).read_text().splitlines(True),
                                      (HERE / new).read_text().splitlines(True),
                                      fromfile=old, tofile=(HERE / new).relative_to(ROOT).as_posix()))
    (HERE / (new + '.diff')).write_text(diff)
write('protected_baseline.json', {
    'current13': record('h200/batches/testfirst_followup2_20261101.json', 'd49075dc787bb8f14f4a6247cb81b3733b472b53cf90dd5b5113e2e3e62073fc'),
    'original_guard_md5': '8a04fe0727caa19d857c405183491f44',
    'original_window_md5': 'e9ef6570ffd525a8a0ee3fbdce1932a8',
    'original_intake_md5': '0130d0e18a5a9e71e0bbd1431cbfca1d'})
print('PREPARED_PENDING_PLAN_ONLY: two timing jobs, HOST 2520s each / 5040s total; no execution')
