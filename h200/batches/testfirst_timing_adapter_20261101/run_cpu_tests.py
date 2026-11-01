"""Explicit stdlib test runner. Never discover/import operational testfirst scripts."""
import ast
import datetime
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import resource
import sys
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
started = datetime.datetime.now(datetime.timezone.utc).isoformat()
cgroup = Path('/sys/fs/cgroup') / Path('/proc/self/cgroup').read_text().strip().split('::', 1)[1].lstrip('/')
memory_max = (cgroup / 'memory.max').read_text().strip()
swap_max = (cgroup / 'memory.swap.max').read_text().strip()
assert memory_max != 'max' and int(memory_max) <= 1073741824
assert swap_max == '0'
assert os.environ['OKC_NOLOCK'] == os.environ['OKC_SKIP_STALE_LOCK_CLEANUP'] == os.environ['MAX_JOBS'] == '1'
assert Path(os.environ['TMPDIR']).resolve() == (HERE / '.tmp').resolve()
suite = unittest.TestSuite()
for name in ('test_adapter', 'test_window'):
    spec = importlib.util.spec_from_file_location(name, HERE / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(module))
stream = io.StringIO()
result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
log = stream.getvalue()
(HERE / 'CPU_TEST.log').write_text(log)


def ast_sha(source):
    return hashlib.sha256(ast.dump(ast.parse(source), include_attributes=False).encode()).hexdigest()


proof = {}
for original, copied in [('h200/batches/testfirst_host_queued_20261031.py', 'testfirst_host_queued_timing_v1.py'),
                         ('h200/batches/testfirst_window_20261031.py', 'testfirst_window_timing_v1.py')]:
    old, new = (ROOT / original).read_text(), (HERE / copied).read_text()
    normalized = new.replace("('raw-counters','correctness','timing')", "('raw-counters','correctness')")
    normalized = normalized.replace('h200/batches/testfirst_timing_adapter_20261101/testfirst_host_queued_timing_v1.py',
                                    'h200/batches/testfirst_host_queued_20261031.py').replace(
                                    '59cd12fcdd471baaa0df4ae087055e21', '8a04fe0727caa19d857c405183491f44')
    proof[copied] = {'original': original, 'original_md5': hashlib.md5(old.encode()).hexdigest(),
        'copy_md5': hashlib.md5(new.encode()).hexdigest(), 'original_ast_sha256': ast_sha(old),
        'normalized_copy_ast_sha256': ast_sha(normalized), 'normalized_ast_identical': ast_sha(old) == ast_sha(normalized),
        'normalized_bytes_identical': old == normalized}
(HERE / 'AST_IDENTITY.json').write_text(json.dumps(proof, indent=2) + '\n')
report = {'status': 'PASS_STDLIB_CONTROLS_ONLY' if result.wasSuccessful() else 'FAIL',
    'started_utc': started, 'finished_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'python': sys.version, 'tests_run': result.testsRun, 'failures': len(result.failures),
    'errors': len(result.errors), 'skipped': len(result.skipped),
    'cgroup_memory_max_bytes': int(memory_max), 'cgroup_memory_swap_max_bytes': int(swap_max),
    'max_rss_KiB': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    'TMPDIR': os.environ['TMPDIR'], 'MAX_JOBS': os.environ['MAX_JOBS'],
    'scope': 'Source hash/AST and synthetic stdlib controls; no native loading/GPU/compiler/VM/SSH/queue/git evidence.',
    'root_independent_review': 'REQUIRED_PENDING'}
(HERE / 'CPU_RESULTS.json').write_text(json.dumps(report, indent=2) + '\n')
print(log, end='')
print(json.dumps(report, indent=2))
raise SystemExit(0 if result.wasSuccessful() else 1)
