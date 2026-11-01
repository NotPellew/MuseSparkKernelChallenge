"""Explicit fake-only stdlib suite; run under dev/gpurun, 1 GiB and zero swap."""
import ast
import datetime
import difflib
import hashlib
import io
import json
import os
from pathlib import Path
import resource
import sys
import unittest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
cgroup = Path('/sys/fs/cgroup') / Path('/proc/self/cgroup').read_text().strip().split('::', 1)[1].lstrip('/')
memory_max = (cgroup / 'memory.max').read_text().strip()
swap_max = (cgroup / 'memory.swap.max').read_text().strip()
assert memory_max != 'max' and int(memory_max) <= 1073741824
assert swap_max == '0'
assert all(os.environ[x] == '1' for x in ('MAX_JOBS', 'OKC_NOLOCK', 'OKC_SKIP_STALE_LOCK_CLEANUP'))
assert Path(os.environ['TMPDIR']).resolve() == (HERE / '.tmp').resolve()
started = datetime.datetime.now(datetime.timezone.utc).isoformat()
suite = unittest.TestSuite()
for name in ('test_window', 'test_append'):
    module = __import__(name)
    suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(module))
stream = io.StringIO()
result = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
log = stream.getvalue()
(HERE / 'CPU_TEST.log').write_text(log)
baseline = json.loads((HERE / 'protected_baseline.json').read_text())
protected = {p: all(hashlib.new(alg, (ROOT / p).read_bytes()).hexdigest() == seal
                    for alg, seal in seals.items()) for p, seals in baseline.items()}
old_path = ROOT / 'h200/batches/testfirst_timing_adapter_20261101/testfirst_window_timing_v1.py'
new_path = HERE / 'testfirst_window_live_append_v1.py'
old, new = old_path.read_text(), new_path.read_text()
(HERE / 'testfirst_window_live_append_v1.py.diff').write_text(''.join(difflib.unified_diff(
    old.splitlines(keepends=True), new.splitlines(keepends=True),
    fromfile=str(old_path.relative_to(ROOT)), tofile=str(new_path.relative_to(ROOT)))))
old_ast, new_ast = ast.parse(old), ast.parse(new)
unchanged = {}
for original in old_ast.body:
    if isinstance(original, ast.FunctionDef) and original.name != 'window_run':
        replacement = next(x for x in new_ast.body if isinstance(x, ast.FunctionDef) and x.name == original.name)
        unchanged[original.name] = ast.dump(original) == ast.dump(replacement)
old_window = next(x for x in old_ast.body if isinstance(x, ast.FunctionDef) and x.name == 'window_run')
new_window = next(x for x in new_ast.body if isinstance(x, ast.FunctionDef) and x.name == 'window_run')
old_try = next(x for x in old_window.body if isinstance(x, ast.Try))
new_try = next(x for x in new_window.body if isinstance(x, ast.Try))
body = lambda nodes: [ast.dump(x) for x in nodes]
old_loop = next(x for x in old_try.body if isinstance(x, ast.For) and ast.unparse(x.target) == 'job')
new_loop = next(x for x in new_try.body if isinstance(x, ast.While))
proof = {'unchanged_functions': unchanged,
         'job_body_ast_identical': body(old_loop.body) == body(new_loop.body[4:]),
         'exception_handlers_ast_identical': body(old_try.handlers) == body(new_try.handlers),
         'finally_ast_identical': body(old_try.finalbody) == body(new_try.finalbody),
         'return_ast_identical': ast.dump(old_window.body[-1]) == ast.dump(new_window.body[-1]),
         'protected_files_unchanged': protected,
         'driver_md5': hashlib.md5(new.encode()).hexdigest(),
         'guard_md5': hashlib.md5((ROOT / 'h200/batches/testfirst_timing_adapter_20261101/testfirst_host_queued_timing_v1.py').read_bytes()).hexdigest()}
(HERE / 'SOURCE_PROOF.json').write_text(json.dumps(proof, indent=2) + '\n')
proof_ok = (all(unchanged.values()) and all(protected.values()) and
            all(proof[k] for k in ('job_body_ast_identical', 'exception_handlers_ast_identical',
                                  'finally_ast_identical', 'return_ast_identical')))
report = {'status': 'PASS_FAKE_STDLIB_ONLY' if result.wasSuccessful() and proof_ok else 'FAIL',
          'started_utc': started, 'finished_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
          'tests_run': result.testsRun, 'failures': len(result.failures), 'errors': len(result.errors),
          'skipped': len(result.skipped), 'cgroup_memory_max_bytes': int(memory_max),
          'cgroup_memory_swap_max_bytes': int(swap_max),
          'max_rss_KiB': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
          'TMPDIR': os.environ['TMPDIR'],
          'environment': {x: os.environ[x] for x in ('MAX_JOBS', 'OKC_NOLOCK', 'OKC_SKIP_STALE_LOCK_CLEANUP')},
          'independent_review': 'PENDING_REQUIRED',
          'scope': 'Synthetic controls/source only. No VM/SSH/queue/GPU/compiler/git action.'}
(HERE / 'CPU_RESULTS.json').write_text(json.dumps(report, indent=2) + '\n')
print(log, end='')
print(json.dumps(report, indent=2))
raise SystemExit(0 if report['status'] == 'PASS_FAKE_STDLIB_ONLY' else 1)
