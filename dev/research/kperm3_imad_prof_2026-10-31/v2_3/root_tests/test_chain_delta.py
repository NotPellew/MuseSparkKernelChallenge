"""Unmodified production supervisor path in an explicitly fake-tools CPU world."""
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = HERE.parents[1]
spec = importlib.util.spec_from_file_location('previous_supervisor_controls', PKG/'v2_2/root_tests/test_small_repairs.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
m.HERE = HERE
m.NEW = HERE.parent

if __name__ == '__main__':
    rows = [m.whole_chain('control', True), m.whole_chain('end_fail', True)]
    assert rows[0]['rc'] == 0 and rows[0]['terminal'] is True
    assert rows[0]['job'] == rows[0]['json'] == 'RAW_COLLECTED', rows[0]
    assert rows[1]['rc'] == 3 and rows[1]['terminal'] is True
    assert rows[1]['job'] == rows[1]['json'] == 'INVALID', rows[1]
    (HERE/'chain_results.json').write_text(json.dumps(dict(world='CPU_FAKE_TOOLS_ONLY', cases=rows), indent=2)+'\n')
    print('PASS actual supervisor new analyzer control and late end-stamp invalidation (CPU fakes)')
