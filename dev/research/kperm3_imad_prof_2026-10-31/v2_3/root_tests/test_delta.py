"""Real analyzer CLIs on synthetic CSV/receipt worlds, never hardware evidence."""
import csv
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
PKG = HERE.parents[1]
RESULTS = []


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    t = load('legacy_cli_world', PKG/'v2/tests/test_analyze_v2.py')
    t.fx = load('v23_fixture', HERE/'fixtures_v2.py')
    old = PKG/'v2_2/prof_analyze_v2.py'
    new = HERE.parent/'prof_analyze_v2.py'

    def case(name, analyzer, expected, mutate=None, after=None, check_pc=False):
        with tempfile.TemporaryDirectory(prefix='v23_') as tmp:
            opts = {'B_L6F': {'rows_mut': mutate}} if mutate else {}
            t.build(tmp, per_arm=opts, after=after)
            out = Path(tmp)/'readout.json'
            p = subprocess.run([sys.executable, '-I', '-B', str(analyzer), tmp, '--json', str(out)],
                               capture_output=True, text=True, timeout=15)
            data = json.loads(out.read_text())
            ok = p.returncode == expected
            if check_pc:
                cells = data['headroom']['B_L6F']
                ok = ok and all(c['pc_samples_total'] == 0 and c['pc_classes_pct_sealed'] is None
                                for c in cells.values())
                ok = ok and 'shape-specific PC attribution UNAVAILABLE' in p.stdout
            result = dict(name=name, passed=ok, rc=p.returncode, expected=expected,
                          last=p.stdout.strip().splitlines()[-1], stderr=p.stderr,
                          pc_unavailable_checked=check_pc)
            RESULTS.append(result)
            print(('PASS ' if ok else 'FAIL ')+name, flush=True)
            assert ok, result
            return data

    def set_moe(metric, value):
        def edit(rows):
            for row in rows:
                if row['kind'] == 'moe':
                    row[metric] = value
            return rows
        return edit

    case('new valid acquisition, repeated-name PC unavailable', new, 0, check_pc=True)
    for metric in ('launch__grid_size', 'launch__block_size'):
        for label, value in (('blank',''), ('nan','nan'), ('inf','inf'), ('zero',0), ('negative',-1),
                             ('fraction','1.5'), ('tuple','(132, 1, 1)'), ('boolean','True')):
            edit = set_moe(metric, value)
            if label in ('blank','nan','fraction'):
                case('old accepts '+metric+' '+label, old, 0, mutate=edit)
            case('new rejects '+metric+' '+label, new, 3, mutate=edit)

    for value in ('', 'nan', 0, -1):
        case('new rejects elapsed cycles '+repr(value), new, 3,
             mutate=set_moe('sm__cycles_elapsed.avg', value))
    case('old accepts blank elapsed cycles', old, 0, mutate=set_moe('sm__cycles_elapsed.avg',''))

    def missing_column(metric):
        def after(tmp):
            p = Path(tmp)/'B_L6F.raw.csv'
            rows = list(csv.reader(p.open()))
            i = rows[0].index(metric)
            for row in rows:
                del row[i]
            with p.open('w', newline='') as f:
                csv.writer(f).writerows(rows)
            t._rehash(tmp)
        return after
    for metric in ('launch__grid_size','launch__block_size','sm__cycles_elapsed.avg'):
        case('new rejects missing '+metric, new, 3, after=missing_column(metric))

    def reorder_pc(swapped):
        def after(tmp):
            p = Path(tmp)/'B_L6F.sass.csv'
            blocks = []
            for row in csv.reader(p.open()):
                if row and row[0] == 'Kernel Name':
                    blocks.append([])
                blocks[-1].append(row)
            # Repeated moe_fused<false>, first T16 vs first T32 result.
            blocks[1][2][2] = '400'
            if swapped:
                blocks[1], blocks[7] = blocks[7], blocks[1]
            with p.open('w', newline='') as f:
                csv.writer(f).writerows(row for block in blocks for row in block)
            t._rehash(tmp)
        return after
    old_a = case('old tagged PC control', old, 0, after=reorder_pc(False))
    old_b = case('old accepts cross-shape same-name PC swap', old, 0, after=reorder_pc(True))
    assert old_a['headroom']['B_L6F']['T16']['pc_samples_total'] != old_b['headroom']['B_L6F']['T16']['pc_samples_total']
    new_a = case('new tagged PC marked unavailable', new, 0, after=reorder_pc(False), check_pc=True)
    new_b = case('new swapped PC also unavailable', new, 0, after=reorder_pc(True), check_pc=True)
    assert new_a['headroom']['B_L6F'] == new_b['headroom']['B_L6F']

    def zeros(rows):
        for row in rows:
            if row['kind'] == 'moe':
                row['smsp__inst_executed_pipe_alu.sum'] = 0
                row['smsp__inst_executed_pipe_fma.sum'] = 0
        return rows
    case('legitimate zero pipe counts still accepted', new, 0, mutate=zeros, check_pc=True)
    (HERE/'results.json').write_text(json.dumps(dict(world='SYNTHETIC_CPU_ONLY', pass_count=len(RESULTS),
                                                    failed=0, cases=RESULTS), indent=2)+'\n')


if __name__ == '__main__':
    main()
