"""Quantify the full-call target from the completed B trial at its measured clocks."""
import csv
import json
from pathlib import Path
from statistics import median

packet = Path(__file__).resolve().parents[1]
trace = packet.parents[2] / 'h200/results/m0eb2_20261118_measure'
evidence = packet / 'evidence'
result = json.loads((trace/'decision.json').read_bytes())
assert result['verdict'] == 'ADVANCE'
sm_mhz, mem_mhz = json.loads((trace/'clock.json').read_bytes())
assert sm_mhz == 1320
work = {(int(r['tokens']), r['set']): r for r in csv.DictReader(
    (packet.parent/'B/evidence/scheduled_work.csv').read_text().splitlines())}
clock_rate = 132 * 4096 * sm_mhz / 1000  # GFLOP/s, dense BF16
with (evidence/'parent_trace.csv').open('w') as f:
    writer = csv.writer(f)
    writer.writerow('tokens,routes,B_clean_wall_us,A_over_B,traced_graph_us,active_up_us,active_down_us,active_gather_us,active_finalize_us,inactive_kernels_us,other_wall_us,clock_padded_floor_us,active_over_clock_floor,elided_global_partial_bytes'.split(','))
    for size in (8192, 16384):
        ops = list(csv.DictReader((trace/f'trace-B-{size}-ops.csv').read_text().splitlines()))
        phases = list(csv.DictReader((trace/f'trace-B-{size}-phases.csv').read_text().splitlines()))
        for route in ('R','U','S'):
            k = f'{size}-{route}'
            item = work[size, route]
            up, down, gather, finish, other = [], [], [], [], []
            wall, idle = [], []
            for rep in ('0','1'):
                seq = [r for r in ops if (r['cell'], r['mode'], r['rep']) == (k, 'graph', rep)]
                phase, = [r for r in phases if (r['cell'], r['mode'], r['rep']) == (k, 'graph', rep)]
                def active(term):
                    return float(next(r for r in seq if term in r['name'])['us'])
                up.append(active('grouped_projection<(bool)0>'))
                down.append(active('grouped_projection<(bool)1>'))
                gather.append(active('grouped_gather'))
                finish.append(active('_pass_norm_kernel'))
                wall.append(float(phase['wall_us']))
                idle.append(float(phase['inactive_grouped_grid_us']))
                other.append(wall[-1]-sum(v[-1] for v in (up, down, gather, finish, idle)))
            blocks = [r for r in result['details'] if r['cell']==k]
            assert len(blocks)==6
            floor = 6 * 4096**2 * int(item['padded_rows']) / (1000*clock_rate)
            writer.writerow([size,route,median(r['graph_wall_us']['B'] for r in blocks),result['median_gain'][k],
                             *map(median,(wall,up,down,gather,finish,idle,other)),floor,
                             (median(up)+median(down))/floor,item['private_read_plus_write_bytes']])
