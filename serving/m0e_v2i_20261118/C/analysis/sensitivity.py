"""Incremental first-prompt throughput sensitivity at fixed concurrency."""
import csv
import json
from pathlib import Path

packet = Path(__file__).resolve().parents[1]
base = list(csv.DictReader((packet.parent/'evidence/load_sensitivity.csv').read_text().splitlines()))
judge = json.loads(next((packet.parents[1]/'m0e_v2g_20261116').glob('scored_run_711ba70c*.json')).read_bytes())['result']
trace = list(csv.DictReader((packet/'evidence/parent_trace.csv').read_text().splitlines()))
wall = float(next(r for r in trace if r['tokens']=='16384' and r['routes']=='R')['B_clean_wall_us'])
with (packet/'evidence/sensitivity.csv').open('w') as f:
    w=csv.writer(f)
    w.writerow(['assumed_C_over_B','saving_ms_per_layer','saving_s_per_conversation','users','fixed_load_percent'])
    for ratio in (0.95,1.0,1.05,1.10):
        delta = wall*(1-1/ratio)
        seconds = 60 * judge['shape']['first_turn']/16384 * delta/1e6
        for row in base:
            duration=float(row['slot_wall_s'])
            w.writerow([ratio,delta/1000,seconds,row['users'],100*seconds/(duration-seconds)])
