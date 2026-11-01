# SPDX-License-Identifier: Apache-2.0
"""Raw SQLite -> every operation/queue/gap, measured stream lanes, time moved.

nsys durations are descriptive; never substituted for the clean graph estimate.
No HBM counters collected; allocation/request counts are not HBM traffic.
"""
import argparse
import csv
import html
import json
from pathlib import Path
import sqlite3
import statistics
from core import HERE, clean_summary, contract, join, mode, need, read, schedule, sha, verify, write


def target(name, symbol):
    return name.replace(' ','').removeprefix('void').startswith(symbol.replace(' ',''))


def profile_rows(db, c, receipt):
    con = sqlite3.connect('file:'+str(db.resolve())+'?mode=ro', uri=True)
    con.row_factory = sqlite3.Row
    try:
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        need({'StringIds','CUPTI_ACTIVITY_KIND_KERNEL','CUPTI_ACTIVITY_KIND_RUNTIME'} <= tables, 'profile_schema')
        strings = {r['id']: r['value'] for r in con.execute('SELECT * FROM StringIds')}
        events = []
        for table, kind in [('CUPTI_ACTIVITY_KIND_RUNTIME','runtime'),('CUPTI_ACTIVITY_KIND_DRIVER','driver'),
                            ('CUPTI_ACTIVITY_KIND_KERNEL','kernel'),('CUPTI_ACTIVITY_KIND_MEMCPY','memcpy'),
                            ('CUPTI_ACTIVITY_KIND_MEMSET','memset')]:
            if table not in tables:
                continue
            for raw in con.execute('SELECT * FROM '+table):
                r = dict(raw)
                start, end = int(r['start']), int(r['end'])
                need(end >= start, 'negative_profile_duration')
                name = strings.get(r.get('demangledName',r.get('nameId')), kind)
                events.append({'kind':kind,'start_ns':start,'end_ns':end,'name':name,
                    'raw_sqlite':str(db.resolve()),'raw_table':table,
                    'stream':r.get('streamId'), 'device':r.get('deviceId'), 'context':r.get('contextId'),
                    'thread':r.get('globalTid'), 'correlation':r.get('correlationId'),
                    'grid':[r.get('gridX'),r.get('gridY'),r.get('gridZ')],
                    'block':[r.get('blockX'),r.get('blockY'),r.get('blockZ')],
                    'dynamic_smem_bytes':r.get('dynamicSharedMemory'), 'bytes':r.get('bytes')})
    finally:
        con.close()
    gpu = sorted([r for r in events if r['kind'] in ('kernel','memcpy','memset')], key=lambda r:r['start_ns'])
    need(gpu, 'empty_profile')
    symbol = c['symbols'][str(mode(receipt['arm']))]
    main = [r for r in gpu if r['kind']=='kernel' and target(r['name'],symbol)]
    need(len(main) == c['replays'], 'profile_target_count')
    flush = [r for r in gpu if not (r['kind']=='kernel' and target(r['name'],symbol))]
    need(len(flush) == c['replays'] and all(r['kind']=='kernel' and 'elementwise' in r['name'] for r in flush),
         'profile_unexpected_operation')
    need(len({(r['device'],r['context'],r['stream']) for r in gpu}) == 1, 'unexpected_gpu_streams')
    for r in main:
        geometry = c['geometry'][str(mode(receipt['arm']))]
        need(r['grid'] == geometry['grid'] and r['block'] == geometry['block'], 'profile_geometry')
        key = 'smem_bytes' if c['packet']=='I1' else 'dynamic_smem_bytes'
        need(r['dynamic_smem_bytes'] == geometry[key], 'profile_smem')
    # Pair the actual trace order: one flush immediately before each graph op.
    need(all('elementwise' in gpu[i]['name'] and target(gpu[i+1]['name'],symbol)
             for i in range(0,len(gpu),2)), 'profile_sequence')
    source = receipt['source_requested_bytes']
    main_bytes = sum(v for v in source.values() if type(v) is int)
    flop_floor = (2*c['m']*8192*1024)/989e12*1e6
    main_floor = max(main_bytes/4.8e12*1e6,flop_floor)
    api = {}
    for r in events:
        if r['kind'] in ('runtime','driver') and r['correlation'] is not None:
            api.setdefault(r['correlation'],[]).append(r)
    out = []
    for i,r in enumerate(gpu):
        is_main = target(r['name'],symbol)
        prev = gpu[i-1] if i else None
        nxt = gpu[i+1] if i+1<len(gpu) else None
        duration = (r['end_ns']-r['start_ns'])/1000
        linked = api.get(r['correlation'],[]) if r['correlation'] else []
        # A graph node often has no individual host API correlation. Do not
        # invent its enqueue timestamp or call all elapsed time a GPU queue.
        launch = [v for v in linked if 'Launch' in v['name']]
        enqueue = max((v['end_ns'] for v in launch), default=None)
        floor = main_floor if is_main else receipt['flush_bytes']*2/4.8e12*1e6
        row = dict(r, ordinal=i,role='operation' if is_main else 'cold_L2_flush',duration_us=duration,
            wait_before_us=None if prev is None else (r['start_ns']-prev['end_ns'])/1000,
            wait_after_us=None if nxt is None else (nxt['start_ns']-r['end_ns'])/1000,
            wait_reason='unknown; same-stream measured gap; host scheduling/dependency causes not resolved',
            queue_us=None if enqueue is None else (r['start_ns']-enqueue)/1000,
            queue_basis='unknown: no per-node launch correlation' if enqueue is None else
                        'inference: GPU start minus correlated API end; negative means launch/API overlap',
            floor_us=floor, floor_basis='CLAIMED source request + 4.8TB/s,989TF/s model; not measured bandwidth',
            duration_over_floor=duration/floor, observed_hbm_bytes=None)
        out.append(row)
    # Preserve every CPU API operation as well, rather than only its summary.
    for r in events:
        if r['kind'] in ('runtime','driver'):
            out.append(dict(r,role='host_API',duration_us=(r['end_ns']-r['start_ns'])/1000,
                wait_before_us=None,wait_after_us=None,wait_reason='unknown; host API duration is not pure wait',
                queue_us=None,queue_basis='see correlated GPU row where available',floor_us=None,
                floor_basis='no compute/memory floor for host API',duration_over_floor=None,observed_hbm_bytes=None))
    by_thread = {}
    for r in out:
        if r['role']=='host_API':by_thread.setdefault((r['kind'],r['thread']),[]).append(r)
    for thread in by_thread.values():
        thread.sort(key=lambda r:r['start_ns'])
        for i,r in enumerate(thread):
            r['wait_before_us'] = None if i==0 else (r['start_ns']-thread[i-1]['end_ns'])/1000
            r['wait_after_us'] = None if i+1==len(thread) else (thread[i+1]['start_ns']-r['end_ns'])/1000
            r['wait_reason'] = 'unknown; measured same-thread API gaps, signed overlap possible; API duration is not pure wait'
    return out


def csv_write(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('x',newline='') as f:
        w = csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(rows)


def lanes(path, rows):
    gpu = [r for r in rows if r['kind'] == 'kernel']
    lo, hi = min(r['start_ns'] for r in gpu), max(r['end_ns'] for r in gpu)
    streams = sorted({r['stream'] for r in gpu})
    # SVG stores EVERY measured GPU event, zoomable in a browser. No invented
    # cross-stream arrows: this route is single-stream, so there are none.
    width, scale = 1400, 1400/max(1,hi-lo)
    boxes = []
    for r in gpu:
        x, y = (r['start_ns']-lo)*scale, 35+streams.index(r['stream'])*55
        color = '#316fb5' if r['role']=='operation' else '#e5a248'
        title = html.escape(json.dumps({k:r[k] for k in ('name','start_ns','end_ns','duration_us','wait_before_us','wait_after_us','wait_reason')}))
        boxes.append(f'<rect x="{x:.7f}" y="{y}" width="{(r["end_ns"]-r["start_ns"])*scale:.7f}" height="30" fill="{color}"><title>{title}</title></rect>')
    text = '<!doctype html><meta charset="utf-8"><title>MEASURED nsys stream lanes</title>'
    text += '<p>MEASURED nsys events; blue=operation, orange=cold-L2 flush. Full raw timeline, proportional ns widths. Hover/zoom for events. Gaps have unknown cause. No cross-stream dependencies observed.</p>'
    text += '<div style="overflow:auto"><svg xmlns="http://www.w3.org/2000/svg" width="14000" viewBox="0 0 1400 '+str(60+55*len(streams))+'">'
    text += ''.join(f'<text x="0" y="{28+i*55}">stream {s}, epoch offset {lo} ns</text>' for i,s in enumerate(streams))
    text += ''.join(boxes)+'</svg></div>'
    path.write_text(text)


def analyze(c, output, seal):
    verify(c['packet'],seal)
    clean, profiles, all_rows = [], [], []
    for index,job in enumerate(schedule(c)):
        stage,block,arm = job
        folder = output/f'{index:02d}-{stage}-{block}-{arm}'
        receipt = read(folder/'worker.json')
        rc = read(folder/'worker.log.command.json')['rc']
        join(c,job,receipt,rc)
        need(sha(folder/(c['module']+'.so')) == c['binary_sha256'], 'post_binary')
        need(receipt['native_path'] == str((folder/(c['module']+'.so')).resolve()), 'post_load_path')
        if stage != 'warm':
            from entry import p4_gate
            p4 = p4_gate(c,folder/'p4.csv',receipt['busy_window_epoch_ns'],persist=False)
            need(p4 == read(folder/'p4.p4.json'), 'post_P4_receipt')
            need(p4['verdict']=='VALID' and [p4['sm_min'],p4['mem_min']]==c['clock_mhz'], 'post_P4')
        if stage=='clean': clean.append(receipt)
        if stage=='profile':
            need(read(folder/'export.log.command.json')['rc']==0, 'export_rc')
            rows = profile_rows(folder/'trace.sqlite',c,receipt)
            csv_write(folder/'operations.csv',rows)
            lanes(folder/'lanes.html',rows)
            for r in rows:
                r.update(profile_index=block,arm=arm)
            all_rows.extend(rows)
            profiles.append(receipt)
    for key in ('w_sha256','x_sha256','payload_sha256','tables','layout'):
        need(len({json.dumps(r[key],sort_keys=True) for r in profiles})==1,'profile_unmatched:'+key)
    csv_write(output/'operations.csv',all_rows)
    ledger = []
    for role in ('operation','cold_L2_flush','host_API'):
        per_arm = {arm:[r['duration_us'] for r in all_rows if r['arm']==arm and r['role']==role] for arm in ('A','B')}
        need(all(per_arm.values()),'profile_role_missing:'+role)
        a,b = (statistics.mean(per_arm[arm]) for arm in ('A','B'))
        ledger.append({'role':role,'A_mean_us':a,'B_mean_us':b,'B_minus_A_us':b-a,
            'evidence':'MEASURED nsys descriptive per-event means; host API counts may differ; not clean timing'})
        per_process = []
        for index in range(4):
            selected = [r for r in all_rows if r['profile_index']==index and r['role']==role]
            per_process.append({'arm':profiles[index]['arm'],'count':len(selected),
                'sum_per_replay_us':sum(r['duration_us'] for r in selected)/c['replays']})
        means = {arm:statistics.mean(r['sum_per_replay_us'] for r in per_process if r['arm']==arm) for arm in ('A','B')}
        ledger.append({'role':role+'_sum_per_replay','profiles':per_process,
                       'B_minus_A_us':means['B']-means['A'],
                       'basis':'MEASURED descriptive nsys sum/count; CPU API overlaps GPU and must not be added to GPU totals'})
    for arm in ('A','B'):
        gaps = [r['wait_before_us'] for r in all_rows if r['arm']==arm and r['kind']=='kernel' and r['wait_before_us'] is not None]
        ledger.append({'role':'measured_gap','arm':arm,'mean_us':statistics.mean(gaps),
                       'reason':'unknown; signed same-stream interval, not causal attribution'})
    write(output/'time_moved.json',{'ledger':ledger,'source_requested_and_capacity':[
        {k:r[k] for k in ('arm','source_requested_bytes','allocation_capacity_bytes','observed_hbm_bytes')} for r in profiles],
        'limits':'Profiled execution/host/gaps remain separate from unprofiled gross graph latency. No internal phase timing or HBM counter evidence.'})
    result = clean_summary(c,clean)
    result.update(packet=c['packet'],evidence='MEASURED_H200',profiles='DESCRIPTIVE_ONLY',
                  manifest_sha256=verify(c['packet'],seal),profile_processes=len(profiles))
    write(output/'analysis.json',result)


def main():
    p=argparse.ArgumentParser();p.add_argument('--packet',choices=('I1','I2'),required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--seal-md5',required=True);a=p.parse_args()
    try:
        analyze(contract(a.packet),a.output,a.seal_md5)
        return 0
    except Exception as exc:
        write(a.output/'analysis.invalid.json',{'verdict':'INVALID','error_type':type(exc).__name__,'error':str(exc)[:1200]})
        return 3


if __name__=='__main__':
    raise SystemExit(main())
