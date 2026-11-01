import sqlite3,pathlib,csv,json,collections
S=pathlib.Path(__file__).parent;P=pathlib.Path('h200/results/testfirst_execute_now_20261101T0334Z_jobs/bf16-i1-graph-v1_packet');result=[]
with (S/'I1_synchronization_overhead_raw.csv').open('w') as f:
 w=csv.writer(f);w.writerow(['profile','arm','raw_table','start_ns','end_ns','duration_us','raw_row_json','cause'])
 for p in sorted(P.glob('*-profile-*')):
  d=json.loads((p/'worker.json').read_text());con=sqlite3.connect('file:'+str(p/'trace.sqlite')+'?mode=ro',uri=True);con.row_factory=sqlite3.Row;counts={}
  for table in ['CUPTI_ACTIVITY_KIND_SYNCHRONIZATION','CUPTI_ACTIVITY_KIND_OVERHEAD']:
   count=0;dur=0
   for rr in con.execute('select * from '+table):
    r=dict(rr);ns=r['end']-r['start'];w.writerow([d['block'],d['arm'],table,r['start'],r['end'],ns/1000,json.dumps(r,sort_keys=True),'UNKNOWN; synchronization/overhead record is not independent additive GPU work']);count+=1;dur+=ns
   counts[table]={'count':count,'sum_us':dur/1000}
  commands=json.loads((p/'worker.log.command.json').read_text())['argv'];assert commands[:2]==['nsys','profile']
  result.append({'profile':d['block'],'arm':d['arm'],'other_raw_tables':counts});con.close()
for p in P.glob('*-clean-*'):
 d=json.loads((p/'worker.log.command.json').read_text());assert d['argv'][0]=='/opt/sglang/bin/python3' and not any('nsys'==v for v in d['argv'])
(S/'sync_extract.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
