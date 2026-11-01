import pathlib,json,csv,sqlite3,collections,datetime,hashlib,math,itertools,struct
R=pathlib.Path.cwd();S=R/'dev/research/root_review_requests_20261101/batch0796_0811_adjudication_sol_scratch';W=R/'h200/results/testfirst_execute_now_20261101T0334Z_jobs';P=W/'bf16-i1-graph-v1_packet';errors=[]
load=lambda p:json.loads(p.read_text())
def ck(x,msg):
 if not x and len(errors)<100:errors.append(msg)
# Stream all fetched raw job files into a review-time inventory; no claim this is a remote-origin seal.
nb=nf=0
with (S/'rawjobs_review_time.sha256').open('w') as f:
 for p in sorted(W.rglob('*')):
  if not p.is_file():continue
  h=hashlib.sha256()
  with p.open('rb') as raw:
   for b in iter(lambda:raw.read(1024*1024),b''):h.update(b);nb+=len(b)
  f.write(h.hexdigest()+'  '+str(p.relative_to(R))+'\n');nf+=1
profiles=[];combined=iter(csv.DictReader((P/'operations.csv').open()));agg=collections.defaultdict(lambda:[0,0.0]);gaps=collections.defaultdict(lambda:[0,0.0]);total=0
for p in sorted(P.glob('*-profile-*')):
 d=load(p/'worker.json');a=d['arm'];idx=d['block'];con=sqlite3.connect('file:'+str(p/'trace.sqlite')+'?mode=ro',uri=True);con.row_factory=sqlite3.Row
 tables={r[0] for r in con.execute("select name from sqlite_master where type='table'")};counts={t:con.execute('select count(*) from '+t).fetchone()[0] for t in tables if t.startswith('CUPTI_ACTIVITY_KIND_')};names={r['id']:r['value'] for r in con.execute('select * from StringIds')}
 sqlk=iter(con.execute('select *, lag(end) over(order by start) as prev_end, lead(start) over(order by start) as next_start from CUPTI_ACTIVITY_KIND_KERNEL order by start'))
 sqlr=iter(con.execute('select * from (select *,rowid as rid,lag(end) over(partition by globalTid order by start) as prev_end,lead(start) over(partition by globalTid order by start) as next_start from CUPTI_ACTIVITY_KIND_RUNTIME) order by rid'))
 apis=collections.defaultdict(list)
 for r in con.execute('select * from CUPTI_ACTIVITY_KIND_RUNTIME'):apis[r['correlationId']].append(dict(r))
 n=ng=na=0;ops=collections.Counter();sums=collections.defaultdict(float);lanes=set();first=[]
 for r in csv.DictReader((p/'operations.csv').open()):
  rr=next(sqlk if r['kind']=='kernel' else sqlr);cr=next(combined);ck(all(cr[k]==v for k,v in r.items()) and cr['profile_index']==str(idx) and cr['arm']==a,'concat:'+p.name);total+=1;n+=1
  ck(int(r['start_ns'])==rr['start'] and int(r['end_ns'])==rr['end'] and int(r['correlation'])==rr['correlationId'],'raw event:'+p.name)
  dur=(rr['end']-rr['start'])/1000;ck(float(r['duration_us'])==dur,'duration');sums[r['role']]+=dur;agg[a,r['role']][0]+=1;agg[a,r['role']][1]+=dur
  rawname=names[rr['demangledName'] if r['kind']=='kernel' else rr['nameId']];ck(rawname==r['name'],'name')
  before=None if rr['prev_end'] is None else (rr['start']-rr['prev_end'])/1000;after=None if rr['next_start'] is None else (rr['next_start']-rr['end'])/1000
  ck(r['wait_before_us']==('' if before is None else str(before)) and r['wait_after_us']==('' if after is None else str(after)),'gap');ck(r['wait_reason'].startswith('unknown;'),'cause');ck(r['observed_hbm_bytes']=='','HBM')
  if r['kind']=='kernel':
   target='bf16_tiny_o_simt_raw' if a=='B' else 'bf16_tiny_o_mma_raw';main=target in rawname;ops['operation' if main else 'flush']+=1;lanes.add((rr['deviceId'],rr['contextId'],rr['streamId']));ck(main==(ng%2==1),'alternating');ng+=1
   if main:ck([rr['gridX'],rr['gridY'],rr['gridZ']]==[128,1,1] and [rr['blockX'],rr['blockY'],rr['blockZ']]==[256 if a=='B' else 128,1,1] and rr['dynamicSharedMemory']==0,'geometry')
   else:ck('elementwise' in rawname,'flush')
   launch=[x['end'] for x in apis.get(rr['correlationId'],[]) if 'Launch' in names[x['nameId']]];q=None if not launch else (rr['start']-max(launch))/1000
   ck(r['queue_us']==('' if q is None else str(q)),'queue inference');floor=max(16795648/4.8e12*1e6,16777216/989e12*1e6) if main else 1073741824*2/4.8e12*1e6;ck(float(r['floor_us'])==floor and float(r['duration_over_floor'])==dur/floor,'descriptive floor')
   if before is not None:gaps[a][0]+=1;gaps[a][1]+=before
   if len(first)<3:first.append({k:r[k] for k in ['name','start_ns','end_ns','duration_us','wait_before_us','wait_after_us','queue_us']})
  else:na+=1
 ck(next(sqlk,None) is None and next(sqlr,None) is None,'raw omitted');ck(ops=={'operation':8192,'flush':8192} and len(lanes)==1,'trace contract');ck(load(p/'worker.log.command.json')['rc']==load(p/'export.log.command.json')['rc']==0,'profile/export rc')
 profiles.append({'profile':idx,'arm':a,'raw_counts':counts,'kernel_rows':ng,'API_rows':na,'operations':dict(ops),'lanes':list(lanes),'sum_per_replay_us':{k:v/8192 for k,v in sums.items()},'first':first});con.close()
ck(next(combined,None) is None,'extra concat')
# Independent P4 filter, all recorded samples across each replay window, bracketing and support/readback.
p4=[]
for p in sorted(P.glob('*/p4.csv')):
 d=load(p.parent/'worker.json');win=d['busy_window_epoch_ns'];rows=[];lines=[]
 for line in p.read_text().splitlines():
  f=[x.strip() for x in line.split(',')];dt=datetime.datetime.strptime(f[0],'%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=datetime.timezone.utc);ns=int(dt.timestamp()*1e9);row=[ns,int(f[1].split()[0]),int(f[2].split()[0]),int(f[3],16),int(f[4].split()[0])];rows.append(row)
  if win[0]<=ns<=win[1]:lines.append(line)
 selected=[r for r in rows if win[0]<=r[0]<=win[1]];busy=[r for r in selected if r[4]>0];record=load(p.with_suffix('.p4.json'))
 ck(p.with_suffix('.busy-window.csv').read_text()=='\n'.join(lines)+'\n','P4 exact window');ck(len(busy)==record['n_busy'] and len(selected)==record['n'] and len(busy)>=10,'P4 counts');ck(all(r[1:3]==[1830,3201] and not r[3]&0x6ec for r in busy),'P4 clocks/bits');ck(rows[0][0]<win[0] and rows[-1][0]>win[1],'P4 full bracket')
 for side in ['before','after']:
  ck((p.parent/(side+'.readback.txt')).read_text().strip()=='1830, 3201','clock readback');ck('3201, 1830' in (p.parent/(side+'.supported.txt')).read_text().splitlines(),'clock supported')
 p4.append({'dir':p.parent.name,'n':len(selected),'busy':len(busy),'max_sample_gap_ms':max((b[0]-a[0])/1e6 for a,b in zip(rows,rows[1:])),'bracket': [rows[0][0],win[0],win[1],rows[-1][0]]})
# Decode exact local_start fingerprints using the sealed small-int fingerprint algorithm, with stdlib only.
def scalarfp(i):
 h=hashlib.sha256();h.update(b'(1,)|torch.int32|4|');h.update(struct.pack('<i',i));h.update(b'|');return hashlib.sha256(h.hexdigest()[:32].encode()).hexdigest()[:32]
scalars={scalarfp(i):i for i in range(1024)}
local={}
for label in ['rplace','smallt']:
 d=load(W/(label+'-contact-v2_packet')/'warmup.json');local[label]=[{ 'arm':r['arm'],'fp':r['local_start_fp'],'decoded_int32':scalars.get(r['local_start_fp'])} for r in d['rows']]
out={'raw_inventory':{'files':nf,'bytes':nb,'origin':'review-time local fetched inventory, not original remote seal'},'profile_row_total':total,'profiles':profiles,'event_means':{a+':'+b:{'n':n,'sum_us':sm,'mean_us':sm/n} for (a,b),(n,sm) in agg.items()},'gap_means':{k:sm/n for k,(n,sm) in gaps.items()},'p4':p4,'local_start_metadata':local,'errors':errors};(S/'trace_audit.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items() if k!='p4'},indent=2));print('P4 windows',len(p4),'busy range',min(x['busy'] for x in p4),max(x['busy'] for x in p4),'maxgap_ms',max(x['max_sample_gap_ms'] for x in p4))
