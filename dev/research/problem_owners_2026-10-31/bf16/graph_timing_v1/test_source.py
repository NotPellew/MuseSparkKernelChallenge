# SPDX-License-Identifier: Apache-2.0
"""Explicitly SYNTHETIC control tests; no torch/numpy/native/GPU evidence."""
import copy
import datetime
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import analyze
import core
import entry


def fake(c, job):
    stage,block,arm=job
    return {'verdict':stage.upper()+'_PASS','packet':c['packet'],'stage':stage,'block':block,'arm':arm,
        'evidence':'MEASURED_H200', # Fabricated to exercise joins; never written as real evidence.
        'native_sha256':c['binary_sha256'],'mapping_before':[{'fabricated':True}],'mapping_after':[{'fabricated':True}],
        'checks':[{'phase':p,'ok':True} for p in ('eager','poisoned_graph','changed_graph','final_graph')],
        'path':{'mode':core.mode(arm),'m':c['m'],'format':c['format'],'fallback':False,
                'geometry':c['geometry'][str(core.mode(arm))],'symbol':c['symbols'][str(core.mode(arm))]},
        'l2_bytes':16,'flush_bytes':32,'sample_count':1 if stage=='warm' else c['replays'],
        'gross_graph_us':[10.0]*c['replays'],'w_sha256':'fabricated-w','x_sha256':'fabricated-x',
        'payload_sha256':'fabricated-payload','tables':[],'layout':{},'busy_window_epoch_ns':[0,1000],
        'source_requested_bytes':{'weight':100},'allocation_capacity_bytes':{'payload':100},'observed_hbm_bytes':None}


def database(path,c,arm,wrong=False):
    con=sqlite3.connect(path)
    con.executescript('''CREATE TABLE StringIds(id INTEGER,value TEXT);
    CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start INTEGER,end INTEGER,demangledName INTEGER,
    deviceId INTEGER,contextId INTEGER,streamId INTEGER,correlationId INTEGER,
    gridX INTEGER,gridY INTEGER,gridZ INTEGER,blockX INTEGER,blockY INTEGER,blockZ INTEGER,dynamicSharedMemory INTEGER);
    CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start INTEGER,end INTEGER,nameId INTEGER,globalTid INTEGER,correlationId INTEGER);''')
    symbol=c['symbols'][str(core.mode(arm))]
    con.executemany('INSERT INTO StringIds VALUES(?,?)',[(1,'wrong' if wrong else 'void '+symbol+'(args)'),
       (2,'vectorized_elementwise_kernel<add>'),(3,'cudaGraphLaunch_v10000')])
    g=c['geometry'][str(core.mode(arm))]
    smem=g.get('smem_bytes',g.get('dynamic_smem_bytes'))
    for i in range(c['replays']):
        for offset,name,grid,block,shared in [(0,2,[1,1,1],[256,1,1],0),(300,1,g['grid'],g['block'],smem)]:
            start=i*1000+offset
            con.execute('INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                        [start,start+100,name,0,1,7,i+1]+grid+block+[shared])
        con.execute('INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES(?,?,?,?,?)',[i*1000,i*1000+200,3,123,i+1])
    con.commit();con.close()


class Controls(unittest.TestCase):
    def setUp(self):
        self.c=core.contract('I1');self.c['replays']=2

    def test_all_orders_and_caps(self):
        c=self.c; jobs=core.schedule(c)
        self.assertEqual(len(jobs),23)
        self.assertEqual([j[2] for j in jobs if j[0]=='profile'],['A','B','B','A'])
        for arm in ('A','B','AA'):
            positions=[i%3 for i,j in enumerate(jobs[1:19]) if j[2]==arm]
            self.assertEqual(sorted(positions),[0,0,1,1,2,2])
        cap=c['caps']
        total=cap['warm_s']+18*cap['clean_s']+4*cap['profile_s']+4*cap['export_s']+cap['analysis_s']+90*cap['clock_s']+cap['telemetry_stop_total_s']+cap['operational_slack_s']
        self.assertEqual(total,cap['host_s'])

    def test_join_mutations(self):
        job=('clean',0,'B');r=fake(self.c,job);core.join(self.c,job,r,0)
        mutations=[('verdict','INVALID'),('packet','I2'),('arm','A'),('block',1),('evidence','SYNTHETIC'),
                   ('native_sha256','bad'),('mapping_after',[]),('sample_count',1),('gross_graph_us',[0,1]),('checks',[])]
        for key,value in mutations:
            with self.subTest(key=key):
                bad=copy.deepcopy(r);bad[key]=value
                with self.assertRaises(RuntimeError):core.join(self.c,job,bad,0)
        with self.assertRaises(RuntimeError):core.join(self.c,job,r,3)
        for key,value in [('mode',0),('format','wrong'),('fallback',True),('geometry',{}),('symbol','wrong')]:
            bad=copy.deepcopy(r);bad['path'][key]=value
            with self.assertRaises(RuntimeError):core.join(self.c,job,bad,0)

    def test_paired_verdicts_and_matches(self):
        rows=[fake(self.c,j) for j in core.schedule(self.c) if j[0]=='clean']
        for r in rows:
            if r['arm']=='B':r['gross_graph_us']=[8,8]
        self.assertEqual(core.clean_summary(self.c,rows)['verdict'],'GROSS_GRAPH_GAIN')
        for r in rows:
            if r['arm']=='AA':r['gross_graph_us']=[12,12]
        self.assertEqual(core.clean_summary(self.c,rows)['verdict'],'INCONCLUSIVE_AA')
        rows[0]['x_sha256']='unmatched'
        with self.assertRaises(RuntimeError):core.clean_summary(self.c,rows)

    def test_real_command_receipt_join_and_no_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);calls=[]
            for i,job in enumerate(core.schedule(self.c)):
                folder=root/str(i);folder.mkdir();binary=folder/'fake.so'
                def launch(cmd,log,cap):
                    calls.append(cmd)
                    if cmd[0]=='nsys' and cmd[1]=='export':
                        (folder/'trace.sqlite').write_bytes(b'FABRICATED EXPORT')
                    else:
                        r=fake(self.c,job);r['native_path']=str(binary.resolve())
                        core.write(folder/'worker.json',r)
                        if job[0]=='profile':(folder/'trace.nsys-rep').write_bytes(b'FABRICATED PROFILE')
                    return 0
                entry.run_stage(self.c,job,folder,binary,'fake-seal',launch=launch,gate=lambda *a:None)
            self.assertEqual(len(calls),27)
            self.assertEqual(sum(cmd[:2]==['nsys','profile'] for cmd in calls),4)
            folder=root/'failed';folder.mkdir()
            attempts=[]
            def fail(cmd,log,cap):
                attempts.append(cmd);core.write(folder/'worker.json',fake(self.c,('clean',0,'A')));return 124
            with self.assertRaises(RuntimeError):entry.run_stage(self.c,('clean',0,'A'),folder,root/'x.so','x',launch=fail)
            self.assertEqual(len(attempts),1)

    def test_raw_sqlite_operations_lanes_and_wrong_profile(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp);r=fake(self.c,('profile',0,'A'))
            database(d/'good.sqlite',self.c,'A')
            rows=analyze.profile_rows(d/'good.sqlite',self.c,r)
            self.assertEqual(len(rows),6)
            self.assertEqual([x['wait_before_us'] for x in rows[:4]],[None,.2,.6,.2])
            self.assertEqual(rows[1]['queue_us'],.1)
            analyze.csv_write(d/'operations.csv',rows);analyze.lanes(d/'lanes.html',rows)
            self.assertIn('unknown',(d/'operations.csv').read_text())
            self.assertEqual((d/'lanes.html').read_text().count('<rect '),4)
            database(d/'bad.sqlite',self.c,'A',wrong=True)
            with self.assertRaises(RuntimeError):analyze.profile_rows(d/'bad.sqlite',self.c,r)

    def test_actual_p4_semantics_on_fabricated_windows(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp);p=d/'p4.csv'
            p.write_text(''.join(f'2026/11/01 00:00:0{i//10}.{i%10}00, 1830 MHz, 3201 MHz, 0x0, 100 %\n' for i in range(12)))
            start=int(datetime.datetime(2026,11,1,tzinfo=datetime.timezone.utc).timestamp()*1e9)
            self.assertEqual(entry.p4_gate(self.c,p,[start,start+2_000_000_000])['verdict'],'VALID')
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'p4.csv';p.write_text('2026/11/01 00:00:00.000, 1830 MHz, 3201 MHz, 0x4, 100 %\n')
            with self.assertRaises(RuntimeError):entry.p4_gate(self.c,p,[start,start+2_000_000_000])

    def test_actual_subprocess_and_cli_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            self.assertEqual(entry.command([sys.executable,'-c','raise SystemExit(7)'],d/'rc.log',5),7)
            self.assertEqual(core.read(d/'rc.log.command.json')['rc'],7)
            for script in ('entry.py','worker.py','analyze.py'):
                r=subprocess.run([sys.executable,str(core.HERE/script),'--help'],capture_output=True,text=True)
                self.assertEqual(r.returncode,0,r.stderr)
            r=subprocess.run([sys.executable,str(core.HERE/'entry.py'),'--packet','I1','--binary',str(d/'absent.so'),
                '--output',str(d/'unused'),'--seal-md5','bad','--inspect'],capture_output=True,text=True)
            self.assertEqual(r.returncode,3)
            self.assertFalse((d/'unused').exists())
            self.assertNotIn('torch',sys.modules);self.assertNotIn('numpy',sys.modules)

    def test_reused_output_and_single_use_claim(self):
        # Exercise actual execute() refusal BEFORE GPU paths, using fabricated pins.
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp);out=d/'old';out.mkdir();(out/'keep').write_text('old')
            args=SimpleNamespace(packet='I1',seal_md5='fake',inspect=False,binary=d/'fake.so',output=out)
            with patch.object(entry,'verify',return_value='synthetic'),patch.object(entry,'sha',return_value=self.c['binary_sha256']):
                with self.assertRaises(FileExistsError):entry.execute(args,self.c)
            self.assertEqual(list(out.iterdir()),[out/'keep'])
            packet=d/'packet';(packet/'I1').mkdir(parents=True)
            (packet/'I1'/'ONCE.json').write_text('EXISTING CLAIM')
            args.output=d/'fresh'
            with patch.object(entry,'HERE',packet),patch.object(entry,'verify',return_value='synthetic'),patch.object(entry,'sha',return_value=self.c['binary_sha256']):
                with self.assertRaises(FileExistsError):entry.execute(args,self.c)
            self.assertEqual((packet/'I1'/'ONCE.json').read_text(),'EXISTING CLAIM')

    def test_supported_clock_commands_and_readback_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp);calls=[]
            def clock(cmd,log,cap):
                calls.append(cmd)
                log.write_text('3201, 1830\n' if 'supported' in str(log) else '1830, 3201\n')
                return 0
            with patch.object(entry,'command',side_effect=clock):entry.clock_read(self.c,d,'valid')
            self.assertEqual(len(calls),2)
            def bad(cmd,log,cap):
                log.write_text('3201, 1830\n' if 'supported' in str(log) else '1800, 3201\n')
                return 0
            with patch.object(entry,'command',side_effect=bad):
                with self.assertRaises(RuntimeError):entry.clock_read(self.c,d,'wrong')

    def test_i2_both_template_modes(self):
        c=core.contract('I2');c['replays']=2
        with tempfile.TemporaryDirectory() as tmp:
            for arm in ('A','B','AA'):
                r=fake(c,('profile',0,arm));core.join(c,('profile',0,arm),r,0)
                db=Path(tmp)/(arm+'.sqlite');database(db,c,arm)
                self.assertEqual(len(analyze.profile_rows(db,c,r)),6)

    def test_full_fabricated_analysis_chain_and_raw_mutation(self):
        # Full real analysis function on SYNTHETIC, tiny process/profile records.
        # No fake is accepted as actual CUDA evidence outside this temp directory.
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp);c=copy.deepcopy(self.c)
            binary=b'EXPLICITLY FABRICATED BINARY BYTES; NEVER LOADED'
            c['binary_sha256']=hashlib.sha256(binary).hexdigest()
            start=int(datetime.datetime(2026,11,1,tzinfo=datetime.timezone.utc).timestamp()*1e9)
            for index,job in enumerate(core.schedule(c)):
                stage,block,arm=job
                folder=output/f'{index:02d}-{stage}-{block}-{arm}';folder.mkdir()
                path=folder/(c['module']+'.so');path.write_bytes(binary)
                r=fake(c,job);r['native_path']=str(path.resolve());r['busy_window_epoch_ns']=[start,start+2_000_000_000]
                core.write(folder/'worker.json',r);core.write(folder/'worker.log.command.json',{'rc':0})
                if stage!='warm':
                    (folder/'p4.csv').write_text(''.join(f'2026/11/01 00:00:0{i//10}.{i%10}00, 1830 MHz, 3201 MHz, 0x0, 100 %\n' for i in range(12)))
                    entry.p4_gate(c,folder/'p4.csv',r['busy_window_epoch_ns'])
                if stage=='profile':
                    database(folder/'trace.sqlite',c,arm)
                    core.write(folder/'export.log.command.json',{'rc':0})
            with patch.object(analyze,'verify',return_value='SYNTHETIC-SEAL'):
                analyze.analyze(c,output,'synthetic')
            self.assertEqual(core.read(output/'analysis.json')['verdict'],'INCONCLUSIVE')
            self.assertEqual(core.read(output/'analysis.json')['profile_processes'],4)
            self.assertTrue((output/'time_moved.json').exists())
            # Altering raw clock data invalidates the same analysis route.
            p4=output/'01-clean-0-A'/'p4.csv'
            p4.write_text(p4.read_text().replace('1830 MHz','1800 MHz'))
            with patch.object(analyze,'verify',return_value='SYNTHETIC-SEAL'):
                with self.assertRaises(RuntimeError):analyze.analyze(c,output,'synthetic')


if __name__=='__main__':
    print('SYNTHETIC_STDLIB_CONTROLS_ONLY; no CUDA/native/accuracy/timing evidence',flush=True)
    unittest.main(verbosity=2)
