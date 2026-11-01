# SPDX-License-Identifier: Apache-2.0
"""Root-executed packet entry; no SSH/queue/build/clock mutation/host teardown."""
import argparse
import datetime
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
from core import HERE, ROOT, contract, join, module, need, read, schedule, sha, verify, write

QUERY = 'timestamp,clocks.sm,clocks.mem,clocks_event_reasons.active,utilization.gpu'
_P4 = None


def command(cmd, log, cap):
    with Path(log).open('x') as f:
        proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, start_new_session=True,
                                env=dict(os.environ, TZ='UTC', MAX_JOBS='1'))
        try:
            rc = proc.wait(timeout=cap)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            rc = 124
    write(str(log)+'.command.json', {'argv': list(map(str,cmd)), 'cap_s': cap, 'rc': rc})
    return rc


def clock_read(c, output, label):
    cmd = ['nvidia-smi','-i','0','--query-supported-clocks=memory,graphics','--format=csv,noheader,nounits']
    need(command(cmd, output/(label+'.supported.txt'), c['caps']['clock_s']) == 0, 'supported_clock_query')
    pairs = [tuple(map(int,line.replace(' ','').split(',')))
             for line in (output/(label+'.supported.txt')).read_text().splitlines() if line.strip()]
    sm, mem = c['clock_mhz']
    need((mem,sm) in pairs and sm != 1980, 'unsupported_clock_pair')
    cmd = ['nvidia-smi','-i','0','--query-gpu=clocks.sm,clocks.mem','--format=csv,noheader,nounits']
    need(command(cmd, output/(label+'.readback.txt'), c['caps']['clock_s']) == 0, 'readback_rc')
    actual = [int(v.strip()) for v in (output/(label+'.readback.txt')).read_text().strip().split(',')]
    need(actual == c['clock_mhz'], 'clock_readback_mismatch')


def p4_gate(c, log, window, persist=True):
    """Use exact pinned P4 semantics, only samples inside this worker's replay window."""
    lines = []
    for line in log.read_text().splitlines():
        first = line.split(',')[0].strip()
        try:
            dt = datetime.datetime.strptime(first, '%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=datetime.timezone.utc)
        except ValueError:
            continue
        ns = int(dt.timestamp()*1e9)
        if window[0] <= ns <= window[1]:
            lines.append(line)
    filtered = log.with_suffix('.busy-window.csv')
    text = '\n'.join(lines)+'\n'
    if persist:
        with filtered.open('x') as f:f.write(text)
    else:
        need(filtered.read_text() == text, 'P4_window_changed')
    global _P4
    if _P4 is None:
        _P4 = module('graph_p4_validity', ROOT/'dev/research/timing_table/tools/p4_validity.py')
    result = _P4.verdict(filtered)
    if persist:write(log.with_suffix('.p4.json'), result)
    need(result['verdict'] == 'VALID', 'P4:'+result['verdict'])
    need([result['sm_min'],result['mem_min']] == c['clock_mhz'], 'P4_readback')
    return result


def worker_command(c, job, binary, receipt, seal):
    stage, block, arm = job
    return [sys.executable, str(HERE/'worker.py'), '--packet', c['packet'], '--stage', stage,
            '--block', str(block), '--arm', arm, '--binary', str(binary), '--receipt', str(receipt), '--seal-md5', seal]


def run_stage(c, job, folder, binary, seal, launch=command, gate=p4_gate):
    """Real command/semantic join. Tests inject fabricated subprocess/clock records."""
    stage, _, _ = job
    receipt = folder/'worker.json'
    cmd = worker_command(c,job,binary,receipt,seal)
    if stage == 'profile':
        cmd = ['nsys','profile','--trace=cuda','--sample=none','--cpuctxsw=none',
               '--cuda-graph-trace=node','--capture-range=cudaProfilerApi','--capture-range-end=stop',
               '--output='+str(folder/'trace')] + cmd
    rc = launch(cmd, folder/'worker.log', c['caps'][stage+'_s'])
    row = read(receipt)
    join(c,job,row,rc)
    need(Path(row['native_path']).resolve() == binary.resolve(), 'actual_load_path')
    if stage != 'warm':
        gate(c, folder/'p4.csv', row['busy_window_epoch_ns'])
    if stage == 'profile':
        need((folder/'trace.nsys-rep').is_file() and (folder/'trace.nsys-rep').stat().st_size > 0, 'missing_nsys')
        rc = launch(['nsys','export','--type=sqlite','--output='+str(folder/'trace.sqlite'),
                     str(folder/'trace.nsys-rep')], folder/'export.log', c['caps']['export_s'])
        need(rc == 0 and (folder/'trace.sqlite').is_file() and (folder/'trace.sqlite').stat().st_size > 0, 'missing_export')
    return row


def execute(a, c):
    seal_sha = verify(a.packet,a.seal_md5)
    if a.inspect:
        need(sha(a.binary) == c['binary_sha256'], 'staged_binary_hash')
        print(__import__('json').dumps({'verdict':'INSPECT_ONLY','seal_sha256':seal_sha,
             'schedule':schedule(c),'caps':c['caps'],'counts':c['counts'],'no_native_load':True}))
        return
    need(sha(a.binary) == c['binary_sha256'], 'staged_binary_hash')
    a.output.mkdir(parents=True, exist_ok=False)
    a.output_created = True
    # One attempt per seal. No auto-clear, retry or same-seal result-dir renaming.
    write(HERE/a.packet/'ONCE.json', {'seal_sha256':seal_sha, 'output':str(a.output.resolve())})
    write(a.output/'intent.json', {'packet':a.packet,'manifest_md5':a.seal_md5,'manifest_sha256':seal_sha,
          'binary_sha256':sha(a.binary),'counts':c['counts'],'caps':c['caps'],'schedule':schedule(c)})
    clock_read(c,a.output,'initial')
    rows = []
    for index, job in enumerate(schedule(c)):
        stage, block, arm = job
        folder = a.output/f'{index:02d}-{stage}-{block}-{arm}'
        folder.mkdir()
        # Each process loads its own exact-byte copy with its required PyInit stem.
        binary = folder/(c['module']+'.so')
        shutil.copyfile(a.binary,binary)
        need(sha(binary) == c['binary_sha256'], 'copy_hash')
        monitor = None
        try:
            if stage != 'warm':
                clock_read(c,folder,'before')
                log = (folder/'p4.csv').open('x')
                monitor = subprocess.Popen(['nvidia-smi','-i','0','--query-gpu='+QUERY,
                    '--format=csv,noheader','-lms','100'],stdout=log,stderr=subprocess.STDOUT,
                    env=dict(os.environ,TZ='UTC'), start_new_session=True)
            # Close telemetry before validating/exporting via the callback.
            def gate(cc, path, window):
                need(monitor.poll() is None, 'P4_logger_died')
                monitor.terminate(); need(monitor.wait(timeout=5) in (0,-15), 'P4_logger_rc')
                log.close()
                result = p4_gate(cc,path,window)
                clock_read(cc,folder,'after')
                return result
            row = run_stage(c,job,folder,binary,a.seal_md5,gate=gate)
            rows.append(row)
        finally:
            if monitor is not None:
                if monitor.poll() is None:
                    monitor.kill(); monitor.wait(timeout=5)
                log.close()
        verify(a.packet,a.seal_md5)
    # Analysis is a distinct bounded stdlib process. No GPU/native imports.
    cmd = [sys.executable,str(HERE/'analyze.py'),'--packet',a.packet,'--output',str(a.output),'--seal-md5',a.seal_md5]
    need(command(cmd,a.output/'analysis.log',c['caps']['analysis_s']) == 0, 'analysis_rc')
    final = read(a.output/'analysis.json')
    need(final['verdict'] in c['verdicts'], 'analysis_verdict')
    verify(a.packet,a.seal_md5)
    write(a.output/'final.json',final)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--packet',required=True,choices=('I1','I2'))
    p.add_argument('--binary',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--seal-md5',required=True)
    p.add_argument('--inspect',action='store_true')
    a = p.parse_args(); a.binary=a.binary.resolve(); a.output=a.output.resolve()
    try:
        execute(a,contract(a.packet))
        if not a.inspect:
            print(a.packet+' GRAPH_TIMING VERDICT '+read(a.output/'final.json')['verdict'])
        return 0
    except Exception as exc:
        # Never overwrite an old receipt, even on a refused reused directory.
        if getattr(a,'output_created',False) and not (a.output/'final.json').exists():
            write(a.output/'final.json',{'verdict':'INVALID','error_type':type(exc).__name__,'error':str(exc)[:1200]})
        print(a.packet+' GRAPH_TIMING VERDICT INVALID '+type(exc).__name__)
        return 3


if __name__ == '__main__':
    raise SystemExit(main())
