"""Local sequencer for an ALREADY RUNNING, root-preflighted H200 VM. No VM start.

Required --context JSON: canary_receipt (absolute VM HOST path), canary_sha256,
container_id (full 64 hex), container_python (absolute executable inside that
container), cuda_home (verified absolute container CUDA directory). Root owns
recovery-first, fresh live canary, source sync, clock checks and start/hour.
Every plan job is explicit and attempted once. Exit codes are operational facts,
never scientific acceptance. Receipt recovery is outside experimental budgets.
Optional --append-plan must exist before launch; atomically publish full snapshots.
Root/operator MUST independently review and stage exact sources and caps BEFORE
publication. This driver admits no READY files and waits for no future work.
"""
import argparse
import datetime
from decimal import Decimal
import fcntl
import hashlib
import json
from pathlib import Path
import re
import subprocess

ROOT = Path('/home/yannic/Documents/Repos/MuseSparkKernelChallenge')
REMOTE = '/home/okc/MuseSparkKernelChallenge'
SSH = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', 'okc-h200p']
NEBIUS = '/home/yannic/.nebius/bin/nebius'
GUARD = 'h200/batches/testfirst_timing_adapter_20261101/testfirst_host_queued_timing_v1.py'
GUARD_MD5 = '59cd12fcdd471baaa0df4ae087055e21'


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def need(value, message):
    if not value:
        raise ValueError(message)


def safe_path(value, absolute=False):
    need(type(value) is str and re.fullmatch(r'[A-Za-z0-9_./-]+', value)
         and '..' not in value.split('/') and value.startswith('/') == absolute,
         'unsafe path')
    return value


def invoke(argv, cap=30, data=None, log=None):
    return subprocess.run(argv, input=data, stdout=log or subprocess.PIPE,
                          stderr=subprocess.STDOUT if log else subprocess.PIPE,
                          timeout=cap, cwd=ROOT, check=False)


def checked(argv, **kw):
    p = invoke(argv, **kw)
    need(p.returncode == 0, 'command failed rc=' + str(p.returncode))
    return p.stdout


def save(path, data):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2) + '\n')
    temporary.replace(path)


def price():
    data = json.loads(checked([NEBIUS, '--profile', 'okc-vm-control', 'billing',
                              'v1alpha1', 'spot-price', 'list', '--format', 'json']))
    selected = [x for x in data['items'] if x.get('region') == 'eu-north1'
                and x.get('compute_instance', {}).get('platform') == 'gpu-h200-sxm']
    need(len(selected) == 1, 'ambiguous or missing spot quote')
    value = Decimal(str(selected[0]['price']['value']))
    need(value.is_finite() and value >= 0, 'invalid spot quote')
    return {'queried_utc': now(), 'usd_per_gpu_h': str(value)}


def fetch(remote, target, allow_absent=False):
    try:
        if allow_absent:
            state = invoke([*SSH, 'sudo', '-n', 'test', '-d', remote], cap=15).returncode
            if state == 1:
                return 'ABSENT_CONFIRMED'
            if state != 0:
                return 'EXISTENCE_UNKNOWN_RC_' + str(state)
        target.mkdir(parents=True, exist_ok=True)
        return invoke(['rsync', '-a', '--rsync-path=sudo -n rsync',
                       '-e', 'ssh -o BatchMode=yes -o ConnectTimeout=10',
                       'okc-h200p:' + remote + '/', str(target) + '/'], cap=120).returncode
    except subprocess.TimeoutExpired:
        return 'TIMEOUT'


def extend_plan(plan, path):
    def unique_object(pairs):
        obj = dict(pairs)
        need(len(obj) == len(pairs), 'duplicate append-plan key')
        return obj
    candidate = json.loads(Path(path).read_text(), object_pairs_hook=unique_object)
    exact = lambda obj: json.dumps(obj, sort_keys=True, allow_nan=False)
    exact(candidate)  # reject non-finite JSON numbers anywhere, including new jobs
    need(type(candidate) is dict and type(candidate.get('jobs')) is list, 'invalid append plan')
    need(exact({k: v for k, v in candidate.items() if k != 'jobs'}) ==
         exact({k: v for k, v in plan.items() if k != 'jobs'}) and
         exact(candidate['jobs'][:len(plan['jobs'])]) == exact(plan['jobs']),
         'append plan changed accepted prefix/properties')
    for job in candidate['jobs']:
        need(type(job) is dict and all(type(job.get(k)) is t for k, t in (
             ('label', str), ('out', str), ('manifest', str), ('manifest_md5', str),
             ('argv', list), ('limit_s', int))), 'malformed append job')
    for key in ('label', 'out'):
        need(len({j[key] for j in candidate['jobs']}) == len(candidate['jobs']),
             'duplicate/invalid append job ' + key)
    return candidate


def window_run(plan_path, window, context_path, guard_path, append_plan_path=None):
    window = safe_path(window)
    need(window.startswith('h200/results/'), 'window must be under h200/results')
    lock = open(ROOT / 'h200/results/.testfirst_window.lock', 'a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    local = ROOT / window
    local.mkdir(parents=True, exist_ok=False)  # never reuse a window
    report = {'started_utc': now(), 'rows': [], 'scientific_status':
              'NEEDS_PACKET_RECEIPT_ANALYSIS', 'stop_rc': None}
    try:
        context = json.loads(Path(context_path).read_text())
        for key in ('canary_receipt', 'container_python', 'cuda_home'):
            safe_path(context[key], absolute=True)
        for key in ('canary_sha256', 'container_id'):
            need(re.fullmatch('[a-f0-9]{64}', context[key]), 'invalid ' + key)
        guard = Path(guard_path).read_bytes()
        need(hashlib.md5(guard).hexdigest() == GUARD_MD5, 'queued guard changed')
        plan = json.loads(Path(plan_path).read_text())
        labels, outputs, failed_groups = set(), set(), set()
        remote_window = REMOTE + '/' + window
        checked([*SSH, 'sudo', '-n', 'mkdir', '--', remote_window])
        index = 0
        while True:
            if append_plan_path is not None:
                plan = extend_plan(plan, append_plan_path)
            if index == len(plan['jobs']):
                break
            job = plan['jobs'][index]
            index += 1
            row = {'label': job['label'], 'scientific_status': 'NEEDS_PACKET_RECEIPT_ANALYSIS'}
            report['rows'].append(row)
            group = job.get('group', job['label'])
            if group in failed_groups:
                row['operational_status'] = 'SKIPPED_DEPENDENT_GROUP'
                continue
            need(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,23}', job['label']), 'bad label')
            safe_path(job['manifest']); safe_path(job['out'])
            need(job['out'].startswith('h200/results/') and job['out'] != plan.get('recover_first')
                 and 'bf16_i1' not in job['out'].lower(), 'original BF16 I1 is recovery only')
            need(job['label'] not in labels and job['out'] not in outputs, 'duplicate job/output')
            labels.add(job['label']); outputs.add(job['out'])
            manifest = (ROOT / job['manifest']).resolve(strict=True)
            need(manifest.is_relative_to(ROOT) and hashlib.md5(manifest.read_bytes()).hexdigest()
                 == job['manifest_md5'], 'local manifest MD5 mismatch')
            need(type(job['limit_s']) is int and 30 <= job['limit_s'] <= 7200, 'bad budget')
            row['price'] = price()
            need(Decimal(row['price']['usd_per_gpu_h']) < 2, 'spot price >= 2: batch held')
            cid = context['container_id']
            state = checked([*SSH, 'sudo', '-n', 'docker', 'inspect',
                             '--format={{.State.Running}}', cid]).strip()
            need(state in (b'true', b'false'), 'unknown container state')
            if state == b'false':
                checked([*SSH, 'sudo', '-n', 'docker', 'start', cid])
            host_dir = remote_window + '/' + job['label'] + '_host'
            cfg = {**job, 'repo': REMOTE, 'host_receipt_dir': host_dir,
                   'canary_receipt': context['canary_receipt'], 'canary_sha256': context['canary_sha256']}
            cfg['argv'] = [context['container_python'] if a == 'ROOT_PINNED_CONTAINER_PYTHON'
                           else a for a in job['argv']]
            cfg['env'] = {**job.get('env', {}), 'CUDA_HOME': context['cuda_home']}
            cfg_bytes = (json.dumps(cfg, indent=2) + '\n').encode()
            cfg_remote = remote_window + '/' + job['label'] + '.json'
            (local / (job['label'] + '.json')).write_bytes(cfg_bytes)
            checked([*SSH, 'sudo', '-n', 'tee', '--', cfg_remote], data=cfg_bytes)
            row['guard_ssh_rc'] = 'UNKNOWN'
            try:
                with (local / (job['label'] + '.ssh.log')).open('wb') as log:
                    row['guard_ssh_rc'] = invoke([*SSH, 'sudo', '-n', 'python3', '-', cfg_remote],
                                                cap=job['limit_s'] + 30, data=guard, log=log).returncode
            except subprocess.TimeoutExpired:
                row['guard_ssh_rc'] = 'TIMEOUT'
            finally:
                row['recovery_kind'] = 'POST_EXPERIMENT_TRANSFER_NOT_GPU_BUDGET'
                row['host_fetch_rc'] = fetch(host_dir, local / (job['label'] + '_host'))
                row['packet_fetch_rc'] = fetch(REMOTE + '/' + job['out'], local / (job['label'] + '_packet'), allow_absent=True)
                save(local / 'BATCH_PROGRESS.json', report)
            receipt = json.loads((local / (job['label'] + '_host/host_receipt.json')).read_text())
            row['host_receipt'] = receipt
            need(row['guard_ssh_rc'] in (0, 3) and row['host_fetch_rc'] == 0
                 and row['packet_fetch_rc'] in (0, 'ABSENT_CONFIRMED'), 'transport ambiguity: recover, never resubmit')
            need(receipt.get('config_sha256') == hashlib.sha256(cfg_bytes).hexdigest()
                 and receipt.get('container_id') == cid and receipt.get('canary_sha256') == context['canary_sha256']
                 and receipt.get('container_stopped') is True
                 and receipt.get('queue_submission_uncertain') is False
                 and receipt.get('queue_state') in ('done', 'failed', 'cancelled'), 'unknown cleanup/submission')
            need(row['packet_fetch_rc'] != 'ABSENT_CONFIRMED' or row['guard_ssh_rc'] != 0
                 or receipt.get('inner_client_rc') != 0, 'successful packet missing output')
            row['operational_status'] = 'CONTAINED_PACKET_FINISHED_REQUIRES_ANALYSIS'
            if row['guard_ssh_rc'] != 0 or receipt.get('inner_client_rc') != 0:
                failed_groups.add(group)
            save(local / 'BATCH_PROGRESS.json', report)
        report['operational_status'] = 'EXPLICIT_PLAN_EXHAUSTED'
    except BaseException as error:
        report['operational_status'] = 'ABORTED_RECOVERY_REQUIRED'
        report['error'] = type(error).__name__ + ': ' + str(error)
    finally:
        (ROOT / 'h200/HOLD_START').touch()
        already_stopped = False
        try:
            state = invoke(['bash', 'h200/vmctl.sh', 'status'])
            report['vm_status_rc'] = state.returncode
            already_stopped = state.returncode == 0 and state.stdout.split()[:2] == [b'state', b'STOPPED']
        except BaseException as error:
            report['vm_status_error'] = type(error).__name__
        try:
            if already_stopped:
                report['stop_status'] = 'API_ALREADY_STOPPED'
            else:
                report['stop_rc'] = invoke(['bash', 'h200/vmctl.sh', 'stop'], cap=60).returncode
        except BaseException as error:
            report['stop_error'] = type(error).__name__
        report['finished_utc'] = now()
        save(local / 'BATCH_DONE.json', report)
        lock.close()
    return 0 if report['operational_status'] == 'EXPLICIT_PLAN_EXHAUSTED' and report.get('stop_error') is None and report['stop_rc'] in (0, None) else 3


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--append-plan', help='operator-published full append-only plan snapshot')
    parser.add_argument('--window', required=True)
    parser.add_argument('--context', required=True)
    parser.add_argument('--guard', default=str(ROOT / GUARD))
    args = parser.parse_args()
    raise SystemExit(window_run(args.plan, args.window, args.context, args.guard, args.append_plan))
