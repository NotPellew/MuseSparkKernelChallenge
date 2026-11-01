# SPDX-License-Identifier: Apache-2.0
"""Source/stdlib sealing. Refuses replacement of an existing seal."""
import argparse
import hashlib
from core import HERE, ROOT, BASE, contract, need, read, sha, write


def payloads(packet):
    c = contract(packet)
    core = BASE/c['core_directory']
    need(sha(core/'ARTIFACTS.sha256') == c['core_manifest_sha256'], 'core_manifest')
    files = [p for p in HERE.glob('*.py')] + [HERE/'README.md', HERE/'BACKLOG.md', HERE/'.gitignore',
                                             HERE/'SOURCE_RESULTS.json', HERE/packet/'prereg.json']
    files += [core/'ARTIFACTS.sha256', core/'SEAL.txt']
    for line in (core/'ARTIFACTS.sha256').read_text().splitlines():
        digest,rel = line.split('  ',1)
        need(sha(core/rel)==digest,'core_payload:'+rel)
        files.append(core/rel)
    files += [ROOT/'reference.py',ROOT/'checks.py',ROOT/'dev/research/timing_table/tools/p4_validity.py']
    if packet=='I2':
        files.append(ROOT/'dev/r13_hybrid/cand_r13_hybrid_frozen.py')
    files += [BASE/'ACTUAL_RESULTS_INTAKE_20261101.json', BASE/c['brief'], ROOT/c['receipt_directory']/'build.json',
              ROOT/c['receipt_directory']/'warm.json',ROOT/c['receipt_directory']/'contact.json',ROOT/c['receipt_directory']/'final.json']
    return sorted(set(files))


def main():
    p=argparse.ArgumentParser();p.add_argument('--packet',choices=('I1','I2'),required=True);a=p.parse_args()
    c=contract(a.packet)
    need(sha(ROOT/c['fetched_binary'])==c['binary_sha256'],'fetched_binary')
    files=payloads(a.packet)
    lines=''.join(sha(f)+'  '+str(f.relative_to(ROOT))+'\n' for f in files)
    with (HERE/a.packet/'MANIFEST.sha256').open('x') as f:f.write(lines)
    manifest=HERE/a.packet/'MANIFEST.sha256'
    md5=hashlib.md5(manifest.read_bytes()).hexdigest()
    cmd=['python3',str((HERE/'entry.py').relative_to(ROOT)),'--packet',a.packet,
         '--binary',c['fetched_binary'],'--output','h200/results/bf16_graph_timing_v1_'+a.packet+'_once','--seal-md5',md5]
    write(HERE/a.packet/'SEAL.json',{'manifest_sha256':sha(manifest),
          'manifest_md5':md5,'payload_count':len(files),'runtime_command_argv':cmd,
          'inspect_command_argv':cmd+['--inspect'],'host_cap_s':c['caps']['host_s'],
          'binary_sha256':c['binary_sha256'],'binary_staging_source':c['fetched_binary'],
          'binary_sync':'root stages ONLY this exact .so plus manifest-listed files, not whole ignored results dirs',
          'status':'IMPLEMENTED_SOURCE_ONLY_REQUIRES_NEW_INDEPENDENT_EXACT_REVIEW_AND_OWNER_FINAL',
          'no_hardware_claim':True})
    print((HERE/a.packet/'SEAL.json').read_text())


if __name__=='__main__':main()
