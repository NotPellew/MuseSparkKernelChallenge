import json,pathlib
S=pathlib.Path(__file__).parent;diffs=json.loads((S/'config_compare.json').read_text())
for d in diffs:
 if d['key']=='argv':
  want=list(d['plan']);assert want[0]=='ROOT_PINNED_CONTAINER_PYTHON';want[0]='/opt/sglang/bin/python3';assert d['actual']==want
 else:assert d['key']=='env' and d['actual']==dict(d['plan'],CUDA_HOME='/usr/local/cuda')
p=pathlib.Path('dev/research/root_review_requests_20261101/batch0796_0811_adjudication_sol.md');text=p.read_text();old='All sixteen host_receipt.json files equal their copies in W/BATCH_DONE.json.';new=old+' The per-job configurations match the selected plan except the declared root interpreter placeholder resolved to /opt/sglang/bin/python3 for I0 and CUDA_HOME=/usr/local/cuda added throughout; the physical CUDA13.0 alias/runtime admission is recorded in C/runtime_probe.log and final_quiescent_preflight.log (scratch/config_compare.json).';assert old in text;p.write_text(text.replace(old,new))
for name in ['audit.json','trace_audit.json','scientific_audit.json']:assert json.loads((S/name).read_text())['errors']==[]
assert len(text.split())>3000
print('REPORT_AND_FINAL_AUDIT_CONSISTENT; CONFIG_DIFFERENCES_ONLY_DECLARED_RUNTIME_BINDINGS')
