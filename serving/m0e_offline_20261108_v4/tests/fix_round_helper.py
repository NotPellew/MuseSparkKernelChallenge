"""Create complete CPU disk fixtures; expected verdicts belong to the caller's rule text."""
import json

def complete(packet,records,out):
 for n,r in records.items(): (out/(n+'.json')).write_text(json.dumps(r)); (out/(n+'.rc')).write_text('0')
 proof=json.loads((packet/'tests/out/device_code_proof.json').read_text())
 (out/'warm.json').write_text(json.dumps({'builds':[dict(family=f,defines=b['defines'],name=b['name']) for f,r in proof['builds'].items() for b in r['builds']]}))
 (out/'warm.rc').write_text('0')
 (out/'cleanup_receipt.json').write_text(json.dumps(dict(container_absent=True,scratch_absent=True)))
