exec(compile(open('/tmp/realprobe_sol_adversarial.py').read().split("run('provided_positive")[0],'/tmp/realprobe_sol_adversarial.py','exec'))
def oom(d):
 def f(r):
  r.update(verdict='FAIL',build_failure_ranks=[])
  r['ranks'][0].update(verdict='NOT FAST',path='FALLBACK',give_up=[],forwards=[],reason='[fast-moe m0d] experts@0: stock Marlin (OutOfMemoryError: CUDA out of memory)',log=['[fast-moe m0d] experts@0: stock Marlin (OutOfMemoryError: CUDA out of memory)'])
 mutate(d,'q5build',f)
run('producer_consistent_q5_oom_fallback',oom,True)
print(json.dumps(results,indent=1))
