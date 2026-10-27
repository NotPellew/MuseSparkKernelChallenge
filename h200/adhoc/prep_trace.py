"""Where does prepare() spend its time? Imports a candidate, builds the judge weights the way the replica does, and
runs prepare() with a faulthandler stack dump every 15 s plus a wall-clock line per dump (2026-10-27 rental: the
decode board file's warm T1 took 220 s inside the replica vs ~1.5 s on the judge).
usage: python3 h200/adhoc/prep_trace.py <candidate.py> <problem>"""
import faulthandler, os, sys, time
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, H)
import replica_core as rc
cand, problem = sys.argv[1], sys.argv[2]
prob = rc.Problem(problem)
t0 = time.time()
w = prob.make_weights(prob.scored())
print(f"[trace] weights {time.time()-t0:.1f}s", flush=True)
faulthandler.dump_traceback_later(15, repeat=True, file=sys.stdout)
t0 = time.time()
side = rc.Side("cand", rc.Path(cand), "submission", prob, w, rc.sandbox_dir("okc_trace_"), clone_weights=False)
faulthandler.cancel_dump_traceback_later()
print(f"[trace] import {side.import_s:.1f}s prepare {side.prepare_s:.1f}s total {time.time()-t0:.1f}s", flush=True)
