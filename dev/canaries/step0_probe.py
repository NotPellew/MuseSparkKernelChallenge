"""Step 0 (four-items plan): what runs on the local sm_120 per problem, with peak memory.
NEVER-SUBMIT. Runs each control (board file) through its own local harness in a child process, under ONE dev/gpurun job.
usage: dev/gpurun .venv-judge/bin/python dev/canaries/step0_probe.py OUTDIR
"""
import json, os, re, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PY = sys.executable
C = "h200/candidates"
CONTROLS = [  # (problem, label, harness, candidate, args)
    ("bf16_proj", "board1030_r13hybrid", "dev/harness.py", f"{C}/bf16_proj/board1030_r13hybrid/cand_r13_hybrid_frozen.py", ["--shapes", "all", "--no-time"]),
    ("attention_decode", "board1030_hard3", "problems/attention_decode/harness_ad.py", f"{C}/attention_decode/board1030_hard3/cand_vj_hard3.py", ["--set", "tests", "--graph"]),
    ("decode_layer", "board1029_v2bw4", "problems/decode_layer/local_check.py", f"{C}/decode_layer/board1029_v2bw4/cand_v2bw4.py", ["--cases", "small", "--graph"]),
    ("decode_layer", "stack10", "problems/decode_layer/local_check.py", "problems/decode_layer/stack/stack10/cand_stack10.py", ["--cases", "small", "--graph"]),
    ("moe_w4a16", "board1030_c1b", "problems/moe_w4a16/harness_local.py", f"{C}/moe_w4a16/board1030_c1b/cand_push_c1b.py", ["--shapes", "tests"]),
    ("prefill_layer", "board1030_hard2b", "problems/prefill_layer/dev_harness.py", f"{C}/prefill_layer/board1030_hard2b/cand_vj_hard2b.py", ["--cases", "tests"]),
]
CHILD = r'''
import atexit, os, runpy, sys, torch
h = sys.argv[1]; sys.argv = [h] + sys.argv[2:]
sys.path.insert(0, os.path.dirname(os.path.abspath(h))); os.chdir(os.path.dirname(os.path.abspath(h)) or ".")
def _peak():
    try:
        print("STEP0_PEAK_GB %.3f STEP0_CAP %s STEP0_DEV %s" % (torch.cuda.max_memory_reserved() / 1e9,
              torch.cuda.get_device_capability(), torch.cuda.get_device_name()), flush=True)
    except Exception as e: print("STEP0_PEAK_ERR", e, flush=True)
atexit.register(_peak)
runpy.run_path(os.path.basename(h), run_name="__main__")
'''

def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=False)
    rows = []
    for prob, label, h, cand, args in CONTROLS:
        log = os.path.join(out, f"{prob}__{label}.log")
        t0 = time.time()
        try:
            p = subprocess.run([PY, "-c", CHILD, os.path.join(ROOT, h), os.path.join(ROOT, cand), *args], cwd=ROOT,
                               capture_output=True, text=True, timeout=900)
            txt, rc = p.stdout + "\n--- stderr ---\n" + p.stderr, p.returncode
        except subprocess.TimeoutExpired as e:
            txt, rc = f"TIMEOUT 900s\n{e.stdout or ''}\n{e.stderr or ''}", "timeout"
        open(log, "x").write(txt)
        m = re.search(r"STEP0_PEAK_GB ([\d.]+)", txt)
        fb = sorted(set(re.findall(r"(?i)[^\n]*(?:fallback|sm_90a?|not supported|unsupported)[^\n]*", txt)))[:6]
        n_pass = len(re.findall(r"\bPASS\b", txt)); n_fail = len(re.findall(r"\bFAIL\b|\bERROR\b", txt))
        rows.append(dict(problem=prob, label=label, harness=h, cand=cand, args=args, rc=rc,
                         all_ok=("ALL OK" in txt) or (rc == 0 and n_fail == 0), n_pass=n_pass, n_fail=n_fail,
                         peak_gb=float(m.group(1)) if m else None, secs=round(time.time() - t0, 1),
                         path_lines=[s.strip()[:200] for s in fb], log=log))
        print(json.dumps(rows[-1]), flush=True)
    with open(os.path.join(out, "step0.json"), "x") as f:
        json.dump(rows, f, indent=1)

if __name__ == "__main__":
    main()
