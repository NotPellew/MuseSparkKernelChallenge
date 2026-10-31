"""Step 0, one control per dev/gpurun job (an OOM kill then only loses that control). NEVER-SUBMIT.
usage: [OKC_MEM=..] dev/gpurun .venv-judge/bin/python dev/canaries/step0_one.py LABEL OUTDIR [extra harness args...]"""
import json, os, re, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import step0_probe as s0

label, out, extra = sys.argv[1], sys.argv[2], sys.argv[3:]
os.makedirs(out, exist_ok=True)
(prob, _, h, cand, args), = [c for c in s0.CONTROLS if c[1] == label]
args = extra or args
tag = f"{prob}__{label}" + ("__" + re.sub(r"[^A-Za-z0-9]+", "_", " ".join(extra)) if extra else "")
log, js = os.path.join(out, tag + ".log"), os.path.join(out, tag + ".json")
assert not os.path.exists(log) and not os.path.exists(js), "exists: " + log
t0 = time.time()
try:
    p = subprocess.run([sys.executable, "-c", s0.CHILD, os.path.join(s0.ROOT, h), os.path.join(s0.ROOT, cand), *args],
                       cwd=s0.ROOT, capture_output=True, text=True, timeout=1500)
    txt, rc = p.stdout + "\n--- stderr ---\n" + p.stderr, p.returncode
except subprocess.TimeoutExpired as e:
    txt, rc = f"TIMEOUT\n{e.stdout or ''}\n{e.stderr or ''}", "timeout"
open(log, "x").write(txt)
m = re.search(r"STEP0_PEAK_GB ([\d.]+)", txt)
fb = sorted(set(s.strip()[:200] for s in re.findall(r"(?i)[^\n]*(?:fallback|not supported|unsupported|Error)[^\n]*", txt)))[:8]
row = dict(problem=prob, label=label, harness=h, cand=cand, args=args, rc=rc, all_ok=("ALL OK" in txt) and rc == 0,
           n_pass=len(re.findall(r"\bPASS\b", txt)), n_fail=len(re.findall(r"\bFAIL\b|\bERROR\b", txt)),
           peak_gpu_gb=float(m.group(1)) if m else None, secs=round(time.time() - t0, 1), notes=fb, log=log)
open(js, "x").write(json.dumps(row, indent=1))
print(json.dumps(row))
