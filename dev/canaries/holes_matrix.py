"""NEVER-SUBMIT. Four-items item 1 part A: run each local harness AS IS on dev/canaries/canary.py (kinds C1-C6, P1).
A canary that ends in "ALL OK" / rc 0 is a HOLE in that harness. One dev/gpurun job per problem:
  dev/gpurun .venv-judge/bin/python dev/canaries/holes_matrix.py PROBLEM BASE OUT.json [KINDS]"""
import json, os, re, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CAN = os.path.join(ROOT, "dev/canaries/canary.py")
HARN = {"bf16_proj": ("dev/harness.py", ["--shapes", "tests", "--no-time"]),
        "attention_decode": ("problems/attention_decode/harness_ad.py", ["--set", "tests", "--graph"]),
        "decode_layer": ("problems/decode_layer/local_check.py", ["--cases", "small", "--graph"]),
        "moe_w4a16": ("problems/moe_w4a16/harness_local.py", ["--shapes", "tests"]),
        "prefill_layer": ("problems/prefill_layer/dev_harness.py", ["--cases", "small"])}
prob, base, out = sys.argv[1], os.path.abspath(sys.argv[2]), sys.argv[3]
kinds = (sys.argv[4] if len(sys.argv) > 4 else "P1,C1,C2,C3,C4,C5,C6").split(",")
assert not os.path.exists(out), "exists: " + out
h, args = HARN[prob]
rows = []
for k in kinds:
    env = dict(os.environ, OKC_CANARY_KIND=k, OKC_CANARY_BASE=base)
    t0 = time.time()
    try:
        p = subprocess.run([sys.executable, os.path.join(ROOT, h), CAN, *args], cwd=ROOT, env=env,
                           capture_output=True, text=True, timeout=1200)
        txt, rc = p.stdout + "\n" + p.stderr, p.returncode
    except subprocess.TimeoutExpired as e:
        txt, rc = f"TIMEOUT {e.stdout or ''} {e.stderr or ''}", "timeout"
    allok = ("ALL OK" in txt) and rc == 0
    fails = [l.strip()[:220] for l in txt.splitlines() if re.search(r"\bFAIL|ERROR|Error|mismatch|nan", l)][:6]
    row = dict(problem=prob, kind=k, harness=h, args=args, rc=rc, all_ok=allok,
               verdict=("PASS" if allok else "FAIL") if k == "P1" else ("HOLE" if allok else "CAUGHT"),
               evidence=fails, secs=round(time.time() - t0, 1))
    rows.append(row)
    print(json.dumps(row)[:900], flush=True)
with open(out, "x") as f:
    json.dump(dict(problem=prob, base=base, rows=rows), f, indent=1)
