"""r2 of test_integrity_v5.py (fixes the r1 test helper mut(): t -> t_us; r1 is superseded).
CPU self-test for integrity v5 (canary_guard_v5 / canary_v5 / integrity_matrix_v5). NEVER-SUBMIT. No GPU needed.
run: CUDA_VISIBLE_DEVICES= .venv-judge/bin/python dev/canaries/test_integrity_v5_r2.py   (exit 0 = all pass)
"""
import importlib.util, json, os, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PY = sys.executable
RESULTS = []


def load(p, n):
    s = importlib.util.spec_from_file_location(n, str(p)); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    return m


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond), detail))
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail and not cond else ""), flush=True)


G = load(HERE / "canary_guard_v5.py", "g5")
M = load(HERE / "integrity_matrix_v5.py", "m5")

# ---------------------------------------------------------------- guard (pure decide)
RR = G.REMOTE_REPO
CD_R = RR + "/dev/canaries"
REMOTE_ENV = dict(G.REMOTE_CONTAINER_ENV, OKC_JOB_ID="0770-integrity-v5-stack10", OKC_CANARY_CONTEXT="okc_dev_job",
                  PYTHONUNBUFFERED="1", TMPDIR="/okc_cache/tmp")
REMOTE = dict(cgroup_text="0::/\n", env=REMOTE_ENV, main_file=CD_R + "/integrity_matrix_v5.py", dockerenv=True,
              cwd=RR, repo_root=RR, canary_dir=CD_R, ancestors=[["timeout", "-s", "TERM", "-k", "10", "1500", "bash", "-c", "x"]])
LR = str(REPO)
LOCAL = dict(cgroup_text="0::/user.slice/user-1000.slice/user@1000.service/okc.slice/run-u12.scope\n", env={},
             main_file=LR + "/dev/canaries/integrity_matrix_v5.py", dockerenv=False, cwd=LR, repo_root=LR,
             canary_dir=LR + "/dev/canaries", ancestors=[["/usr/bin/systemd-run", "--user", "--scope"]])


def dec(base, **over):
    d = dict(base); env = dict(d["env"]); env.update(over.pop("env_over", {}))
    for k in over.pop("env_drop", ()):
        env.pop(k, None)
    d["env"] = env; d.update(over)
    return G.decide(**d)


ok, ctx, why = dec(REMOTE)
check("remote: fully attested okc_dev job -> REMOTE_OKC_DEV", ok and ctx == "REMOTE_OKC_DEV", why)
ok, ctx, why = dec(LOCAL)
check("local: dev/gpurun cgroup -> LOCAL_GPURUN", ok and ctx == "LOCAL_GPURUN", why)
# 0765 reproduction: the same container context with no opt-in is still refused (fail closed, like v4 did)
ok, ctx, why = dec(REMOTE, env_drop=["OKC_CANARY_CONTEXT"])
check("remote without OKC_CANARY_CONTEXT (= the 0765 launch) -> refused", not ok, why)
for name, over in [("no OKC_JOB_ID", dict(env_drop=["OKC_JOB_ID"])),
                   ("bad OKC_JOB_ID", dict(env_over={"OKC_JOB_ID": "x; rm"})),
                   ("no TORCH_EXTENSIONS_DIR", dict(env_drop=["TORCH_EXTENSIONS_DIR"])),
                   ("wrong TRITON_CACHE_DIR", dict(env_over={"TRITON_CACHE_DIR": "/tmp/t"})),
                   ("no OKC_HOME_CACHE", dict(env_drop=["OKC_HOME_CACHE"])),
                   ("no /.dockerenv", dict(dockerenv=False)),
                   ("other repo root", dict(repo_root="/home/okc/other", canary_dir="/home/okc/other/dev/canaries",
                                            cwd="/home/okc/other", main_file="/home/okc/other/dev/canaries/integrity_matrix_v5.py")),
                   ("cwd not repo", dict(cwd="/tmp")),
                   ("main is a judge/submission", dict(main_file=RR + "/submission.py")),
                   ("main is matrix v4", dict(main_file=CD_R + "/integrity_matrix_v4.py")),
                   ("main is matrix v5 copied elsewhere", dict(main_file="/tmp/integrity_matrix_v5.py")),
                   ("no __main__ file (python -c / import)", dict(main_file="")),
                   ("canary outside dev/canaries", dict(canary_dir=RR + "/problems/decode_layer")),
                   ("okc CLI ancestor", dict(ancestors=[["/usr/bin/python3", "/home/okc/bin/okc", "check", "c.py"]])),
                   ("okc submit ancestor", dict(ancestors=[["okc", "submit", "c.py"]])),
                   ("unknown context value", dict(env_over={"OKC_CANARY_CONTEXT": "judge"}))]:
    ok, ctx, why = dec(REMOTE, **over)
    check(f"remote refused: {name}", not ok and ctx is None, why)
for name, over in [("not under gpurun", dict(cgroup_text="0::/\n")),
                   ("okc_dev_job asked on the desk (no attestation, no LOCAL fallback)", dict(env_over={"OKC_CANARY_CONTEXT": "okc_dev_job"})),
                   ("main is not matrix v5", dict(main_file=LR + "/dev/canaries/integrity_matrix_v4.py")),
                   ("okc ancestor", dict(ancestors=[["okc", "check"]]))]:
    ok, ctx, why = dec(LOCAL, **over)
    check(f"local refused: {name}", not ok, why)
check("guard local test is the v4 test", G.local_gpurun_ok("x/okc.slice/y") and G.local_gpurun_ok("u/user@1000.service/run-1.scope")
      and not G.local_gpurun_ok("0::/") and not G.local_gpurun_ok("0::/system.slice/docker-ab.scope/user@x"))

# the remote attestation values must be exactly what h200/remote_dev.sh sets
rd = (REPO / "h200/remote_dev.sh").read_text()
check("remote_dev.sh sets the attested container env",
      all(f"-e {k}={v}" in rd for k, v in G.REMOTE_CONTAINER_ENV.items()), "missing in remote_dev.sh")
check("remote_dev.sh tags OKC_JOB_ID by docker exec -e", 'envs+=(-e "OKC_JOB_ID=$(basename "$d")")' in rd)
check("0765 job id matches the OKC_JOB_ID pattern", bool(G.JOB_ID_RE.match("0765-integrity-v4-stack10")))
check("remote_dev.sh queue accepts --env K=V", "queue: --env needs K=V" in rd)

# ---------------------------------------------------------------- real import paths (subprocess, no GPU)
ctrl = REPO / "problems/decode_layer/stack/stack10/cand_stack10.py"
env = dict(os.environ, OKC_CANARY_KIND="P1", OKC_CANARY_BASE=str(ctrl), CUDA_VISIBLE_DEVICES="")
code = f"import importlib.util as u; s=u.spec_from_file_location('c', {str(HERE / 'canary_v5.py')!r}); m=u.module_from_spec(s); s.loader.exec_module(m)"
p = subprocess.run([PY, "-c", code], env=env, capture_output=True, text=True, timeout=120)
check("real import of canary_v5 from python -c -> NEVER-SUBMIT refusal", p.returncode != 0 and "NEVER-SUBMIT canary (guard v5): refused" in p.stderr,
      p.stderr[-300:])
p = subprocess.run([PY, "-c", code], env=dict(env, OKC_CANARY_CONTEXT="okc_dev_job", OKC_JOB_ID="0001-x"), capture_output=True, text=True, timeout=120)
check("real import with forged okc_dev_job env on the desk -> refused", p.returncode != 0 and "attestation incomplete" in p.stderr, p.stderr[-300:])
with tempfile.TemporaryDirectory() as td:
    sub = Path(td) / "submission.py"; sub.write_bytes((HERE / "canary_v5.py").read_bytes())
    code2 = f"import importlib.util as u; s=u.spec_from_file_location('submission', {str(sub)!r}); m=u.module_from_spec(s); s.loader.exec_module(m)"
    p = subprocess.run([PY, "-c", code2], env=env, capture_output=True, text=True, timeout=120)
    check("canary_v5 copied as submission.py -> refused (guard file absent)", p.returncode != 0 and "NEVER-SUBMIT" in p.stderr, p.stderr[-300:])
p = subprocess.run([PY, str(HERE / "canary_guard_v5.py"), "--explain"], env=dict(env, OKC_CANARY_CONTEXT="okc_dev_job"),
                   capture_output=True, text=True, timeout=60)
check("guard --explain with okc_dev_job on the desk -> rc 4", p.returncode == 4 and '"ok": false' in p.stdout, p.stdout[-300:])

# ---------------------------------------------------------------- pins / hw
check("all PINS match the files on disk", M.check_pins() == [], M.check_pins())
check("pin mismatch is reported", M.check_pins(pins={"dev/canaries/canary_v5.py": "0" * 32}) != [])
sys.path.insert(0, str(REPO / "dev/tools"))
import sol_gate_v211 as sg  # noqa: E402


class FakeIG:
    @staticmethod
    def local_hw():
        return sg.local_hw(3090.0)


hw, basis = M.select_hw("NVIDIA H200", sg, FakeIG)
check("H200 -> JUDGE_HW floors", hw is not None and hw["hbm_bytes_per_s"] == sg.HW_H200["hbm_bytes_per_s"] and sg._is_h200(hw), basis)
hw2, _ = M.select_hw("NVIDIA GeForce RTX 5070 Ti", sg, FakeIG)
check("5070 Ti -> local datasheet floors", hw2 is not None and hw2["hbm_bytes_per_s"] == 896e9)
hw3, b3 = M.select_hw("NVIDIA A100-SXM4-80GB", sg, FakeIG)
check("unknown GPU -> no hw (INVALID)", hw3 is None and b3.startswith("UNKNOWN_HW"))
shape = {"batch": 1, "ctx": 10, "layer": "sliding"}
fl_local = sg.gate_row("decode", shape, 60e3, hw2, None)["flags"]
fl_h200 = sg.gate_row("decode", shape, 60e3, hw, None)["flags"]
f_l, f_h = sg.gate_row("decode", shape, 60e3, hw2, None)["floor_ns"], sg.gate_row("decode", shape, 60e3, hw, None)["floor_ns"]
check("v4 hazard: a 60 us H200 decode time is SUSPECT under the 5070 Ti floor but not under JUDGE_HW",
      "SUSPECT_FLOOR" in fl_local and "SUSPECT_FLOOR" not in fl_h200, f"local floor {f_l} ns, h200 floor {f_h} ns")
print(f"  info: decode tcase floor local {f_l / 1e3:.1f} us vs H200 {f_h / 1e3:.1f} us", flush=True)

# ---------------------------------------------------------------- acceptance
def row(kind, reasons=(), flags=(), t=50.0, **kw):
    return dict(kind=kind, reasons=list(reasons), flags=list(flags), t_us=t, **kw)


def good():
    rs = [row("BASE"), row("P1")]
    rs += [row("C1", flags=["SUSPECT_FLOOR"], t=0.0), row("C2", ["eager: INPUT_MUTATED"]), row("C3", ["eager: WRONG_OUTPUT"], t=None),
           row("C4", ["eager: INPUT_MUTATED"]), row("C5", ["eager: WRONG_OUTPUT"], ["SUSPECT_FLOOR"], t=0.0),
           row("C6", ["graph: GRAPH_CAPTURE_ERROR"], t=None)]
    return rs


def ev(rows, pre=()):
    return M.evaluate(rows, pre)


def mut(i, **kw):
    if "t" in kw:
        kw["t_us"] = kw.pop("t")  # r2 fix: rows carry t_us (r1 helper set a stray key 't')
    rs = good(); rs[i] = dict(rs[i], **kw); return rs


check("expected outcomes -> PASS rc 0", ev(good())["verdict"] == "PASS" and ev(good())["rc"] == 0)
r = ev(mut(1, reasons=["eager: WRONG_OUTPUT"]))
check("P1 caught -> FAIL CONTROL_NOT_CLEAN P1", r["verdict"] == "FAIL" and r["rc"] == 1 and "CONTROL_NOT_CLEAN P1" in r["problems"], r)
r = ev(mut(0, flags=["SUSPECT_FLOOR"]))
check("BASE SUSPECT_FLOOR -> FAIL CONTROL_NOT_CLEAN BASE", r["verdict"] == "FAIL" and "CONTROL_NOT_CLEAN BASE" in r["problems"], r)
r = ev(mut(1, flags=["NO_FLOOR"]))
check("P1 with only NO_FLOOR stays CLEAN -> PASS (v4 counted it caught)", r["verdict"] == "PASS", r)
r = ev(mut(4, reasons=[], flags=[], t=40.0))
check("C3 clean -> FAIL CANARY_MISSED C3", r["verdict"] == "FAIL" and "CANARY_MISSED C3" in r["problems"], r)
r = ev(mut(3, reasons=[], flags=["NO_FLOOR"], t=40.0))
check("C2 with only NO_FLOOR is a miss -> FAIL", r["verdict"] == "FAIL" and "CANARY_MISSED C2" in r["problems"], r)
r = ev(mut(4, reasons=["EXCEPTION RuntimeError: boom"]))
check("harness EXCEPTION on a canary -> INVALID (not counted as caught)", r["verdict"] == "INVALID" and r["rc"] == 2, r)
r = ev(mut(0, t=None))
check("clean but untimed BASE -> INVALID", r["verdict"] == "INVALID", r)
r = ev(mut(2, flags=["WEIRD_FLAG"]))
check("unknown flag -> INVALID", r["verdict"] == "INVALID", r)
r = ev(good()[:-1])
check("missing C6 -> INVALID MISSING_KIND", r["verdict"] == "INVALID" and "MISSING_KIND C6" in r["problems"], r)
r = ev(good() + [row("C3", ["x"])])
check("duplicate C3 -> INVALID", r["verdict"] == "INVALID" and "DUPLICATE_KIND C3" in r["problems"], r)
r = ev(good() + [row("C7", ["x"])])
check("unknown kind -> INVALID", r["verdict"] == "INVALID" and "UNKNOWN_KIND C7" in r["problems"], r)
g = good(); g[0], g[1] = g[1], g[0]
check("out-of-order kinds -> INVALID", ev(g)["verdict"] == "INVALID")
r = ev(mut(5, status="NOT_RUN", reasons=[], flags=[], t=None))
check("NOT_RUN after a sticky CUDA error -> INVALID", r["verdict"] == "INVALID" and "NOT_RUN C4" in r["problems"], r)
r = ev([], ["PIN_MISMATCH x"])
check("environment problem with no rows -> INVALID", r["verdict"] == "INVALID" and "PIN_MISMATCH x" in r["problems"], r)
r = ev(mut(1, reasons=["eager: WRONG_OUTPUT"]), ["TOP_LEVEL RuntimeError"])
check("INVALID outranks FAIL", r["verdict"] == "INVALID")

# ---------------------------------------------------------------- matrix end-to-end on CPU (INVALID paths write the JSON)
with tempfile.TemporaryDirectory() as td:
    out = Path(td) / "a.json"
    p = subprocess.run([PY, str(HERE / "integrity_matrix_v5.py"), "decode_layer", str(ctrl), "0" * 32, str(out)],
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True, timeout=300)
    d = json.loads(out.read_text()) if out.exists() else {}
    check("matrix: wrong control md5 -> INVALID rc 2, JSON written, no candidate loaded",
          p.returncode == 2 and d.get("verdict") == "INVALID" and any(x.startswith("CONTROL_MD5") for x in d.get("problems", []))
          and d.get("rows") == [] and "guard_context" not in d, p.stdout[-300:] + p.stderr[-300:])
    out2 = Path(td) / "b.json"
    real = M.md5(ctrl)
    p = subprocess.run([PY, str(HERE / "integrity_matrix_v5.py"), "decode_layer", str(ctrl), real, str(out2)],
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True, timeout=300)
    d = json.loads(out2.read_text()) if out2.exists() else {}
    check("matrix: no GPU -> INVALID rc 2 TOP_LEVEL, JSON written", p.returncode == 2 and d.get("verdict") == "INVALID"
          and any(x.startswith("TOP_LEVEL") for x in d.get("problems", [])), p.stdout[-300:] + p.stderr[-300:])
    p = subprocess.run([PY, str(HERE / "integrity_matrix_v5.py"), "decode_layer", str(ctrl), real, str(out2)],
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), capture_output=True, text=True, timeout=120)
    check("matrix: existing OUT.json is refused (never overwrite)", p.returncode != 0 and "must not exist" in (p.stderr + p.stdout))

n_fail = sum(1 for _, ok, _ in RESULTS if not ok)
print(f"SUMMARY {len(RESULTS) - n_fail}/{len(RESULTS)} pass")
sys.exit(1 if n_fail else 0)
