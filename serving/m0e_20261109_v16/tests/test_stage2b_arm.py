#!/usr/bin/env python3
"""box/stage2b_arm.py end to end on CPU: the real driver and the real pinned serving/tools/tiny_muse/client.py against a fake
server (stdlib HTTP) started through a fake launcher, on a free local port, with a fake nvidia-smi first on PATH (no GPU is
touched). The fake server mmaps a file under the package root it would import from (the image's, or $PYTHONPATH/sglang),
so the package proof sees what a real server's /proc/<pid>/maps shows. Cases: a healthy stock arm, a healthy patched arm,
a server that never gets healthy, one that exits before it is healthy, one that drops a connection. The real client output
is then fed to box/stage2b_score.py's client checks.
  CUDA_VISIBLE_DEVICES= python3 -I -B serving/m0e_20261109_v16/tests/test_stage2b_arm.py   -> tests/out/test_stage2b_arm.log"""
import hashlib
import importlib.util
import json
import os
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
M0E = HERE.parent
spec = importlib.util.spec_from_file_location("s2b", M0E / "box/stage2b_score.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)
RESULTS = []

FAKE_SERVER = r'''
import json, mmap, os, sys, time, random
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
port, img = int(sys.argv[1]), sys.argv[2]
mode = os.environ.get("FAKE_MODE", "ok")
pkg = os.path.join(os.environ["PYTHONPATH"], "sglang") if os.environ.get("PYTHONPATH") else img
so = os.path.join(pkg, "srt/mem_cache/rust_tree_core/fake_tree_core.so")
fh = open(so, "rb"); MAP = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)   # like a loaded extension
venv = os.environ.get("FAKE_VENV_SO")   # a non-package file whose path contains "/sglang/" (the image's /opt/sglang venv)
if venv:
    fv = open(venv, "rb"); VMAP = mmap.mmap(fv.fileno(), 0, access=mmap.ACCESS_READ)
if os.environ.get("FAKE_RENAME"):  # v4: a worker renamed as SGLang's scheduler is (setproctitle), mapping the package .so
    import subprocess
    WORKER = subprocess.Popen([sys.executable, "-I", "-c", "import mmap, sys, time, setproctitle; f = open(sys.argv[1], 'rb'); "
                               "m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ); setproctitle.setproctitle('sglang::scheduler'); "
                               "time.sleep(600)", so])
if mode == "exit":
    sys.exit(1)
T0, N = time.time(), [0]
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        if self.path.startswith("/health_generate") and mode != "never" and time.time() - T0 > 1.0:
            self.send_response(200); self.send_header("Content-Length", "0"); self.end_headers()
        else:
            self.send_response(503); self.send_header("Content-Length", "0"); self.end_headers()
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        N[0] += 1
        if mode == "drop" and N[0] == 5:
            self.connection.close(); return
        rng = random.Random(sum(body["input_ids"]) % 100003)
        out = json.dumps({"text": "", "output_ids": [rng.randrange(8192) for _ in range(220)],
                          "meta_info": {"completion_tokens": 220, "ttft": 0.004}}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out))); self.end_headers(); self.wfile.write(out)
ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
'''


def check(name, cond, detail=""):
    RESULTS.append(bool(cond))
    print(f"{'OK  ' if cond else 'FAIL'} {name}" + (f"  [{detail}]" if detail else ""), flush=True)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main() -> int:
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        img, ovl = td / "img/python/sglang", td / "ovl/python/sglang"
        for root in (img, ovl):
            (root / "srt/mem_cache/rust_tree_core").mkdir(parents=True)
            (root / "srt/mem_cache/rust_tree_core/fake_tree_core.so").write_bytes(b"\x7fELF" + b"\0" * 8188)
        (td / "server.py").write_text(FAKE_SERVER)
        (td / "launch.sh").write_text(f'#!/usr/bin/env bash\nexec "$PY" -I {td / "server.py"} "$PORT" {img}\n')
        bindir = td / "bin"
        bindir.mkdir()
        (bindir / "nvidia-smi").write_text("#!/usr/bin/env bash\necho 4\n")
        (bindir / "nvidia-smi").chmod(0o755)
        (td / "model").mkdir()
        venv_so = td / "opt/sglang/lib/python3.12/site-packages/PIL/_imaging.so"
        venv_so.parent.mkdir(parents=True)
        venv_so.write_bytes(b"\x7fELF" + b"\0" * 4092)
        env = {**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}", "CUDA_VISIBLE_DEVICES": "", "FAKE_VENV_SO": str(venv_so)}
        env.pop("PYTHONPATH", None)

        def arm(name, mode, *, patched=False, health=20, extra=None):
            port = free_port()
            cmd = [sys.executable, "-I", "-B", str(M0E / "box/stage2b_arm.py"), "--arm", "patched" if patched else "stock_a",
                   "--out", str(td / name), "--model", str(td / "model"), "--image-pkg", str(img), "--health-s", str(health),
                   "--client-s", "60", "--stop-s", "10", "--launcher", str(td / "launch.sh"), "--port", str(port)]
            if patched:
                cmd += ["--overlay-pkg", str(ovl), "--pythonpath", str(ovl.parent)]
            r = subprocess.run(cmd, env={**env, "FAKE_MODE": mode, **(extra or {})}, capture_output=True, text=True, timeout=180)
            rec = json.loads((td / name / "arm.json").read_text()) if (td / name / "arm.json").exists() else {}
            return r, rec, port

        r, rec, port = arm("ok", "ok")
        mapped = [x["path"] for x in (rec.get("proof") or {}).get("mapped_package_files", [])]
        check("A1 healthy stock arm: driver exit 0, healthy, both client runs exit 0", r.returncode == 0 and rec.get("health_s")
              and [rec["clients"][k]["rc"] for k in ("c1", "c4")] == [0, 0], (r.returncode, rec.get("health_s"), r.stderr[-300:]))
        ids4 = json.loads((td / "ok/ids_c4.json").read_text())
        check("A2 the real client saved 12 turns of 220 ids at c=4 and 3 at c=1",
              len(ids4) == 12 and all(len(v) == 220 for v in ids4.values()) and len(json.loads((td / "ok/ids_c1.json").read_text())) == 3)
        check("A3 package proof: the server's own maps show the image's package file, no PYTHONPATH on its process; a mapped "
              "venv file under /opt/sglang/ (not the package) is not recorded",
              any(m.startswith(str(img.resolve()) + "/") for m in mapped) and not any("site-packages/PIL" in m for m in mapped)
              and any("site-packages/PIL" in m for p in rec["proof"]["processes"] for m in p["mapped"])
              and all(p.get("pythonpath") is None for p in rec["proof"]["processes"]), (mapped, rec["proof"]["processes"][:1]))
        check("A4 stopped: no process of its session left, port closed, health refused, GPU (fake) under 1,024 MiB",
              rec["stop"]["left"] == [] and rec["after"]["port_open"] is False and rec["after"]["health_after_stop"] is False
              and rec["after"]["gpu_used_mib"] == 4, (rec.get("stop"), rec.get("after")))
        check("A5 the scorer parses the REAL client.py output: no client finding at c=1 and c=4",
              S.client_problems("stock_a", "c1", (td / "ok/client_c1.out").read_text(), 0, json.loads((td / "ok/ids_c1.json").read_text())) == []
              and S.client_problems("stock_a", "c4", (td / "ok/client_c4.out").read_text(), 0, ids4) == [],
              (td / "ok/client_c4.out").read_text()[-200:])
        check("A6 the client command is STAGES.md's (plus --url only off port 30000)",
              rec["clients"]["c1"]["cmd"][:2] == ["python3", "-I"] and "--save-ids" in rec["clients"]["c1"]["cmd"]
              and rec["clients"]["c1"]["cmd"][3:5] == ["--url", f"http://127.0.0.1:{port}"])

        r, rec, _ = arm("patched", "ok", patched=True)
        mapped = [x["path"] for x in (rec.get("proof") or {}).get("mapped_package_files", [])]
        check("B1 patched arm: its server maps the overlay's file (not the image's) and carries the overlay PYTHONPATH",
              r.returncode == 0 and any(m.startswith(str(ovl.resolve()) + "/") for m in mapped)
              and not any(m.startswith(str(img.resolve()) + "/") for m in mapped)
              and all(p.get("pythonpath") == str(ovl.parent) for p in rec["proof"]["processes"]), (mapped, r.stderr[-200:]))

        r, rec, _ = arm("never", "never", health=6)
        check("C1 never healthy: recorded, no client run, server stopped", r.returncode == 3 and rec.get("health_s") is None
              and rec.get("never_healthy_within_s") == 6 and rec.get("clients") == {} and rec["stop"]["left"] == [],
              (r.returncode, {k: rec.get(k) for k in ("health_s", "never_healthy_within_s", "stop")}))

        r, rec, _ = arm("exit", "exit")
        check("C2 server exits before healthy: recorded with its exit code", r.returncode == 3
              and rec.get("server_exit_before_healthy") == 1, (r.returncode, rec.get("server_exit_before_healthy")))

        r, rec, _ = arm("drop", "drop")
        out4 = (td / "drop/client_c4.out").read_text() if (td / "drop/client_c4.out").exists() else ""
        probs = S.client_problems("stock_a", "c4", out4, rec.get("clients", {}).get("c4", {}).get("rc"),
                                  json.loads((td / "drop/ids_c4.json").read_text()) if (td / "drop/ids_c4.json").exists() else None)
        check("C3 a dropped connection: the real client exits 1 and the scorer reports it",
              rec.get("clients", {}).get("c4", {}).get("rc") == 1 and probs, (probs[:2], out4[-200:]))
        # ---- v4: the real producer on a real renamed worker, then the v4 package rule (a)-(f) on its record
        so_md5 = hashlib.md5((img / "srt/mem_cache/rust_tree_core/fake_tree_core.so").read_bytes()).hexdigest()
        facts = {"image_pkg": str(img.resolve()), "overlay_pkg": str(ovl.resolve()),
                 "so_image": {"srt/mem_cache/rust_tree_core/fake_tree_core.so": so_md5}}
        tree_only = (": image srt/", ": overlay srt/", "tree_m0e file inventory", "the image package has the new file")

        def pkg(rec):  # the package findings, minus the 14 tree files this fake package does not have
            return [w for _, w in S.proof_problems(rec["arm"], rec, facts) if not any(k in w for k in tree_only)]
        for name, patched in (("ren_stock", False), ("ren_patched", True)):
            r, rec, _ = arm(name, "ok", patched=patched, extra={"FAKE_RENAME": "1"})
            root = str((ovl if patched else img).resolve())
            w = [q for q in rec.get("proof", {}).get("processes", []) if str(q.get("cmdline")).startswith("sglang::scheduler")]
            check(f"D1 {name}: the renamed worker is recorded as sglang::scheduler with PYTHONPATH None (its environ is unreadable "
                  "after setproctitle) and its own maps hold the package .so; the v4 rule finds nothing in the package proof",
                  r.returncode == 0 and len(w) == 1 and w[0].get("pythonpath") is None and w[0].get("maps") is None
                  and any(m.startswith(root + "/") and m.endswith("fake_tree_core.so") for m in w[0]["mapped"]) and pkg(rec) == [],
                  (r.returncode, w[:1], pkg(rec)[:3]))
        w[0]["pythonpath"] = "/wrong/python"
        check("D2 the same real record with the renamed worker's PYTHONPATH set to /wrong/python: a package finding",
              any("/wrong/python" in x for x in pkg(rec)), pkg(rec)[:3])
        w[0].update(pythonpath=None, maps="unreadable", mapped=[])
        check("D3 the same real record with the renamed worker's maps unreadable: package findings (unreadable, no scheduler .so)",
              any("maps unreadable" in x for x in pkg(rec)) and any("sglang::scheduler" in x for x in pkg(rec)), pkg(rec)[:3])
    n = sum(RESULTS)
    print(f"M0E_STAGE2B_ARM_TESTS {n}/{len(RESULTS)} OK")
    return 0 if n == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
