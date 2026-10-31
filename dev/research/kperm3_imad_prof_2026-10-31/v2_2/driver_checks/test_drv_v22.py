#!/usr/bin/env python3
"""CPU-only tests for v2_2/prof_drv_v2.py (KernelLab, 2026-10-31). No CUDA init (asserted per scenario), no nvcc,
no GPU, no ncu. Each runtime scenario is one fresh process of fx_drv.py (fake production boundary, real driver main(),
real reference.collect/new_slots/unpack, real /proc/self/maps, real dlopen of copied libz). Static checks parse the
driver AST and compare its frozen constants with the sealed v2 driver.

  CUDA_VISIBLE_DEVICES= <repo>/.venv/bin/python -I -B test_drv_v22.py [results.json]   -> 'ALL n PASS', rc 0
"""
import ast
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
V22 = os.path.dirname(HERE)
PKG = os.path.dirname(V22)
DRV = os.path.join(V22, "prof_drv_v2.py")
DRV_V2 = os.path.join(PKG, "v2", "prof_drv_v2.py")
FX = os.path.join(HERE, "fx_drv.py")
RES, FAILS = [], []


def ok(name, cond, detail=""):
    RES.append({"name": name, "pass": bool(cond), "detail": str(detail)[:400]})
    print(("PASS " if cond else "FAIL ") + name + ("" if cond else f"  {detail}"), flush=True)
    if not cond:
        FAILS.append(name)


def run(mode, drv=DRV, label="B_L6F"):
    tmp = tempfile.mkdtemp(prefix="kpipdrv22_")
    try:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", TMPDIR=tmp)
        p = subprocess.run([sys.executable, "-I", "-B", FX, mode, tmp, drv, label], capture_output=True, text=True,
                           env=env, timeout=600)
        last = [ln for ln in p.stdout.splitlines() if ln.startswith("FX_RESULT ")]
        fx = json.loads(last[-1][10:]) if last else {"rc": None, "cuda_initialized": None}
        mp = os.path.join(tmp, "m.json")
        man = json.load(open(mp)) if os.path.exists(mp) else {}
        return fx, man, p.stdout + p.stderr
    finally:
        shutil.rmtree(tmp, ignore_errors=True)   # only this scenario's private dir


def failed_set(man):
    return [tuple(x) for x in (man.get("profiled_check_counts") or {}).get("failed", [])]


def by(man, i, L):
    return next(r for r in man["profiled_checks"] if r["shape"] == i and r["launch"] == L)


def static_checks():
    src = open(DRV).read()
    tree = ast.parse(src)
    v2 = ast.parse(open(DRV_V2).read())

    def consts(t):
        out = {}
        for n in t.body:
            if isinstance(n, ast.Assign):
                for tg in n.targets:
                    names = [tg] if isinstance(tg, ast.Name) else (tg.elts if isinstance(tg, ast.Tuple) else [])
                    for j, nm in enumerate(names):
                        if isinstance(nm, ast.Name):
                            try:
                                val = ast.literal_eval(n.value) if isinstance(tg, ast.Name) else ast.literal_eval(n.value.elts[j])
                            except Exception:  # noqa: BLE001
                                continue
                            out[nm.id] = val
        return out
    c22, c2 = consts(tree), consts(v2)
    frozen = ["SEED_TIMED", "SEED_FRESH", "SEED_POST", "SHAPE_T", "FROZEN_SHAPES", "FROZEN_LAUNCHES", "FLUSH_MB",
              "PREPARE_LIMIT_S", "BIGM", "PINS", "EXT_TAG"]
    ok("S1 frozen constants identical to sealed v2 (shapes/launches/flush/seeds/PINS/EXT_TAG)",
       all(c22.get(k) == c2.get(k) for k in frozen), {k: (c22.get(k), c2.get(k)) for k in frozen if c22.get(k) != c2.get(k)})
    ok("S2 no ALLOWED_BASES / kernel / weight edits: no subprocess, ctypes, nvcc, okc queue in driver",
       not any(w in src for w in ("ALLOWED_BASES", "import subprocess", "import ctypes", "nvcc", "okc_queue")))
    subs = [n for n in ast.walk(tree) if isinstance(n, ast.Assign) and any(
        isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name) and t.value.id == "kept" for t in n.targets)]
    ok("S3 no kept[i] overwrite", not subs and "kept[" not in src)
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    calls = [(n.lineno, ast.unparse(n.func)) for n in ast.walk(main) if isinstance(n, ast.Call)]

    def first(pred):
        return min((ln for ln, f in calls if pred(f)), default=None)
    l_marker = first(lambda f: f.startswith("klprof_mark[1,]"))
    l_warm = min(n.lineno for n in ast.walk(main) if isinstance(n, ast.For) and "WARM_CALLS" in ast.unparse(n.iter))
    l_base = min(n.lineno for n in ast.walk(main) if isinstance(n, ast.Call) and ast.unparse(n.func) == "map_receipt"
                 and any(k.arg == "hash_files" and ast.unparse(k.value) == "True" for k in n.keywords))
    l_start = first(lambda f: f == "cu.cudaProfilerStart")
    l_stop = first(lambda f: f == "cu.cudaProfilerStop")
    posts = [n.lineno for n in ast.walk(main) if isinstance(n, ast.Call) and ast.unparse(n.func) == "map_receipt"
             and any(k.arg == "hash_files" and ast.unparse(k.value) == "True" for k in n.keywords)]
    l_post_fresh = max(ln for ln, f in calls if f == "mod.kernel_fn")
    ok("S4 order: marker JIT < warm loop < BASELINE receipt < cudaProfilerStart < cudaProfilerStop < post fresh < POST receipt",
       None not in (l_marker, l_start, l_stop) and l_marker < l_warm < l_base < l_start < l_stop < l_post_fresh < max(posts),
       (l_marker, l_warm, l_base, l_start, l_stop, l_post_fresh, posts))
    prof_for = [n for n in ast.walk(main) if isinstance(n, ast.For) and l_start < n.lineno < l_stop and
                isinstance(n.target, ast.Name) and n.target.id == "L"]
    body = ast.unparse(prof_for[0]) if prof_for else ""
    ok("S5 profiled loop: snapshot_meta before marker, exactly one kernel_fn, collect with meta_L, appended to snaps",
       len(prof_for) == 1 and body.count("mod.kernel_fn(") == 1 and body.index("snapshot_meta") < body.index("klprof_mark")
       < body.index("mod.kernel_fn") < body.index("reference.collect(with_cache(meta_L") and "snaps.append" in body, body[:300])
    chk = [n for n in ast.walk(main) if isinstance(n, ast.For) and ast.unparse(n.iter) == "snaps"]
    ok("S6 post-stop check iterates over ALL retained snaps and calls check_implementation on each",
       len(chk) == 1 and "reference.check_implementation(with_cache(s['meta']" in ast.unparse(chk[0]))
    lm = ast.unparse(next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "loaded_exts"))
    ok("S7 extension list has no torch_extensions/np2rrw/okc name filter",
       not any(w in lm for w in ("'torch_extensions'", "'np2rrw'", "'okc'")))


def runtime_checks():
    fx, m, log = run("ok")
    ev = m.get("events") or []
    ok("R1 control: rc 0, done, KPIP_PROF_DONE, no CUDA init", fx["rc"] == 0 and m.get("status") == "done"
       and "KPIP_PROF_DONE B_L6F run=fx-run" in log and fx["cuda_initialized"] is False, (fx, m.get("status"), log[-600:]))
    cnt = m.get("profiled_check_counts") or {}
    pairs = [(r["shape"], r["launch"]) for r in m.get("profiled_checks", [])]
    ok("R2 manifest names every checked (shape,launch): 9/9, exact population, distinct raw sha per entry, warm unchecked",
       pairs == [(i, L) for i in (3, 5, 11) for L in range(3)] and cnt.get("checked") == 9 and cnt.get("passed") == 9
       and cnt.get("population_exact") is True and all(r.get("raw_sha256") and r.get("raw_bytes") for r in m["profiled_checks"])
       and all(w == {"calls": 2, "role": "warm", "profiled": False, "checked": False} for w in m.get("warm", {}).values())
       and len(m.get("warm", {})) == 3 and cnt.get("warm_checked") == 0, cnt)
    ok("R3 order events: marker_jit < warm < receipt_baseline < profiler_start < profiler_stop < post_fresh < receipt_post",
       ev == ["prepare", "path_gate", "prechecks", "marker_jit", "warm", "receipt_baseline", "profiler_start",
              "profiler_stop", "profiled_checks", "post_fresh", "receipt_post"], ev)
    mk = [p for p in m.get("loaded_after_prepare", []) if p.endswith("triton_launcher_marker_fake.so")]
    rb = (m.get("receipt_baseline") or {}).get("files", {})
    ok("R4 marker-JIT binary loaded before BASELINE: in baseline (hashed), not drift; marker cubin hash recorded",
       len(mk) == 1 and rb.get(mk[0], {}).get("sha256") and not m.get("receipt_diff")
       and m.get("marker_cubin_sha256") == hashlib.sha256(b"fake-marker-cubin").hexdigest(), (mk, m.get("receipt_diff")))
    em = m.get("ext_main") or {}
    ok("R5 main extension identity: mapped, inode + sha256 match; analyzer-compat exts_pre == exts_post (unfiltered)",
       em.get("mapped") and em.get("identity_ok") and em.get("mapped_sha256") == em.get("sha256")
       and m.get("exts_pre") == m.get("exts_post") and len(m.get("exts_pre") or {}) > 0, em)
    ok("R6 receipt scope disclosure present (Triton/CUDA cubin scope, no preimage pin)",
       "Triton" in str(m.get("receipt_scope")) and "preimage" in str(m.get("receipt_scope")))

    fx, m, log = run("kv_first")
    r0, r1, r2 = (by(m, 3, L) for L in range(3)) if m.get("profiled_checks") else (None,) * 3
    ok("N1 first profiled launch writes wrong K rows (later launches correct): rc 2, no DONE, failed == [(3,0)]",
       fx["rc"] == 2 and m.get("status") == "postcheck_fail" and "KPIP_PROF_DONE" not in log
       and failed_set(m) == [(3, 0)] and "key mismatch" in str(r0 and r0["msg"]) and r1["ok"] and r2["ok"]
       and fx["cuda_initialized"] is False, (fx, failed_set(m)))
    fx, m, log = run("out_first")
    ok("N2 first profiled launch returns a wrong output: rc 2, failed == [(3,0)] 'hidden mismatch'",
       fx["rc"] == 2 and failed_set(m) == [(3, 0)] and "hidden mismatch" in by(m, 3, 0)["msg"], (fx, failed_set(m)))
    fx, m, log = run("kv_last")
    ok("N3 control: last profiled launch K corruption: rc 2, failed == [(3,2)]",
       fx["rc"] == 2 and failed_set(m) == [(3, 2)], (fx, failed_set(m)))
    fx, m, log = run("seq_advance")
    pc = (m.get("post_checks") or {}).get("3", {})
    ok("N4 kernel advances seq_lens during profiling: metadata mutation rejected for shape 3 (all launches), 5/11 pass",
       fx["rc"] == 2 and failed_set(m) == [(3, 0), (3, 1), (3, 2)] and by(m, 3, 1)["meta_unchanged"] is False
       and pc.get("meta_end_unchanged") is False and pc.get("profiled_ok") is False, (fx, failed_set(m), pc))
    fx, m, log = run("hist_first")
    pc = (m.get("post_checks") or {}).get("3", {})
    ok("N5 first profiled launch writes a history cache row: rejected (cache_history_rows_changed > 0)",
       fx["rc"] == 2 and (pc.get("cache_history_rows_changed") or 0) > 0 and failed_set(m) == [(3, 0), (3, 1), (3, 2)],
       (fx, pc))
    fx, m, log = run("warm_mutate")
    ok("N6 warm call mutates input metadata: rejected before cudaProfilerStart (rc 2, precheck_fail)",
       fx["rc"] == 2 and m.get("status") == "precheck_fail" and "profiler_start" not in (m.get("events") or [])
       and "input mutated" in str(m.get("receipt_fail")), (fx, m.get("status"), m.get("receipt_fail")))
    fx, m, log = run("load_unlisted_profiled")
    ok("N7 unlisted .so dlopened during a profiled launch: rc 2, mid receipt names it",
       fx["rc"] == 2 and any("libunlisted_helper_prof.so" in x for x in (m.get("receipt_mid") or {}).get("fail", []))
       and "KPIP_PROF_DONE" not in log, (fx, m.get("receipt_mid")))
    fx, m, log = run("load_unlisted_post")
    ok("N8 unlisted .so dlopened during the post fresh check (name outside v2 filter): rc 2, receipt_diff names it",
       fx["rc"] == 2 and any("libunlisted_helper_post.so" in x for x in m.get("receipt_diff", []))
       and (m.get("profiled_check_counts") or {}).get("passed") == 9, (fx, m.get("receipt_diff")))
    fx, m, log = run("ext_unmapped")
    ok("N9 main extension file not actually loaded: rc 5 binary_receipt_fail before profiling",
       fx["rc"] == 5 and m.get("status") == "binary_receipt_fail" and "profiler_start" not in (m.get("events") or []),
       (fx, m.get("status"), m.get("receipt_fail")))
    # Controls on the UNCHANGED sealed v2 driver (read-only use): the gaps F4/F5 describe are real under the same fakes.
    fx, m, log = run("kv_first", drv=DRV_V2)
    ok("G1 sealed v2 driver PASSES the first-launch K corruption (finding 4 gap reproduced)",
       fx["rc"] == 0 and m.get("status") == "done", (fx, m.get("status")))
    fx, m, log = run("kv_last", drv=DRV_V2)
    ok("G2 sealed v2 driver catches last-launch corruption (control)", fx["rc"] == 2, fx)
    fx, m, log = run("load_unlisted_post", drv=DRV_V2)
    ok("G3 sealed v2 driver misses an unlisted .so loaded after its exts_pre (finding 5 gap reproduced)",
       fx["rc"] == 0 and m.get("exts_pre") == m.get("exts_post"), (fx, m.get("status")))


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else None
    static_checks()
    runtime_checks()
    n = len(RES)
    summary = {"tests": RES, "n": n, "failed": FAILS, "python": sys.version.split()[0],
               "driver_md5": hashlib.md5(open(DRV, "rb").read()).hexdigest(),
               "fx_md5": hashlib.md5(open(FX, "rb").read()).hexdigest(),
               "test_md5": hashlib.md5(open(__file__, "rb").read()).hexdigest(),
               "v2_driver_md5": hashlib.md5(open(DRV_V2, "rb").read()).hexdigest()}
    if out:
        with open(out, "w") as f:
            json.dump(summary, f, indent=1)
    print(f"ALL {n} PASS" if not FAILS else f"{len(FAILS)} of {n} FAILED: {FAILS}")
    sys.exit(0 if not FAILS else 1)
