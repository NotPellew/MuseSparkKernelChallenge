#!/usr/bin/env python3
"""KPIP v2.2 driver (KernelLab 2026-10-31): one arm, one process, real decode-layer kernel_fn under ncu.
v2.2 = sealed v2 prof_drv_v2.py (md5 3b8a45699e3d4fe565d86677a8e59486) + the driver fixes of
release_review_v21_grok.md (md5 2aa735917e994c89cdc0184ac9c47883) findings 4 and 5. Started only by the root
kpip_supervisor.py (child runs as python3 -I -u -B):

  python3 -I prof_drv_v2.py --arm ../arms/B_L6F.py --label B_L6F --run-id <uuid> --manifest OUT/B_L6F.manifest.json

Frozen (refused otherwise, exit 6): shapes 3,5,11 (T16/T32/T256), 3 launches, flush 512 MB, label in PINS, md5 == PINS[label].
Steps:
  1. md5 pin (exit 4), local_check.load_module, generate_weights, prepare ONCE (wall time; > 300 s = NOTE, as PREREG).
  2. F5 path gate BEFORE any profiling (exit 5), unchanged from v2.
  3. per shape: input metadata snapshot meta0 + K/V cache clone cache0 taken at input creation, BEFORE any call on it;
     reference check on the timed input (4242+idx) and the fresh input (9100+idx) (exit 2 on FAIL); counted call.
  4. marker JIT (klprof_mark), then 2 WARM calls per shape (role "warm": never profiled, never certified), then the
     pre-profile self-check of the snapshot helpers (input metadata == meta0, cache history == cache0), then the
     BASELINE loaded-binary receipt (v2.2 finding 5): every file-backed mapping in /proc/self/maps with dev/inode,
     executable/.so files sha256-hashed, path->inode identity, every loaded extension module (no name filter), and the
     main extension's mapped identity. Unverifiable executable mapping or unmapped main extension (B arms) = exit 5.
  5. cudaProfilerStart; per shape x launch: metadata snapshot meta_L (outside the ncu kernel filter), marker
     klprof_mark GRID = idx*100+launch+1, 512 MB flush, kernel_fn(timed input), then reference.collect with meta_L
     packs THIS launch's exact output bytes + the K/V rows THIS launch wrote (new slots derived from meta_L) into an
     owned tensor (gather/cat copies: not moe_fused/klprof_mark, so outside the profiled population). cudaProfilerStop.
  6. Post boundary (v2.2 finding 4): mid receipt (mapping identity, no hashes); EVERY retained (shape, launch) snapshot
     is checked: meta_L == meta0 (no metadata mutation before this launch), metadata after the last launch == meta0,
     cache rows outside the new slots == cache0 (history the reference reads is intact), and
     reference.check_implementation(meta_L + live cache, raw_L); then the fresh follow-up (9300+idx).
     Any mutation or FAIL = exit 2, no KPIP_PROF_DONE. Manifest lists all 9 checked (shape, launch) with counts.
  7. POST receipt after all post checks: rehash; any new/removed/changed regular-file mapping, identity break, or
     extension-module change vs BASELINE = exit 2. Manifest written; KPIP_PROF_DONE last.
Scope disclosure (also in the manifest): the receipt covers file-backed host mappings. GPU code that the CUDA driver
loads from memory (cubins inside a mapped fatbin, Triton cubins from its cache, PTX JIT) is not a file mapping; it is
covered only through the hash of the host file that contains it (torch-extension .so, libtorch_cuda.so), and Triton
kernel bytes are not covered except the marker's own cubin hash when Triton exposes it. No built-binary preimage pin
exists; the sealed object is the arm source (PINS). Warm calls are not checked and not profiled.
"""
import argparse
import hashlib
import importlib.machinery
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
PROB = os.path.join(ROOT, "problems", "decode_layer")
sys.path.insert(0, PROB)
SEED_TIMED, SEED_FRESH, SEED_POST = 4242, 9100, 9300
SHAPE_T = [1, 1, 16, 16, 32, 32, 8, 8, 128, 128, 256, 256]
FROZEN_SHAPES = [3, 5, 11]
FROZEN_LAUNCHES = 3
WARM_CALLS = 2
FLUSH_MB = 512
PREPARE_LIMIT_S = 300.0
BIGM = 64   # OKC_BIGM default of the arms' C++ dispatch: moe_fused<true> iff M >= 64
PINS = {"A_rnx4w": "85875d049a47177801566452333872ed", "B_rnx4w_kperm3": "951dbfe720b9b5d8f889a7dbd56e0462",
        "B_L6F": "d61fd4c5ea8d0ce21f03ba153f2cf852", "B_L5wF": "4afe22e8fd326980fbc738819686da43"}
EXT_TAG = {"B_rnx4w_kperm3": "_kp3_", "B_L6F": "_kp3l6f_", "B_L5wF": "_kp3l5wf_", "A_rnx4w": None}
CACHE_KEYS = ("k_cache", "v_cache")
MAPS = "/proc/self/maps"
PSEUDO_PREFIX = ("/dev/", "/proc/", "/sys/", "/memfd:", "/SYSV")
EXT_SUFFIXES = tuple(importlib.machinery.EXTENSION_SUFFIXES)
RECEIPT_SCOPE = ("file-backed host mappings from /proc/self/maps (dev, inode, path->inode identity; sha256 of every file "
                 "with an executable mapping or a shared-object name) + every sys.modules extension module (no name "
                 "filter) + main extension mapped identity. NOT covered as separate objects: GPU code the CUDA driver "
                 "loads from memory (fatbin cubins inside mapped .so files are covered only via that .so hash; Triton "
                 "cubins from its cache and PTX JIT are not hashed except the marker cubin when exposed). /dev, /memfd "
                 "and other pseudo mappings are recorded by name, diagnostic only. No built-binary preimage pin: the "
                 "sealed object is the arm source md5 (PINS).")
EVENTS = []


def event(name):
    EVENTS.append(name)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _hashable(path, perms):
    b = os.path.basename(path)
    return "x" in perms or b.endswith(".so") or ".so." in b or b.endswith(EXT_SUFFIXES) or b.endswith((".cubin", ".fatbin"))


def map_receipt(hash_files=True, maps=MAPS, prior=None):
    """Loaded-binary receipt from the kernel's own view of this process (not a Python name filter).
    Returns {"files": {path: {...}}, "pseudo": [names], "problems": [..]}. prior: reuse sha256 of an earlier receipt only
    when hash_files is False (mid receipt)."""
    files, pseudo, problems = {}, set(), []
    with open(maps) as f:
        lines = f.read().splitlines()
    for ln in lines:
        parts = ln.split(None, 5)
        if len(parts) < 6:
            continue
        perms, dev, inode, path = parts[1], parts[3], int(parts[4]), parts[5].strip()
        if not path or path.startswith("["):
            continue
        deleted = path.endswith(" (deleted)")
        if path.startswith(PSEUDO_PREFIX) or not path.startswith("/") or inode == 0:
            pseudo.add(path)
            continue
        if deleted:
            path = path[: -len(" (deleted)")]
        e = files.setdefault(path, {"dev": dev, "inode": inode, "perms": set(), "deleted": deleted})
        e["perms"].add(perms)
        if (e["dev"], e["inode"]) != (dev, inode):
            problems.append(f"{path}: two mapped identities {e['dev']}:{e['inode']} and {dev}:{inode}")
    for path, e in files.items():
        e["perms"] = sorted(e["perms"])
        e["exec"] = any("x" in p for p in e["perms"])
        e["hashed"] = _hashable(path, "".join(e["perms"]))
        e["identity_ok"], e["sha256"], e["size"] = False, None, None
        if e["deleted"]:
            if e["hashed"]:
                problems.append(f"{path}: mapped file deleted (provenance unverifiable)")
            continue
        try:
            st = os.stat(path)
            maj, mnr = (int(x, 16) for x in e["dev"].split(":"))
            e["identity_ok"] = st.st_ino == e["inode"] and os.major(st.st_dev) == maj and os.minor(st.st_dev) == mnr
            e["size"] = st.st_size
        except (OSError, ValueError) as ex:
            problems.append(f"{path}: stat failed {ex!r}"[:300])
            continue
        if e["hashed"] and not e["identity_ok"]:
            problems.append(f"{path}: path no longer names the mapped inode {e['dev']}:{e['inode']}")
        if e["hashed"]:
            if hash_files:
                e["sha256"] = sha256(path)
            elif prior and path in prior.get("files", {}):
                e["sha256"] = prior["files"][path].get("sha256")
    return {"files": files, "pseudo": sorted(pseudo), "problems": problems}


def loaded_exts(rec=None):
    """Every extension module in sys.modules (v2 used a torch_extensions/np2rrw/okc name filter; v2.2 has none).
    Torch cpp_extension modules need not be in sys.modules: the maps receipt is the primary record."""
    out = {}
    for name, m in list(sys.modules.items()):
        f = getattr(m, "__file__", None) or ""
        if f.endswith(EXT_SUFFIXES) or f.endswith(".so"):
            rp = os.path.realpath(f)
            h = (rec or {}).get("files", {}).get(rp, {}).get("sha256") if rec else None
            out[name] = {"path": f, "realpath": rp, "sha256": h or (sha256(f) if os.path.exists(f) else None)}
    return out


def receipt_diff(base, post):
    """(fail reasons, diagnostics) for post vs base. Fail: any new/removed binary mapping (executable or shared-object
    name), any dev/inode/identity change of any mapped file, any sha256/size change of a binary, new problems.
    Diagnostic only: new/removed non-executable data-file mappings (pseudo names are compared by the caller)."""
    bad, diag = [], []
    bf, pf = base["files"], post["files"]
    for p in sorted(set(pf) - set(bf)):
        (bad if pf[p]["hashed"] else diag).append(f"newly loaded mapping after baseline: {p}")
    for p in sorted(set(bf) - set(pf)):
        (bad if bf[p]["hashed"] else diag).append(f"mapping removed after baseline: {p}")
    for p in sorted(set(bf) & set(pf)):
        b, q = bf[p], pf[p]
        keys = ("dev", "inode", "deleted", "identity_ok", "hashed") + (("sha256", "size") if b["hashed"] else ())
        for k in keys:
            if b.get(k) != q.get(k):
                bad.append(f"{p}: {k} {b.get(k)} -> {q.get(k)}")
    bad += [f"post: {x}" for x in post["problems"] if x not in base["problems"]]
    return bad, diag


def summarize_receipt(rec, t):
    f = rec["files"]
    return {"files": f, "pseudo": rec["pseudo"], "problems": rec["problems"], "n_files": len(f),
            "n_hashed": sum(1 for e in f.values() if e.get("sha256")), "n_exec": sum(1 for e in f.values() if e["exec"]),
            "seconds": round(t, 2)}


def clone_out(o):
    """Owned copy, detached from any buffer a later call could reuse (copies are not moe_fused/marker launches)."""
    if hasattr(o, "clone"):
        return o.clone()
    if isinstance(o, tuple) and hasattr(o, "_fields"):
        return type(o)(*(clone_out(x) for x in o))
    if isinstance(o, (list, tuple)):
        return type(o)(clone_out(x) for x in o)
    if isinstance(o, dict):
        return {k: clone_out(v) for k, v in o.items()}
    return o


def snapshot_meta(d):
    """Historical input metadata (seq_lens, page_table, positions, cache_loc, stream, ...): everything but the caches."""
    return {k: clone_out(v) for k, v in d.items() if k not in CACHE_KEYS}


def _tbytes(t):
    import torch
    return t.detach().contiguous().reshape(-1).view(torch.uint8)


def meta_diff(a, b, at=""):
    """Bitwise difference list between two metadata trees ([] = identical)."""
    import torch
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        if not (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)):
            return [f"{at}: type"]
        if a.dtype != b.dtype or tuple(a.shape) != tuple(b.shape) or a.device != b.device:
            return [f"{at}: dtype/shape/device {a.dtype}{tuple(a.shape)} vs {b.dtype}{tuple(b.shape)}"]
        return [] if torch.equal(_tbytes(a), _tbytes(b)) else [f"{at}: values"]
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return [f"{at}: keys {sorted(set(a) ^ set(b))}"]
        return [x for k in sorted(a, key=str) for x in meta_diff(a[k], b[k], f"{at}.{k}" if at else str(k))]
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if type(a) is not type(b) or len(a) != len(b):
            return [f"{at}: sequence"]
        return [x for j, (p, q) in enumerate(zip(a, b)) for x in meta_diff(p, q, f"{at}[{j}]")]
    return [] if a == b else [f"{at}: {a!r} != {b!r}"[:120]]


def cache_history_changed(d, cache0, slots):
    """Number of K/V cache rows outside `slots` (this input's new-token rows) whose bytes differ from cache0."""
    n = 0
    for key in CACHE_KEYS:
        cur, ref = d[key], cache0[key]
        if cur.dtype != ref.dtype or tuple(cur.shape) != tuple(ref.shape):
            return -1
        rows = cur.numel() // (cur.shape[-1] * cur.shape[-2])   # reference view(-1, HKV, HEAD_DIM) row index
        ne = (_tbytes(cur).reshape(rows, -1) != _tbytes(ref).reshape(rows, -1)).any(1)
        ne[slots.reshape(-1).long().to(ne.device)] = False
        n += int(ne.sum())
    return n


def with_cache(meta, d):
    v = dict(meta)
    for k in CACHE_KEYS:
        v[k] = d[k]
    return v


def raw_sha(raw):
    return hashlib.sha256(raw.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def dump(man, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(man, f, indent=1, default=str)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--shapes", default="3,5,11")
    ap.add_argument("--launches", type=int, default=3)
    a = ap.parse_args()
    shapes = [int(s) for s in a.shapes.split(",")]
    env_flush = os.environ.get("KPIP_FLUSH_MB")
    if (shapes != FROZEN_SHAPES or a.launches != FROZEN_LAUNCHES or a.label not in PINS
            or (env_flush is not None and env_flush != str(FLUSH_MB))
            or os.path.basename(a.arm) != a.label + ".py"):
        print(f"KPIP_FROZEN_CONFIG_FAIL shapes={shapes} launches={a.launches} label={a.label} flush_env={env_flush} arm={a.arm}", flush=True)
        sys.exit(6)
    md5 = hashlib.md5(open(a.arm, "rb").read()).hexdigest()
    if md5 != PINS[a.label]:
        print(f"KPIP_MD5_FAIL {a.label} {md5} != {PINS[a.label]}", flush=True)
        sys.exit(4)

    import torch
    import triton
    import triton.language as tl
    import local_check as lc
    import reference

    @triton.jit
    def klprof_mark(P, v):
        if tl.program_id(0) == 0:
            tl.store(P, v)

    class Count:
        def __init__(self, ext, box):
            self._ext, self._box = ext, box

        def okc_run(self, *x):
            self._box[0] += 1
            return self._ext.okc_run(*x)

        def __getattr__(self, n):
            return getattr(self._ext, n)

    del EVENTS[:]
    dev_idx = torch.cuda.current_device()
    cap = torch.cuda.get_device_capability(dev_idx)
    man = {"kpip": "v2", "driver": "v2.2", "schema": "kpip_drv_v22/1", "run_id": a.run_id, "label": a.label,
           "arm": os.path.relpath(os.path.abspath(a.arm), ROOT),
           "md5": md5, "shapes": shapes, "launches": a.launches, "flush_mb": FLUSH_MB, "pid": os.getpid(),
           "gpu": torch.cuda.get_device_name(dev_idx), "device_index": dev_idx, "cc": f"{cap[0]}.{cap[1]}",
           "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "torch": torch.__version__,
           "torch_cuda": torch.version.cuda, "torch_file": torch.__file__, "triton": triton.__version__,
           "python": sys.version.split()[0], "python_isolated": bool(sys.flags.isolated), "status": "started",
           "receipt_scope": RECEIPT_SCOPE, "events": EVENTS}
    man["deps_sha256"] = {os.path.basename(p): sha256(p) for p in (lc.__file__, reference.__file__)}
    t0 = time.time()
    print(f"KPIP_START {a.label} run={a.run_id} md5={md5[:8]} gpu={man['gpu']} cc={man['cc']} pid={man['pid']}", flush=True)
    mod = lc.load_module(a.arm)
    weights = reference.generate_weights(reference.WEIGHTS_SEED)
    tp = time.time()
    state = mod.prepare({k: v.clone() for k, v in weights.items()})
    torch.cuda.synchronize()
    man["prepare_s"] = round(time.time() - tp, 1)
    event("prepare")
    print(f"KPIP_PREPARE {a.label} {man['prepare_s']}s", flush=True)
    if man["prepare_s"] > PREPARE_LIMIT_S:
        print(f"KPIP_PREPARE_OVER_LIMIT {a.label} {man['prepare_s']}s > {PREPARE_LIMIT_S} (incl. cold build; NOTE)", flush=True)
    rec_prep = map_receipt(hash_files=False)      # names/identity only: what was mapped right after prepare
    st = state if isinstance(state, dict) else {}
    man["moe_layout"] = str(st.get("moe_layout"))
    man["kperm3"] = st.get("kperm3")
    man["moe_route"] = dict(st.get("moe_route") or {})
    man["ma_sfx"] = list(st.get("ma_sfx") or ())
    man["np_moe_cov"] = json.loads(json.dumps(st.get("np_moe_cov"), default=str))
    pc = getattr(mod, "_np4_path_class", None)
    man["path_class"] = pc(st) if pc else None
    sfx = tuple(st.get("ma_sfx") or ())
    path = {}
    for i in shapes:
        T = SHAPE_T[i]
        kind = mod._moe_kind(T, sfx) if hasattr(mod, "_moe_kind") else None
        try:
            be = mod._np_moe_backend(st, T) if hasattr(mod, "_np_moe_backend") else None
        except Exception as ex:  # noqa: BLE001
            be = f"ERROR {ex!r}"[:200]
        path[str(i)] = {"T": T, "kind": kind, "backend": be, "fn": "moe_fused<true>" if T >= BIGM else "moe_fused<false>"}
    man["path"] = path
    ext_main = None
    try:
        ext_main = mod._moe_get("main", sfx)
    except Exception as ex:  # noqa: BLE001
        man["ext_main_error"] = repr(ex)[:300]
    ext_file = getattr(ext_main, "__file__", None) if ext_main is not None else None
    man["ext_main"] = {"path": ext_file, "module": getattr(ext_main, "__name__", None),
                       "sha256": sha256(ext_file) if ext_file and os.path.exists(ext_file) else None}
    print(f"KPIP_LAYOUT {a.label} path_class={man['path_class']} moe_layout={man['moe_layout']} kperm3={man['kperm3']} "
          f"route={man['moe_route']} path={path} ext_main={os.path.basename(ext_file or '-')}", flush=True)
    gate = []
    if a.label != "A_rnx4w":
        if man["path_class"] != "normal_wgs":
            gate.append(f"path_class {man['path_class']} != normal_wgs")
        if man["moe_layout"] != "wgs_only" or man["kperm3"] != 1:
            gate.append(f"layout {man['moe_layout']} kperm3 {man['kperm3']}")
        if not man["moe_route"] or any(v != "agent" for v in man["moe_route"].values()):
            gate.append(f"moe_route {man['moe_route']}")
        for i, p in path.items():
            if p["kind"] != "main" or p["backend"] != "agent":
                gate.append(f"idx {i}: kind {p['kind']} backend {p['backend']}")
        tag = EXT_TAG[a.label]
        if not ext_file or tag not in os.path.basename(ext_file):
            gate.append(f"main extension {ext_file} lacks tag {tag}")
    man["path_gate"] = gate
    event("path_gate")
    if gate:
        man["status"] = "path_gate_fail"
        dump(man, a.manifest)
        print(f"KPIP_PATH_GATE_FAIL {a.label} {gate}", flush=True)
        sys.exit(5)

    data, meta0, cache0, slots0 = {}, {}, {}, {}
    man["checks"], man["okc_runs"] = {}, {}
    for i in shapes:
        case = lc.parse_case(lc.SCORED[i], SEED_TIMED + i)
        if case["batch"] * case.get("q_len", 1) != SHAPE_T[i]:
            man["status"] = "shape_fail"
            dump(man, a.manifest)
            print(f"KPIP_SHAPE_FAIL idx {i} {case}", flush=True)
            sys.exit(3)
        d = lc.make_data(case, weights)
        meta0[i] = snapshot_meta(d)                       # historical metadata BEFORE any call on this input
        cache0[i] = {k: d[k].clone() for k in CACHE_KEYS}  # cache history BEFORE any call on this input
        slots0[i] = reference.new_slots(meta0[i]).clone()
        dfresh = lc.make_data(lc.parse_case(lc.SCORED[i], SEED_FRESH + i), weights)
        box = [0]
        orig = mod._moe
        mod._moe = lambda *x, **k: Count(orig(*x, **k), box)
        try:
            out = mod.kernel_fn(d, state)
            torch.cuda.synchronize()
        finally:
            mod._moe = orig
        raw1 = reference.collect(d, out)
        ok1, m1 = reference.check_implementation(d, raw1, weights)
        timed_sha = raw_sha(raw1)                          # also loads the hash path before BASELINE
        out2 = mod.kernel_fn(dfresh, state)
        torch.cuda.synchronize()
        ok2, m2 = reference.check_implementation(dfresh, reference.collect(dfresh, out2), weights)
        man["checks"][str(i)] = {"T": SHAPE_T[i], "timed_ok": bool(ok1), "timed_msg": str(m1)[:200], "timed_raw_sha256": timed_sha,
                                 "fresh_ok": bool(ok2), "fresh_msg": str(m2)[:200]}
        man["okc_runs"][str(i)] = box[0]
        print(f"KPIP_REF {a.label} idx={i} T={SHAPE_T[i]} timed={ok1} fresh={ok2} okc_run/call={box[0]} | {str(m1)[:100]}", flush=True)
        if not (ok1 and ok2) or box[0] < 1:
            man["status"] = "precheck_fail"
            dump(man, a.manifest)
            sys.exit(2)
        del dfresh, out, out2, raw1
        data[i] = d
    event("prechecks")
    dev = torch.device("cuda", dev_idx)
    flush = torch.empty(FLUSH_MB * 1024 * 1024 // 4, dtype=torch.int32, device=dev)
    flush.fill_(1)
    sink = torch.zeros((), dtype=torch.int64, device=dev)
    mark = torch.zeros(1, dtype=torch.int32, device=dev)
    ck = klprof_mark[(1,)](mark, 0)          # JIT-compile the marker outside the profiled range (legitimate JIT)
    torch.cuda.synchronize()
    asm = getattr(ck, "asm", None)
    cub = asm.get("cubin") if isinstance(asm, dict) else None
    man["marker_cubin_sha256"] = hashlib.sha256(cub).hexdigest() if isinstance(cub, (bytes, bytearray)) else None
    event("marker_jit")
    man["warm"] = {}
    for i in shapes:
        for _ in range(WARM_CALLS):
            mod.kernel_fn(data[i], state)
        man["warm"][str(i)] = {"calls": WARM_CALLS, "role": "warm", "profiled": False, "checked": False}
    torch.cuda.synchronize()
    event("warm")
    # Pre-profile self-check: exercises every helper used after the profiler stop (no lazy load after BASELINE) and
    # rejects mutation by the pre-check / warm calls.
    pre_bad = []
    for i in shapes:
        dm = meta_diff(snapshot_meta(data[i]), meta0[i])
        nh = cache_history_changed(data[i], cache0[i], slots0[i])
        if dm or nh:
            pre_bad.append(f"idx {i}: input mutated by pre-check/warm calls: meta {dm[:4]} cache_history_rows {nh}")
    torch.cuda.synchronize()
    tb = time.time()
    base = map_receipt(hash_files=True)
    man["exts_pre"] = loaded_exts(base)
    man["receipt_baseline"] = summarize_receipt(base, time.time() - tb)
    man["loaded_after_prepare"] = sorted(set(base["files"]) - set(rec_prep["files"]))
    rp_main = os.path.realpath(ext_file) if ext_file else None
    me = base["files"].get(rp_main) if rp_main else None
    man["ext_main"].update({"realpath": rp_main, "mapped": bool(me), "mapped_inode": me and me["inode"],
                            "mapped_dev": me and me["dev"], "mapped_sha256": me and me["sha256"],
                            "identity_ok": bool(me and me["identity_ok"] and me["sha256"] == man["ext_main"]["sha256"]),
                            "in_sys_modules": any(v["realpath"] == rp_main for v in man["exts_pre"].values())})
    rbad = list(pre_bad) + [x for x in base["problems"]]
    if a.label != "A_rnx4w" and not man["ext_main"]["identity_ok"]:
        rbad.append(f"main extension {ext_file} not mapped with matching inode/sha256")
    event("receipt_baseline")
    if rbad:
        man["status"] = "binary_receipt_fail" if not pre_bad else "precheck_fail"
        man["receipt_fail"] = rbad
        dump(man, a.manifest)
        print(f"KPIP_RECEIPT_FAIL {a.label} {rbad[:6]}", flush=True)
        sys.exit(5 if not pre_bad else 2)
    order, snaps = [], []
    cu = torch.cuda.cudart()
    cu.cudaProfilerStart()
    event("profiler_start")
    for i in shapes:
        for L in range(a.launches):
            g = i * 100 + L + 1
            meta_L = snapshot_meta(data[i])          # this launch's historical input metadata (before the launch)
            klprof_mark[(g,)](mark, i * 100 + L)
            sink += flush.sum()
            out = mod.kernel_fn(data[i], state)
            try:   # this launch's exact output + the K/V rows THIS launch wrote (slots from meta_L), owned copy
                raw, err = reference.collect(with_cache(meta_L, data[i]), out).clone(), None
            except Exception as ex:  # noqa: BLE001
                raw, err = None, f"collect: {ex!r}"[:200]
            del out
            snaps.append({"shape": i, "launch": L, "marker_grid": g, "meta": meta_L, "raw": raw, "err": err})
            order.append({"shape": i, "T": SHAPE_T[i], "launch": L, "marker_grid": g})
    torch.cuda.synchronize()
    cu.cudaProfilerStop()
    event("profiler_stop")
    man["order"] = order
    mid = map_receipt(hash_files=False, prior=base)
    mbad, mdiag = receipt_diff(base, mid)
    man["receipt_mid"] = {"fail": mbad, "diag": mdiag, "n_files": len(mid["files"])}
    # F4/F5: post-profile boundary (outside the profiler range): EVERY retained launch is checked
    man["profiled_checks"], man["post_checks"] = [], {}
    bad = [f"at profiler stop: {x}" for x in mbad]
    hist = {}
    for i in shapes:
        dm_end = meta_diff(snapshot_meta(data[i]), meta0[i])
        nh = cache_history_changed(data[i], cache0[i], slots0[i])
        hist[i] = {"meta_end_unchanged": not dm_end, "meta_end_diff": dm_end[:8], "cache_history_rows_changed": nh}
    for s in snaps:
        i, L = s["shape"], s["launch"]
        dm = meta_diff(s["meta"], meta0[i])
        rec = {"shape": i, "T": SHAPE_T[i], "launch": L, "marker_grid": s["marker_grid"], "role": "profiled",
               "meta_unchanged": not dm, "meta_diff": dm[:8], "raw_bytes": None, "raw_sha256": None,
               "numeric_ok": False, "msg": s["err"]}
        if s["raw"] is not None:
            rec["raw_bytes"] = int(s["raw"].numel())
            rec["raw_sha256"] = raw_sha(s["raw"])
            try:
                okp, mp = reference.check_implementation(with_cache(s["meta"], data[i]), s["raw"], weights)
            except Exception as ex:  # noqa: BLE001
                okp, mp = False, f"check raised {ex!r}"
            rec["numeric_ok"], rec["msg"] = bool(okp), str(mp)[:200]
        h = hist[i]
        rec["ok"] = bool(rec["numeric_ok"] and rec["meta_unchanged"] and h["meta_end_unchanged"]
                         and h["cache_history_rows_changed"] == 0)
        man["profiled_checks"].append(rec)
        print(f"KPIP_POST_LAUNCH {a.label} idx={i} launch={L} ok={rec['ok']} numeric={rec['numeric_ok']} "
              f"meta={rec['meta_unchanged']} hist={h['cache_history_rows_changed']} | {str(rec['msg'])[:80]}", flush=True)
        s["raw"] = s["meta"] = None
    want = [(i, L) for i in shapes for L in range(a.launches)]
    got = [(r["shape"], r["launch"]) for r in man["profiled_checks"]]
    passed = [r for r in man["profiled_checks"] if r["ok"]]
    man["profiled_check_counts"] = {"expected": len(want), "retained": len(snaps), "checked": len(got),
                                    "passed": len(passed), "failed": [[r["shape"], r["launch"]] for r in
                                                                      man["profiled_checks"] if not r["ok"]],
                                    "population_exact": got == want, "warm_checked": 0}
    if got != want:
        bad.append(f"checked population {got} != {want}")
    event("profiled_checks")
    for i in shapes:
        rs = [r for r in man["profiled_checks"] if r["shape"] == i]
        okp = len(rs) == a.launches and all(r["ok"] for r in rs)
        dpost = lc.make_data(lc.parse_case(lc.SCORED[i], SEED_POST + i), weights)
        o3 = mod.kernel_fn(dpost, state)
        torch.cuda.synchronize()
        okf, mf = reference.check_implementation(dpost, reference.collect(dpost, o3), weights)
        man["post_checks"][str(i)] = {"profiled_ok": bool(okp), "profiled_launches_checked": len(rs),
                                      "profiled_msg": "; ".join(f"L{r['launch']}:{'ok' if r['ok'] else 'FAIL'} {str(r['msg'])[:60]}" for r in rs)[:400],
                                      **hist[i], "post_fresh_ok": bool(okf), "post_fresh_msg": str(mf)[:200]}
        print(f"KPIP_POST {a.label} idx={i} profiled_all={okp} post_fresh={okf}", flush=True)
        if not (okp and okf):
            bad.append(i)
        del dpost, o3
    event("post_fresh")
    tq = time.time()
    post = map_receipt(hash_files=True)
    man["exts_post"] = loaded_exts(post)
    man["receipt_post"] = summarize_receipt(post, time.time() - tq)
    rdiff, rdiag = receipt_diff(base, post)
    man["receipt_diag"] = rdiag
    if man["exts_post"] != man["exts_pre"]:
        rdiff.append("extension modules changed during the run")
    man["receipt_diff"] = rdiff
    man["receipt_pseudo_diff"] = sorted(set(post["pseudo"]) ^ set(base["pseudo"]))   # diagnostic only
    event("receipt_post")
    if rdiff:
        bad.append("loaded binaries changed during the run")
    man["wall_s"] = round(time.time() - t0, 1)
    man["sink"] = int(sink)
    if bad:
        man["status"] = "postcheck_fail"
        man["post_fail"] = [str(b) for b in bad]
        dump(man, a.manifest)
        print(f"KPIP_POST_FAIL {a.label} {[str(b)[:120] for b in bad][:8]}", flush=True)
        sys.exit(2)
    man["status"] = "done"
    dump(man, a.manifest)
    print(f"KPIP_PROF_DONE {a.label} run={a.run_id} groups={len(order)} checked={len(passed)}/{len(want)} "
          f"sink={int(sink)} wall={man['wall_s']}s", flush=True)


if __name__ == "__main__":
    main()
