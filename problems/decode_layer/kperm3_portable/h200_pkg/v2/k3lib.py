"""KPERM3 gate library v2 (torch-free).  Contract/closure anchoring, candidate-role + qualified-base policy, expect schema,
final-state receipts and policy gates, late-load guard, result IO.  Written for review finding set F1/F3/F4/F5/F7 of
dev/research/kperm3_portable_review_sol_2026-10-31.md.  Nothing here imports a candidate.

Design rules (hard):
  * the release CONTRACT (json) is anchored externally: its md5 is a command-line argument, printed in the queue line;
  * every file the run opens/executes is a contract member and is re-hashed before every stage and at finalization;
  * a candidate is admissible only if (a) its manifest says role=candidate, (b) its base md5 is in the root-approved policy
    with a valid qualification receipt, (c) regenerating it under the candidate policy reproduces it byte-for-byte;
  * anything that cannot be validated is INVALID, never PASS.
"""
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "../../../../.."))
PKG = "problems/decode_layer/kperm3_portable"


class Invalid(Exception):
    pass


def md5_file(p):
    with open(p, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def md5_bytes(b):
    return hashlib.md5(b).hexdigest()


def rp(p):
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


def is_md5(s):
    return isinstance(s, str) and re.fullmatch(r"[0-9a-f]{32}", s) is not None


def canon(o):
    return json.dumps(o, sort_keys=True, separators=(",", ":"))


def digest(o):
    return md5_bytes(canon(o).encode())


# ------------------------------------------------------------------------------------------------ contract / closure
def load_contract(path, want_md5):
    got = md5_file(path)
    if not is_md5(want_md5) or got != want_md5:
        raise Invalid(f"contract md5 {got} != externally anchored {want_md5}")
    c = json.load(open(path))
    for k in ("schema", "prereg", "policy", "files", "params", "expect"):
        if k not in c:
            raise Invalid(f"contract missing {k}")
    if c["schema"] != "k3-contract-v2":
        raise Invalid("contract schema")
    if not c["files"]:
        raise Invalid("contract closure is empty")
    return c


def check_files(files, label="closure"):
    """files: {path: md5}.  Returns list of mismatches (empty = ok)."""
    bad = []
    for p, m in sorted(files.items()):
        try:
            g = md5_file(rp(p))
        except OSError as e:
            g = f"missing({e.strerror})"
        if g != m:
            bad.append(f"{p}: {g} != {m}")
    return bad


def require_closure(contract, extra=None, label="closure"):
    files = dict(contract["files"])
    files[contract["prereg"]["path"]] = contract["prereg"]["md5"]
    files[contract["policy"]["path"]] = contract["policy"]["md5"]
    for k, v in (extra or {}).items():
        if k in files and files[k] != v:
            raise Invalid(f"{label}: conflicting pin for {k}")
        files[k] = v
    bad = check_files(files)
    if bad:
        raise Invalid(f"{label}: {len(bad)} file(s) changed: {bad[:3]}")
    return len(files)


def must_have(contract, names):
    miss = [n for n in names if n not in contract["files"]]
    if miss:
        raise Invalid(f"contract closure lacks mandatory members {miss}")


# ------------------------------------------------------------------------------------------------ policy / candidate
def load_policy(contract):
    p = json.load(open(rp(contract["policy"]["path"])))
    if "bases" not in p or not isinstance(p["bases"], dict):
        raise Invalid("policy has no bases dict")
    return p


QUAL_SCHEMA = "base-qualification-v1"


def validate_qualification(path, md5, base_md5):
    """Base-owner receipt (contract proposal, to be confirmed by root/KernelLab): schema, base identity, qualified, runtime-qualified,
    one-layout-per-layer, and >= 2 PASS reviews from distinct vendors."""
    if md5_file(rp(path)) != md5:
        raise Invalid("qualification receipt md5")
    q = json.load(open(rp(path)))
    if q.get("schema") != QUAL_SCHEMA or q.get("base_md5") != base_md5:
        raise Invalid("qualification receipt schema / base identity")
    for k in ("qualified", "runtime_qualified", "one_layout_per_layer", "fp32_router_t_le_8", "bf16_boundaries"):
        if q.get(k) is not True:
            raise Invalid(f"qualification receipt: {k} is not true")
    rv = q.get("reviews") or []
    ok = [r for r in rv if r.get("verdict") == "PASS" and is_md5(r.get("report_md5", ""))]
    if len({r.get("vendor") for r in ok}) < 2:
        raise Invalid("qualification receipt: needs >= 2 PASS reviews from distinct vendors")
    return q


def policy_entry(policy, base_md5):
    e = policy["bases"].get(base_md5)
    if e is None:
        raise Invalid(f"base {base_md5} is not in the root-approved policy (ALLOWED_BASES.json bases are empty until root approves a reviewed, "
                      f"qualified successor)")
    for k in ("path", "qualification", "expect"):
        if k not in e:
            raise Invalid(f"policy entry for {base_md5} lacks {k}")
    return e


def check_candidate(B, A, contract, tmpdir):
    """F1: admissibility of candidate B over base A BEFORE any import.  Returns a dict of verified identities."""
    from_dir = os.path.dirname(os.path.abspath(__file__))
    must_have(contract, [f"{PKG}/h200_pkg/v2/make_kperm3_v2.py", f"{PKG}/kperm3_ast.py"])
    b, a = rp(B), rp(A)
    if os.path.basename(b).startswith("FIXTURE_"):
        raise Invalid("B is named FIXTURE_*: fixtures are never candidates")
    bm, am = md5_file(b), md5_file(a)
    # NOTE: candidate and fixture bytes carry no role marker and are legitimately identical for the same base; the role lives in the
    # manifest and the approval in the policy.  A renamed fixture is therefore refused by: no manifest / fixture-role manifest / base not approved.
    man_path = b + ".manifest.json"
    if not os.path.exists(man_path):
        raise Invalid("B has no generator manifest (candidate-role manifest required)")
    man = json.load(open(man_path))
    if man.get("role") != "candidate" or man.get("NOT_A_CANDIDATE_NEVER_TIME") is not False:
        raise Invalid(f"B manifest role {man.get('role')!r} / NOT_A_CANDIDATE {man.get('NOT_A_CANDIDATE_NEVER_TIME')!r}: not a candidate")
    if man["out"]["md5"] != bm or man["base"]["md5"] != am:
        raise Invalid("B manifest identities (out/base md5) do not match the files")
    gen = rp(f"{PKG}/h200_pkg/v2/make_kperm3_v2.py")
    if man.get("tool_md5") != md5_file(gen):
        raise Invalid("B manifest tool_md5 != pinned v2 generator")
    pol = load_policy(contract)
    ent = policy_entry(pol, am)
    if os.path.abspath(rp(ent["path"])) != os.path.abspath(a):
        raise Invalid("policy path for the approved base != A")
    q = validate_qualification(ent["qualification"]["path"], ent["qualification"]["md5"], am)
    os.makedirs(tmpdir, exist_ok=True)
    out = os.path.join(tmpdir, "cand_regen.py")
    if os.path.exists(out):
        raise Invalid("regeneration scratch exists")
    r = subprocess.run([sys.executable, gen, "--base", a, "--base-md5", am, "--out", out, "--role", "candidate",
                        "--allowed-bases", rp(contract["policy"]["path"]), "--contract-policy-md5", contract["policy"]["md5"]],
                       capture_output=True, text=True, timeout=300)
    if r.returncode != 0:
        raise Invalid(f"candidate-policy regeneration refused: {(r.stdout + r.stderr).strip()[-300:]}")
    if open(out, "rb").read() != open(b, "rb").read():
        raise Invalid("B is not byte-identical to the candidate-policy regeneration from A")
    rm = json.load(open(out + ".manifest.json"))
    if rm["edits"] != man["edits"] or rm["diff_md5"] != man["diff_md5"]:
        raise Invalid("B manifest edit report differs from the regeneration")
    return {"B": B, "B_md5": bm, "A": A, "A_md5": am, "tool_md5": man["tool_md5"], "diff_md5": man["diff_md5"],
            "qualification_md5": ent["qualification"]["md5"], "expect_A": ent["expect"], "policy_md5": contract["policy"]["md5"]}


# ------------------------------------------------------------------------------------------------ expect schema (F7)
REQ_T = {1, 8, 16, 32, 128, 256}


def validate_expect(e, who="expect"):
    """Hash-bound owner policy.  Every mandatory section must be present and non-trivial; no TEMPLATE/TBD text."""
    txt = json.dumps(e)
    if "TEMPLATE" in txt or "TBD" in txt:
        raise Invalid(f"{who}: TEMPLATE/TBD content")
    st = e.get("state")
    if not isinstance(st, dict) or len(st) < 3:
        raise Invalid(f"{who}: state section missing or trivial (<3 keys)")
    if not isinstance(e.get("bad_phrases"), list) or not e["bad_phrases"]:
        raise Invalid(f"{who}: bad_phrases missing")
    pm = e.get("phase_max_s")
    if not isinstance(pm, dict) or not pm or not all(isinstance(v, (int, float)) and math.isfinite(v) and v > 0 for v in pm.values()):
        raise Invalid(f"{who}: phase_max_s missing / not finite positive")
    pmx = e.get("prepare_max_s")
    if not isinstance(pmx, (int, float)) or not math.isfinite(pmx) or pmx <= 0:
        raise Invalid(f"{who}: prepare_max_s")
    mb = e.get("moe_build_of")
    if not isinstance(mb, dict) or not REQ_T <= {int(k) for k in mb}:
        raise Invalid(f"{who}: moe_build_of must name the per-T build for T in {sorted(REQ_T)}")
    if not isinstance(e.get("routes"), dict) or not e["routes"] or e["routes"].get("family") in (None, "TBD"):
        raise Invalid(f"{who}: routes section missing/unfilled")
    va = (e.get("variants") or {}).get("badscale")
    if not isinstance(va, dict) or not isinstance(va.get("state"), dict) or not va["state"]:
        raise Invalid(f"{who}: variants.badscale (exact fallback policy) missing")
    return e


def expect_for_variant(e, variant):
    if variant == "normal":
        return e
    v = e["variants"][variant]
    out = {k: e[k] for k in e if k != "variants"}
    out["state"] = dict(v["state"])
    for k in ("moe_build_of", "bad_phrases", "phase_max_s"):
        if k in v:
            out[k] = v[k]
    return out


# ------------------------------------------------------------------------------------------------ receipts (own copy)
def summarize(v, depth=0):
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    tn = type(v).__name__
    if tn == "Tensor":
        return "<tensor>"
    if isinstance(v, (set, frozenset, list, tuple)):
        xs = list(v)
        if len(xs) <= 64 and all(x is None or isinstance(x, (bool, int, float, str)) for x in xs):
            return sorted(xs, key=repr) if isinstance(v, (set, frozenset)) else xs
        return f"<{tn} len {len(xs)}>"
    if isinstance(v, dict):
        if depth < 2 and len(v) <= 64:
            return {str(k): summarize(x, depth + 1) for k, x in sorted(v.items(), key=lambda kv: repr(kv[0]))}
        return {"_keys": sorted(str(k) for k in v)}
    if callable(v):
        return "<callable>"
    return f"<{tn}>"


def receipt_of(st, mod, ts):
    r = {k: summarize(v) for k, v in st.items() if isinstance(k, str)}
    for k, v in st.items():
        if isinstance(k, str):
            r["has:" + k] = v is not None
            if isinstance(v, dict):
                r["keys:" + k] = sorted(str(x) for x in v)
    for name in ("R_FP32_MAX_T", "NP_O1", "NP_WGS_ONLY"):
        if hasattr(mod, name):
            r["mod:" + name] = summarize(getattr(mod, name))
    fn = getattr(mod, "_np_moe_build_of", None)
    if fn is not None:
        r["moe_build_of"] = {str(t): str(fn(int(t), st.get("ma_sfx", ()))) for t in ts}
    return r


def gate_state(rec, exp, prep_log, prep_s):
    """-> list of reasons; empty = PASS.  Finite/budgeted prepare, complete mandatory validation, per-T build policy, bad phrases."""
    why = []
    for k, v in exp["state"].items():
        if rec.get(k, "<absent>") != v:
            why.append(f"state {k} = {rec.get(k, '<absent>')!r}, want {v!r}")
    for t, want in exp["moe_build_of"].items():
        got = (rec.get("moe_build_of") or {}).get(str(t), "<absent>")
        if got != str(want):
            why.append(f"moe build at T={t}: {got!r}, want {want!r}")
    hits = sorted({p for p in exp["bad_phrases"] if p in prep_log})
    if hits:
        why.append(f"prepare log contains {hits}")
    ph, prev = {}, 0.0
    for mm in re.finditer(r"^\[np1b\] t= *([\d.]+)s (.+)$", prep_log, re.M):
        t = float(mm.group(1))
        ph[mm.group(2).strip()] = round(t - prev, 1)
        prev = t
    for name, mx in exp["phase_max_s"].items():
        if name not in ph:
            why.append(f"mandatory validation phase '{name}' missing from the prepare log (incomplete validation)")
        elif not math.isfinite(ph[name]) or ph[name] >= mx:
            why.append(f"phase '{name}' {ph[name]} s >= {mx} s")
    if not isinstance(prep_s, (int, float)) or not math.isfinite(prep_s) or prep_s <= 0:
        why.append(f"prepare time not finite/positive: {prep_s!r}")
    elif prep_s > exp["prepare_max_s"]:
        why.append(f"prepare {prep_s:.1f} s > {exp['prepare_max_s']} s")
    return why


# ------------------------------------------------------------------------------------------------ late loads / threads
class LoadGuard:
    """Records torch extension builds and thread starts; `arm()` marks the end of prepare, afterwards any load/thread is 'late'."""

    def __init__(self):
        self.events, self.phase, self.threads0 = [], "import", set()
        self._patched = False

    def install(self):
        try:
            import torch.utils.cpp_extension as ce
        except Exception:
            return
        for nm in ("load_inline", "load"):
            orig = getattr(ce, nm, None)
            if orig is None or getattr(orig, "_k3_guard", False):
                continue

            def mk(orig=orig, nm=nm):
                def w(*a, **k):
                    self.events.append((self.phase, nm, str((a[0] if a else k.get("name")))))
                    return orig(*a, **k)
                w._k3_guard = True
                return w
            setattr(ce, nm, mk())
        self._patched = True

    def begin_prepare(self):
        import threading
        self.phase = "prepare"
        self.threads0 = {t.ident for t in threading.enumerate()}

    def arm(self):
        self.phase = "post"

    def late(self):
        import threading
        loads = [e for e in self.events if e[0] == "post"]
        alive = [t.name for t in threading.enumerate() if t.ident not in self.threads0 and t.is_alive() and t is not threading.main_thread()]
        return {"late_loads": loads, "late_threads": alive}


# ------------------------------------------------------------------------------------------------ result IO
def write_json(path, obj):
    if os.path.exists(path):
        raise Invalid(f"refusing to overwrite {path}")
    tmp = path + ".tmp"
    with open(tmp, "x") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
    os.rename(tmp, path)


def seal_receipt(obj):
    o = dict(obj)
    o.pop("receipt_digest", None)
    o["receipt_digest"] = digest(o)
    return o


def verify_receipt(obj):
    o = dict(obj)
    d = o.pop("receipt_digest", None)
    return d is not None and d == digest(o)


def now():
    return time.time()


def derive_expect_b(ea):
    """B-side expect = the owner-confirmed A expect (validated) + kperm3 / moe_layout facts.  Deterministic; the contract pins the file."""
    validate_expect(ea, "expect_A")
    if "kperm3" in ea["state"]:
        raise Invalid("A expect already carries kperm3")
    if ea["state"].get("moe_layout", "wgs_only") != "wgs_only":
        raise Invalid("A expect: moe_layout is not wgs_only in the normal state")
    b = json.loads(canon(ea))
    b["state"]["kperm3"] = 1
    b["state"]["moe_layout"] = "wgs_only"
    b["variants"]["badscale"]["state"]["kperm3"] = 0
    b["_doc"] = "KPERM3 B-side expect derived by k3lib.derive_expect_b from the owner-confirmed A expect"
    return b


def check_expects(contract, ent_expect_A):
    """A expect = the policy-bound file; B expect = contract-pinned file that equals derive_expect_b(A)."""
    pa = rp(ent_expect_A["path"])
    if md5_file(pa) != ent_expect_A["md5"]:
        raise Invalid("policy-bound A expect md5")
    ea = json.load(open(pa))
    pb = contract["expect"]["kperm3"]
    if md5_file(rp(pb["path"])) != pb["md5"]:
        raise Invalid("contract-pinned B expect md5")
    if canon(json.load(open(rp(pb["path"])))) != canon(derive_expect_b(ea)):
        raise Invalid("B expect is not derive_expect_b(A expect)")
    return {"base": ent_expect_A, "kperm3": pb}


GATE1_STAGES = ("warm_A", "warm_B", "cpu", "check_A", "check_B", "badscale_A", "badscale_B", "build")


def verify_gate1(path, want_digest, contract_md5, contract, A_md5, B_md5, test):
    """F3: structured exact-closure prerequisite.  Returns the verified receipt; raises Invalid on anything off."""
    r = json.load(open(path))
    if not verify_receipt(r) or r.get("receipt_digest") != want_digest:
        raise Invalid("gate1 receipt digest invalid / differs from the externally supplied digest")
    if r.get("schema") != "k3-gate1-receipt-v2" or r.get("status") != "PASS_CORRECTNESS":
        raise Invalid("gate1 receipt schema / status")
    if bool(r.get("test_only")) != bool(test):
        raise Invalid("gate1 receipt test_only mismatch")
    for k, v in (("contract_md5", contract_md5), ("A_md5", A_md5), ("B_md5", B_md5), ("prereg_md5", contract["prereg"]["md5"]),
                 ("policy_md5", contract["policy"]["md5"])):
        if r.get(k) != v:
            raise Invalid(f"gate1 receipt {k} = {r.get(k)!r}, want {v!r}")
    out = r["out"]
    for st in GATE1_STAGES:
        e = r["stages"].get(st)
        if not e:
            raise Invalid(f"gate1 receipt lacks stage {st}")
        f = os.path.join(out, e["file"])
        if not os.path.exists(f):
            raise Invalid(f"gate1 stage file missing: {f}")
        o = json.load(open(f))
        if "receipt_digest" in o:
            if not verify_receipt(o) or o["receipt_digest"] != e["digest"] or o.get("ok") is not True or o.get("contract_md5") != contract_md5:
                raise Invalid(f"gate1 stage {st}: sealed result invalid / not ok / foreign contract")
            if bool(o.get("test_only")) != bool(test):
                raise Invalid(f"gate1 stage {st}: test_only mismatch")
        elif md5_file(f) != e["digest"]:
            raise Invalid(f"gate1 stage {st}: file digest changed")
    return r


GATE2_STAGES = ("soak", "change", "memcheck_control_clean", "memcheck_control_bad", "memcheck_cases", "synccheck_control_clean",
                "synccheck_control_bad", "synccheck_cases")


def verify_gate2(path, want_digest, contract_md5, contract, A_md5, B_md5, gate1_digest, test):
    r = json.load(open(path))
    if not verify_receipt(r) or r.get("receipt_digest") != want_digest:
        raise Invalid("gate2 receipt digest invalid / differs from the supplied digest")
    if r.get("schema") != "k3-gate2-receipt-v2" or r.get("status") != "PASS_PREJUDGE" or bool(r.get("test_only")) != bool(test):
        raise Invalid("gate2 receipt schema / status / test_only")
    for k, v in (("contract_md5", contract_md5), ("A_md5", A_md5), ("B_md5", B_md5), ("gate1_digest", gate1_digest),
                 ("prereg_md5", contract["prereg"]["md5"]), ("policy_md5", contract["policy"]["md5"])):
        if r.get(k) != v:
            raise Invalid(f"gate2 receipt {k} = {r.get(k)!r}, want {v!r}")
    for st in GATE2_STAGES:
        e = r["stages"].get(st)
        if not e:
            raise Invalid(f"gate2 receipt lacks stage {st}")
        if "file" in e:
            f = os.path.join(r["out"], e["file"])
            o = json.load(open(f))
            if not verify_receipt(o) or o["receipt_digest"] != e["digest"] or o.get("ok") is not True or bool(o.get("test_only")) != bool(test):
                raise Invalid(f"gate2 stage {st}: sealed result invalid")
    return r


J2Q_SCHEMA = "j2v2-qualification-v1"
KEEP_EXT_DECODE = {"muse_cublaslt_v1", "gld_cublaslt_f32_v1"}
SOL_REQUIRED = ["h200/sol_check.py", "h200/replica_core.py", "problems/decode_layer/TASK.md", "dev/tools/sol_gate.py", "dev/tools/sol_gate_v211.py",
                "dev/tools/sol_gate_v21_registry.json"]


def required_pins_of(abjob_path):
    import ast
    t = ast.parse(open(rp(abjob_path)).read())
    for n in t.body:
        if isinstance(n, ast.Assign) and any(isinstance(x, ast.Name) and x.id == "REQUIRED_PINS" for x in n.targets):
            return list(ast.literal_eval(n.value))
    raise Invalid("abjob.py has no REQUIRED_PINS list")


def validate_j2_qualification(path, md5, abjob_path):
    """The A/B harness must be separately reviewed, resealed and hash-bound; an unqualified / evolving harness is refused."""
    if md5_file(rp(path)) != md5:
        raise Invalid("J2 qualification receipt md5")
    q = json.load(open(rp(path)))
    if q.get("schema") != J2Q_SCHEMA or q.get("reviewed") is not True or q.get("resealed") is not True:
        raise Invalid("J2 qualification: schema / reviewed / resealed")
    ok = [r for r in (q.get("reviews") or []) if r.get("verdict") == "PASS" and is_md5(r.get("report_md5", ""))]
    if len({r.get("vendor") for r in ok}) < 2:
        raise Invalid("J2 qualification: needs >= 2 PASS reviews from distinct vendors")
    hf = q.get("harness_files") or {}
    need = set(required_pins_of(abjob_path)) | set(SOL_REQUIRED)
    miss = sorted(need - set(hf))
    if miss:
        raise Invalid(f"J2 qualification does not cover mandatory members {miss[:4]}")
    bad = check_files(hf)
    if bad:
        raise Invalid(f"J2 harness changed since qualification: {bad[:3]}")
    return q
