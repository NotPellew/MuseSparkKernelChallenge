#!/usr/bin/env python3
"""KPERM3 A/B adapter v2: refuses to build a J2v2 manifest unless EVERYTHING upstream is valid.  It builds a manifest only; it runs nothing.

  python3 ab_adapter.py --contract K.json --contract-md5 M --cand B.py --base A.py --gate1-receipt R1 --gate1-digest D1
        --gate2-receipt R2 --gate2-digest D2 --j2-qual Q.json --j2-qual-md5 M --out-dir FRESH [--dry-run]

Refusals (each INVALID, exit 3): contract/closure drift; B not an admissible candidate over an approved+qualified A (F1); Gate 1 / Gate 2
receipts invalid or for other identities (F3); the J2v2 harness not covered by a separate reviewed + resealed qualification receipt that
pins every REQUIRED_PINS member and the full SOL closure; A/A keep-list != exactly {muse_cublaslt_v1, gld_cublaslt_f32_v1} (decode family);
Lt sources (tt_lt__LT_CPP, tt_lt__lt_build, _gld_lt_prepare) not byte-identical between A and B; a TEMPLATE/insufficient expect (F7).
On success it asks J2v2's own make_aa.py / mk_manifest.py for the manifest, then ADDS the KPERM3 closure (contract files, policy, qualification,
receipts) to the manifest pins so the J2 job re-hashes them, and writes a new sealed manifest + md5.  The 1 % decode floor, estimator and
thresholds are J2v2's and are not changed here.
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "../.."))
import k3lib as K  # noqa: E402
import launchlib as L  # noqa: E402
from kperm3_ast import Source  # noqa: E402

TAG = "KPERM3_AB_ADAPTER"
J = "dev/research/portable_jobs_2026-10-31/j2v2"


def lt_identical(A, B, names):
    sa, sb = Source(K.rp(A)), Source(K.rp(B))
    for n in names:
        try:
            ta = sa.func_text(n)
            tb = sb.func_text(n)
        except ValueError:
            ta = sa.raw[slice(*sa.span(sa.module_assign(n)))]
            tb = sb.raw[slice(*sb.span(sb.module_assign(n)))]
        if ta != tb:
            raise K.Invalid(f"Lt source node {n} differs between A and B")


def main():
    ap = argparse.ArgumentParser()
    for k in ("contract", "contract-md5", "cand", "base", "gate1-receipt", "gate1-digest", "gate2-receipt", "gate2-digest", "j2-qual", "j2-qual-md5", "out-dir"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--keep-ext", default="muse_cublaslt_v1,gld_cublaslt_f32_v1")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    try:
        C = K.load_contract(a.contract, a.contract_md5)
        K.require_closure(C, None, "adapter")
        if os.path.exists(a.out_dir):
            raise K.Invalid("out dir exists")
        ident = K.check_candidate(a.cand, a.base, C, os.path.join("/tmp", f"k3_ab_regen_{os.getpid()}"))
        g1 = K.verify_gate1(a.gate1_receipt, a.gate1_digest, a.contract_md5, C, ident["A_md5"], ident["B_md5"], L.TEST)
        K.verify_gate2(a.gate2_receipt, a.gate2_digest, a.contract_md5, C, ident["A_md5"], ident["B_md5"], a.gate1_digest, L.TEST)
        q = K.validate_j2_qualification(a.j2_qual, a.j2_qual_md5, f"{J}/abjob.py")
        keep = set(a.keep_ext.split(","))
        if keep != K.KEEP_EXT_DECODE:
            raise K.Invalid(f"A/A keep list must be exactly {sorted(K.KEEP_EXT_DECODE)}, got {sorted(keep)}")
        lt_identical(a.base, a.cand, C["params"]["lt_nodes"])
        exp = K.check_expects(C, ident["expect_A"])
        if a.dry_run:
            print(f"{TAG} DRY-RUN OK: all upstream prerequisites valid; no manifest written", flush=True)
            return 0
        os.makedirs(a.out_dir)
        eb = K.rp(exp["kperm3"]["path"])
        aa = os.path.join(a.out_dir, "aa_arm_of_A.py")
        r = subprocess.run([sys.executable, K.rp(f"{J}/make_aa.py"), K.rp(a.base), aa, "--keep", a.keep_ext], capture_output=True, text=True, timeout=300)
        if r.returncode:
            raise K.Invalid(f"make_aa failed: {r.stderr[-200:]}")
        import re
        rule = json.loads(re.search(r"\{.*\}", r.stdout, re.S).group(0))
        rf = os.path.join(a.out_dir, "aa_rule.json")
        K.write_json(rf, rule)
        mf = os.path.join(a.out_dir, "manifest_stage.json")
        r = subprocess.run([sys.executable, K.rp(f"{J}/mk_manifest.py"), mf, "--tag", "KPERM3_AB", "--a", a.base, "--b", a.cand, "--aa", aa,
                            "--ea", exp["base"]["path"], "--eb", exp["kperm3"]["path"], "--eaa", exp["base"]["path"], "--aa-rule", rf,
                            "--out-dir", C["params"]["ab_out_dir"] + "_" + ident["B_md5"][:8], "--labels", "KPERM3_FASTER,KPERM3_SLOWER,EQUIVALENT,UNRESOLVED",
                            "--blocks", str(C["params"]["ab_blocks"]), "--reps", str(C["params"]["ab_reps"])], capture_output=True, text=True, timeout=300)
        if r.returncode:
            raise K.Invalid(f"mk_manifest failed: {r.stderr[-300:]}")
        m = json.load(open(mf))
        extra = dict(C["files"])
        extra[C["prereg"]["path"]] = C["prereg"]["md5"]
        extra[C["policy"]["path"]] = C["policy"]["md5"]
        for k, v in q["harness_files"].items():
            if k in m["pins"] and m["pins"][k] != v:
                raise K.Invalid(f"J2 pin {k} differs between the manifest and the qualification receipt")
            extra[k] = v
        for k, v in extra.items():
            m["pins"][k] = v
        m["pins"][a.gate1_receipt] = K.md5_file(K.rp(a.gate1_receipt))
        m["pins"][a.gate2_receipt] = K.md5_file(K.rp(a.gate2_receipt))
        m["pins"][a.j2_qual] = a.j2_qual_md5
        m["pins"][a.contract] = a.contract_md5
        m["_kperm3"] = {"contract_md5": a.contract_md5, "gate1_digest": a.gate1_digest, "gate2_digest": a.gate2_digest, "B_md5": ident["B_md5"]}
        final = os.path.join(a.out_dir, "manifest_kperm3_ab.json")
        K.write_json(final, m)
        with open(final + ".md5", "x") as f:
            f.write(K.md5_file(final) + "\n")
        print(f"{TAG} OK manifest {final} md5 {K.md5_file(final)}\nqueue line: bash {J}/run_job.sh {final} {K.md5_file(final)}", flush=True)
        return 0
    except (K.Invalid, OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
        print(f"{TAG} INVALID reason={type(e).__name__}: {e}", flush=True)
        return 3


if __name__ == "__main__":
    sys.exit(main())
