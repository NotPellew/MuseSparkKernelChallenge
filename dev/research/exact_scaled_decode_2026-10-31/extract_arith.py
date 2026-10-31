#!/usr/bin/env python3
"""Extract (AST + exact-anchor text match, NO import / execution of any candidate) the stage-conversion arithmetic of the
current decode WGS path and write receipts/extract_receipt.json with full hashes, line numbers and unique-anchor counts.

Sources (read-only):
  BASE   problems/decode_layer/stack/stack10r/cand_stack10rnx2w.py  md5 ae0e81fbe59dafdd818c769df12174a2 (known NEEDS_FIX full candidate)
  KP3    problems/decode_layer/kperm3_portable/fixtures/FIXTURE_cand_stack10rnx2w_kperm3.py md5 55bf2f5e... (KPERM3 fixture, reference only)
  SERV   problems/moe_w4a16/unitready/cand_push_c1b.py md5 832a2eae... (serving body)
Usage: .venv/bin/python -I extract_arith.py
"""
import ast, hashlib, importlib.util, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("kperm3_ast", os.path.join(ROOT, "problems/decode_layer/kperm3_portable/kperm3_ast.py"))
KA = importlib.util.module_from_spec(spec); spec.loader.exec_module(KA)

SRC = {
    "BASE": ("problems/decode_layer/stack/stack10r/cand_stack10rnx2w.py", "ae0e81fbe59dafdd818c769df12174a2"),
    "KP3": ("problems/decode_layer/kperm3_portable/fixtures/FIXTURE_cand_stack10rnx2w_kperm3.py", "55bf2f5e558b5e23ad86f328352cba82"),
    "SERV": ("problems/moe_w4a16/unitready/cand_push_c1b.py", "832a2eaefea0f102a92c17009a3010a7"),
}


def load(tag):
    p, md5 = SRC[tag]
    s = KA.Source(os.path.join(ROOT, p))
    assert s.md5() == md5, (tag, s.md5())
    name = s.cuda_const_name()
    node = s.module_assign(name).value
    cuda = node.value
    return s, name, cuda, hashlib.sha256(s.raw).hexdigest()


def count(hay, needle):
    return hay.count(needle)


def take_func(text, sig):
    i = text.index(sig)
    j = text.index("{", i)
    d = 0
    for k in range(j, len(text)):
        d += text[k] == "{"
        d -= text[k] == "}"
        if d == 0:
            return text[i:k + 1]
    raise SystemExit("unbalanced " + sig)


# statements the WGS stage loop executes (one text anchor each; whitespace-stripped line match, must be unique in the CUDA string)
STMT_COMMON = {
    "k16c": "const uint32_t k16c = 16u + p.zero;  // opaque 16: the scale decode's multiply stays an IMAD (FMA pipe)",
    "q_sel": "const uint32_t q = js == 0 ? cwg.x : js == 1 ? cwg.y : js == 2 ? cwg.z : cwg.w;",
    "dq4_call": "dq4(q, r0, r1, r2, r3);",
    "sw_sb": "const uint32_t sw = js < 2 ? scg.x : scg.y, sb = (uint32_t)(js & 1) * 2u;",
    "sgp": "const uint32_t sgp = __byte_perm(sw, 0u, 0x4040u | sb | ((sb + 1u) << 8)) * k16c + 0x5C005C00u;",
    "af01": "af[ci & 1][jj][0] = bmul2l(r0, sgp); af[ci & 1][jj][1] = bmul2h(r1, sgp);",
    "af23": "af[ci & 1][jj][2] = bmul2l(r2, sgp); af[ci & 1][jj][3] = bmul2h(r3, sgp);",
    "ld_code0": "uint4 cwn = *reinterpret_cast<const uint4*>(pc + (wp * 32 + lane) * 16);",
    "ld_code_n": "cwn = *reinterpret_cast<const uint4*>(pc + (((lg + 1) * 4 + wp) * 32 + lane) * 16);",
    "cwg": "const uint4 cwg = cwn;",
}
STMT_BASE_SC = {
    "ld_sc0": "uint2 scn = *reinterpret_cast<const uint2*>(pc + 8192 + (wp * 8 + g) * 8);",
    "ld_sc_n": "scn = *reinterpret_cast<const uint2*>(pc + 8192 + (((lg + 1) * 4 + wp) * 8 + g) * 8);",
    "scg": "const uint2 scg = scn;",
}
STMT_KP3_SC = {
    "ld_sc": "const uint2 scs = *reinterpret_cast<const uint2*>(pc + 8192 + (wp * 32 + lane) * 8);",
    "scg": "const uint2 scg = scs;",
}
EPI = {
    "TWO62": "constexpr float TWO62 = 4.611686018427388e18f;",
    "gsc_A": "const float gsc = p.gsA[e] * TWO62;",
    "gsc_B": "const float gsc = p.gsB[e] * TWO62;",
}


def line_hits(cuda, stmt):
    lines = [ln.strip() for ln in cuda.split("\n")]
    return [i for i, ln in enumerate(lines) if ln == stmt]


def main():
    out = {"tool": "extract_arith.py", "note": "AST/text extraction only: no candidate imported, executed or generated", "sources": {}}
    texts = {}
    for tag in SRC:
        s, name, cuda, sha = load(tag)
        out["sources"][tag] = {"path": SRC[tag][0], "md5": s.md5(), "sha256": sha, "cuda_const": name, "cuda_bytes": len(cuda.encode())}
        texts[tag] = (s, cuda)
    s, cuda = texts["BASE"]
    # --- helper functions (full text + sha) from BASE and SERV
    for tag in ("BASE", "SERV"):
        s2, c2 = texts[tag]
        fx = {}
        for sig in ("__device__ __forceinline__ uint32_t bmul2l(", "__device__ __forceinline__ uint32_t bmul2h(",
                    "__device__ __forceinline__ uint32_t bmul2(", "__device__ __forceinline__ void dq4("):
            n = count(c2, sig)
            body = take_func(c2, sig)
            fx[sig.split("(")[0].split()[-1]] = {"anchor_count": n, "sha256": hashlib.sha256(body.encode()).hexdigest(), "text": body}
        scdk = "#define SCDK(word, b, k16) (__byte_perm((word), 0u, 0x4040u | ((b) * 0x0101u)) * (k16) + 0x5C005C00u)"
        fx["SCDK"] = {"anchor_count": count(c2, scdk), "text": scdk}
        fx["TWO62"] = {"anchor_count": count(c2, EPI["TWO62"]), "text": EPI["TWO62"]}
        out.setdefault("device_functions", {})[tag] = fx
        assert all(v["anchor_count"] == 1 for v in fx.values()), (tag, {k: v["anchor_count"] for k, v in fx.items()})
    # BASE / SERV dq4 and bmul2l/h identical?
    dd = out["device_functions"]
    out["base_vs_serv_equal"] = {k: dd["BASE"][k]["sha256"] == dd["SERV"][k]["sha256"] for k in ("bmul2l", "bmul2h", "bmul2", "dq4")}
    assert all(out["base_vs_serv_equal"].values()), out["base_vs_serv_equal"]
    # --- the DQ7 branch lines inside dq4 (the executed branch, OKC_DQ7=1)
    dq4 = dd["BASE"]["dq4"]["text"]
    dq7_lines = [ln.strip() for ln in dq4.split("#if OKC_DQ7")[1].split("#endif")[0].split("\n") if ln.strip() and not ln.strip().startswith("//")]
    out["dq4_dq7_branch"] = dq7_lines
    assert dq7_lines == ["r1 = (q * 16u) & M;", "r2 = __funnelshift_l(q, q, 10) & M;",
                         "r3 = ((q * 64u) & 0x80C080C0u) | (__funnelshift_l(q, q, 14) & 0x01000100u);", "return;"], dq7_lines
    out["dq4_prelude"] = ["constexpr uint32_t M = 0x81C081C0u;", "r0 = q & M;"]
    assert "constexpr uint32_t M = 0x81C081C0u;" in dq4 and "  r0 = q & M;" in dq4
    # --- stage-loop statement anchors, by build
    def pin(tag, cuda_text, table):
        res = {}
        for k, st in table.items():
            hits = line_hits(cuda_text, st)
            res[k] = {"stmt": st, "line_hits_in_cuda_string": len(hits)}
        return res
    st = {}
    st["BASE"] = {**pin("BASE", cuda, STMT_COMMON), **pin("BASE", cuda, STMT_BASE_SC), **pin("BASE", cuda, EPI)}
    kp3 = texts["KP3"][1]
    st["KP3"] = {**pin("KP3", kp3, STMT_COMMON), **pin("KP3", kp3, STMT_KP3_SC), **pin("KP3", kp3, EPI)}
    serv = texts["SERV"][1]
    st["SERV"] = {**pin("SERV", serv, STMT_COMMON), **pin("SERV", serv, STMT_BASE_SC), **pin("SERV", serv, EPI)}
    out["stage_statements"] = st
    for tag, tab in st.items():
        for k, v in tab.items():
            if k in ("gsc_A", "gsc_B"):          # these two appear in the WGS epilogue wgs_epi_tile; other builds have the same text elsewhere
                assert v["line_hits_in_cuda_string"] >= 1, (tag, k)
            else:
                assert v["line_hits_in_cuda_string"] == 1, (tag, k, v)
    # --- defaults that decide which branch runs
    for d in ("#define OKC_WGSSC2 1", "#define OKC_WGSGS 2", "#define OKC_DQ7 0", "#define OKC_DQIMAD 1", "#define OKC_PRMTSC"):
        out.setdefault("defines_seen", {})[d] = count(cuda, d)
    # --- python-side facts (AST text), BASE
    py = {}
    for fn in ("_stored_pos", "_pack_codes_nat", "_wgs_copy", "_ma_scales_prmt_exact", "_ma_ext", "_moe_build"):
        t = s.func_text(fn)
        py[fn] = {"sha256": hashlib.sha256(t).hexdigest(), "lineno": s.func_def(fn).lineno}
    for nm in ("DQ7", "_REG_HJ", "_NP_E2M1", "_MA_SFX_IF_PRMT", "_MA_PRMT_SCALES", "NP_WGS_ONLY"):
        n = s.module_assign(nm)
        py[nm] = {"lineno": n.lineno, "value": ast.literal_eval(n.value)}
    out["python_side"] = py
    out["facts"] = {
        "accepted_scale_bytes": "0x08..0x7E (positive normal E4M3FN); _ma_scales_prmt_exact rejects any byte <0x08 or >0x7E in w13_sf or w2_sf",
        "DQ7_active": "DQ7=True (py) -> _ma_ext appends -DOKC_DQ7=1; _moe_build calls _ma_ext; so the DQ7 branch of dq4 is the executed one",
        "WGS_loop_defines": "OKC_WGS=1 OKC_NW=16 OKC_PRMTSC=1(suffix when scales exact) OKC_WGSSC2=1(default) OKC_WGSGS=2",
        "convention": "dq4 gives e2m1*2^-126 (bf16 subnormal for |v|=0.5); sgp = e4m3*2^64; product e2m1*e4m3*2^-62; epilogue gsc = gs*TWO62 (=2^62)",
    }
    os.makedirs(os.path.join(HERE, "receipts"), exist_ok=True)
    with open(os.path.join(HERE, "receipts", "extract_receipt.json"), "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
    print("extract OK:", {t: out["sources"][t]["md5"] for t in out["sources"]})
    print("base==serv helper sha:", out["base_vs_serv_equal"])
    print("python_side:", {k: v.get("lineno") for k, v in py.items()})


if __name__ == "__main__":
    main()
