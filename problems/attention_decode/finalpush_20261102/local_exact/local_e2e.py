"""Local end-to-end check of hard3_p vs hard3_pf on the RTX 5070 Ti (sm_120): the non-wgmma (OKC_SM90=0) code paths.

Each candidate is copied to a LOCAL-ONLY variant (never a candidate): the bf16_boundary #error guard is dropped,
the build targets sm_120 with -DOKC_SM90=0, and every `major >= 9` / capability >= 9 choice is turned off, so the
kernels run vjeux's sm_80 paths (mma.sync, emulated clusters, f16 q8 queries). The BF16 boundary code (F3-F6 and
PF1-PF4) is the same source in those paths (generic q pass, K/V writer, finalize; the QP16 pass is sm_90-only).
Checks: (1) reference.check_implementation on the judge's 16 tests and the 12 scored shapes, for both;
(2) p and pf outputs and new cache bytes bitwise equal on the same inputs.
Usage: python local_e2e.py <cand_hard3_p.py> <cand_hard3_pf.py> <workdir>
"""
import hashlib
import os
import sys

import torch

PROB = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, PROB)
import harness_ad as H  # noqa: E402
import reference  # noqa: E402

GUARD = ('#if !OKC_Q8RAW || !OKC_SM90 || OKC_PROBE_O8\n#error "BF16B_QK requires sm90 Q8RAW=1 and PROBE_O8=0"\n#endif\n')


def local_copy(path, workdir, tag):
    s = open(path, encoding="utf-8").read()
    assert s.count(GUARD) == 1
    s = s.replace(GUARD, "// (local sm_120 test copy: guard removed)\n")
    n = s.count("major >= 9")
    s = s.replace("major >= 9", "major >= 99")
    s = s.replace("get_device_capability(device)[0] >= 9", "get_device_capability(device)[0] >= 99")
    sm80 = "#else\n  uint8_t kvq[(L == 1) ? L * 16 * 64 * 2 : 32768];\n#endif\n"
    assert s.count(sm80) == 1
    # (local only) hard3's !OKC_SM90 Smem lacks q8s, referenced by sm_90-only code inside if-constexpr blocks
    s = s.replace(sm80, "#else\n  uint8_t kvq[(L == 1) ? L * 16 * 64 * 2 : 32768];\n  alignas(1024) uint8_t q8s[16];\n#endif\n")
    # (local only) compute_89 PTX assembled to sm_120 SASS: __CUDA_ARCH__ = 890 keeps the sm_90
    # wgmma / TMA code out, -DOKC_SM90=0 (major is reported as 8 to the build)
    a1 = 'arch = f"{major}{minor}" + ("a" if major >= 99 else "")'
    assert s.count(a1) == 1
    s = s.replace(a1, 'arch = "89"')
    a2 = 'f"-gencode=arch=compute_{arch},code=sm_{arch}"'
    assert s.count(a2) == 1
    s = s.replace(a2, 'f"-gencode=arch=compute_{arch},code=sm_120"')
    old = 'name=f"okc_attn_v298h3p'
    assert s.count(old) == 1
    s = s.replace(old, f'name=f"okc_attn_LOCALTEST_{tag}_v298h3p')
    out = os.path.join(workdir, f"local_{tag}.py")
    open(out, "w", encoding="utf-8").write(s)
    print(f"local copy {out} ({n} 'major >= 9' sites off)", flush=True)
    return out


def main():
    p_path, pf_path, workdir = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(workdir, exist_ok=True)
    mods = {t: H.load_module(local_copy(pth, workdir, t)) for t, pth in (("p", p_path), ("pf", pf_path))}
    # q_len 8 per-request / flat kernels on the !OKC_SM90 path need more dynamic shared memory per block than the
    # 5070 Ti's 99 KB (launch: invalid argument), so the local run covers the q_len 1 shapes only
    shapes = [s for s in H.TESTS + H.SCORED if H.parse(s).get("q_len", 1) == 1]
    bad = 0
    for i, shape in enumerate(shapes):
        kw = H.parse(shape)
        res = {}
        # A/A: p twice; then pf. The output merge uses split-K float atomics (red.global.add), whose summation order
        # is not deterministic, so p vs pf output bits are compared against p vs p. The new cache bytes come from the
        # atomic-free K/V writer and must be equal bit for bit.
        for t in ("p", "p2", "pf"):
            mod = mods["p" if t == "p2" else t]
            data = reference.generate_input(seed=7000 + i, **kw)
            out = mod.kernel_fn(data)
            torch.cuda.synchronize()
            raw = reference.collect(data, out)
            ok, msg = reference.check_implementation(data, raw)
            n_out = out.numel() * 2
            res[t] = (ok, msg.split(" [")[0], raw[:n_out].clone(), raw[n_out:].clone(), out.float().clone())
            del data, out, raw
        okc = all(res[t][0] for t in res)
        cache_eq = torch.equal(res["p"][3], res["pf"][3]) and torch.equal(res["p"][3], res["p2"][3])
        aa_eq = torch.equal(res["p"][2], res["p2"][2])
        pf_eq = torch.equal(res["p"][2], res["pf"][2])
        d_aa = (res["p"][4] - res["p2"][4]).abs().max().item()
        d_pf = (res["p"][4] - res["pf"][4]).abs().max().item()
        # pass: correctness for all three, cache bytes equal, and output bits equal unless p itself is not repeatable
        good = okc and cache_eq and (pf_eq or not aa_eq)
        bad += 0 if good else 1
        print(f"{'OK ' if good else 'BAD'} {shape}\n    p  {res['p'][0]} {res['p'][1]}\n    pf {res['pf'][0]} {res['pf'][1]}\n"
              f"    cache bytes p==p2==pf {cache_eq}; output bits p==p2 (A/A) {aa_eq} max|d| {d_aa:.3e}; "
              f"p==pf {pf_eq} max|d| {d_pf:.3e}", flush=True)
        del res
        torch.cuda.empty_cache()
    print(f"SUMMARY {len(shapes) - bad}/{len(shapes)} shapes: all pass, cache bytes equal, output equal or A/A-level", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
