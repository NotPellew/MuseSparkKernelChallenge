"""Review-only fault injection for the r12 LT install / restore path.

Replaces the cuBLASLt extension with a fake whose blobs always verify and whose
lt_gemm returns the exact BF16 reference, so the new algos really install on this
sm_120 GPU. Each scenario then breaks one part of the path.

usage: .venv-judge/bin/python fault_inject.py <cand.py>
"""
import importlib.util
import os
import sys

import torch

ROOT = "/home/yannic/Documents/Repos/MuseSparkKernelChallenge"
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "dev", "r5"))

import mock_libs  # noqa: E402

mock_libs.install()

import reference  # noqa: E402

A128_NEW = (66, 15, 1, 0, 1, 3, 35, 0, 5)
A256_NEW = (66, 17, 1, 0, 0, 0, 35, 0, 5)
A128_PREV = (66, 21, 4, 2, 0, 3, 35, 0, 5)
A256_PREV = (66, 135, 1, 0, 0, 2, 35, 0, 7)
NEW = {A128_NEW, A256_NEW}
PREV = {A128_PREV, A256_PREV}
CFG = {"build_raise_attrs": set(), "gemm_raise_attrs": set()}


class FakeAlgo:
    """Stands in for the compiled cuBLASLt extension: blobs carry their own attrs."""

    @staticmethod
    def _pack(attrs, wt):
        b = torch.zeros(72, dtype=torch.uint8)
        b[0] = wt
        for i, v in enumerate(attrs):
            b[1 + i] = v
        return b

    def lt_algo_attrs(self, blob):
        return torch.tensor([int(v) for v in blob[1:10]], dtype=torch.int64)

    def lt_algo_build(self, m, n, k, wt, attrs):
        a = tuple(int(v) for v in attrs.tolist())
        if a in CFG["build_raise_attrs"]:
            raise RuntimeError(f"injected build failure for {a}")
        return self._pack(a, wt)

    def lt_gemm(self, x, w, y, algo, ws, wt):
        a = tuple(int(v) for v in algo[1:10])
        if a in CFG["gemm_raise_attrs"]:
            raise RuntimeError(f"injected gemm failure for {a}")
        wd = w.double() if wt else w.double().T
        y.copy_((x.double() @ wd).to(torch.bfloat16))
        return y


def load(path):
    spec = importlib.util.spec_from_file_location("cand_fi", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod._LT["mod"] = FakeAlgo()
    mod._LT["err"] = None
    return mod


def _table_msg(state):
    out = []
    for layer, m in (("pooler", 128), ("pooler", 256)):
        c = state["table"].get((layer, m))
        out.append(f"poo{m}=" + (mod_fmt(c) if c else "MISSING"))
    return " ".join(out)


def mod_fmt(c):
    if c[0] != "lt":
        return c[0]
    a = c[1][2][3]
    return f"lt{'t' if c[1][1] else ''}:{a[0]}/{a[1]}/k{a[2]}r{a[3]}"


def check_state(mod, state, weights, tag, cases=True):
    bad = []
    for (layer, m), c in state["table"].items():
        if c[0] == "lt":
            lt = state.get("lt")
            if lt is None or c[1][2] not in lt["algos"]:
                bad.append((layer, m, "lt choice without a blob"))
        else:
            continue
    print(f"  [{tag}] {_table_msg(state)}")
    blobs = sorted((k[3][1], k[2]) for k in (state.get("lt") or {"algos": {}})["algos"])
    print(f"  [{tag}] blobs(tile,wt)={blobs} half-installed={bad} lt_wt={sorted((state.get('lt_wt') or {}))}")
    if not cases:
        return
    msg = []
    for layer, m in (("pooler", 128), ("pooler", 256), ("pooler", 96), ("pooler", 112),
                     ("pooler", 127), ("pooler", 144), ("pooler", 192), ("pooler", 224)):
        data = reference.generate_input(m, layer, seed=900 + m)
        out = mod.kernel_fn(data, state)
        torch.cuda.synchronize()
        ok, m2 = reference.check_implementation(data, out, weights)
        msg.append(f"m{m}:{'PASS' if ok else 'FAIL ' + m2}")
    print(f"  [{tag}] functional: " + " ".join(msg))


def scenario(mod, weights, tag, cfg=None, err_fail_attrs=frozenset()):
    CFG.update({"build_raise_attrs": set(), "gemm_raise_attrs": set()})
    CFG.update(cfg or {})
    real_err = mod._lt_err

    def patched(c, layer, m, n, state, weights, gen):
        attrs = tuple(int(v) for v in c[1][2][3])
        if attrs in err_fail_attrs:
            return f"INJECTED precision failure for {attrs[:2]}", 1e-2, 1e-4
        return real_err(c, layer, m, n, state, weights, gen)

    mod._lt_err = patched
    print(f"### {tag}")
    state = mod.prepare({k: v.clone() for k, v in weights.items()})
    check_state(mod, state, weights, tag)
    mod._lt_err = real_err
    return state


def main():
    cand = sys.argv[1]
    weights = reference.generate_weights(1234)
    mod = load(cand)
    scenario(mod, weights, "S0 both new algos install")
    scenario(mod, weights, "S1 new fails _lt_err -> restore prev", err_fail_attrs=NEW)
    scenario(mod, weights, "S2 new raises in lt_gemm -> restore prev", {"gemm_raise_attrs": NEW})
    scenario(mod, weights, "S3 only poo256 new fails (per-key independence)", err_fail_attrs={A256_NEW})
    scenario(mod, weights, "S4 new + prev both fail _lt_err (pre-LT entry kept)", err_fail_attrs=NEW | PREV)
    scenario(mod, weights, "S5 prev build raises, new algo fine (no restore needed)", {"build_raise_attrs": PREV})
    scenario(mod, weights, "S6 new fails and prev build raises (restore cannot land)",
             {"build_raise_attrs": PREV}, err_fail_attrs=NEW)
    print("### done")


if __name__ == "__main__":
    main()
