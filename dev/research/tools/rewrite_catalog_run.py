#!/usr/bin/env python3
"""rewrite_catalog_run.py: run every entry of the 2026-10-29w rewrite catalog through rewrite_check_v2.py (CPU only).

  .venv/bin/python dev/research/tools/rewrite_catalog_run.py            # all entries, table to stdout
  .venv/bin/python dev/research/tools/rewrite_catalog_run.py E10 E20b   # some entries
  .venv/bin/python dev/research/tools/rewrite_catalog_run.py --show E10 # print the exact rewrite_check_v2 command

Every run uses --bf16-inputs (inputs are bf16 in the problems; f32_* stay fp32). `expect` is what the entry should show: "exact" (fp64 equal, both sides within tol) or "lossy" (a control that should
come out DIFFERENT in fp64; it shows why a trick is not exact). Shapes are real widths where cheap, smaller otherwise.
"""
import json, shlex, subprocess, sys
from pathlib import Path

TOOL = Path(__file__).with_name("rewrite_check_v2.py")
E = []
def add(id, name, lhs, rhs, vars, tol=0.03, sim="bf16", expect="exact", trials=5):
    E.append(dict(id=id, name=name, lhs=lhs, rhs=rhs, vars=vars, tol=tol, sim=sim, expect=expect, trials=trials))

# --- RMSNorm scale / eps family
add("E1", "Yannic's RMS eps trick", "rmsnorm(alpha**2 * x, eps) * w", "rmsnorm(x, eps / alpha**4) * w",
    ["x=8x4096", "w=4096", "alpha=scalar:0.25:4", "eps=const:1e-6"])
add("E2", "any per-row scalar through RMS (wide range)", "rmsnorm(c * x, 1e-8)", "rmsnorm(x, 1e-8 / c**2)",
    ["x=8x4096:normal:0:0.01", "c=scalar:0.001:1000"], tol=0.015)
add("E3", "A1/R1b: drop 1/rho(s1) on the pooler path (eps -> 1e-5*rho(s1)^2)",
    "rmsnorm(mm(st(rmsnorm(f32_x, 1e-5) * w), P), 1e-5)", "rmsnorm(mm(st(f32_x * w), P), 1e-5 * (mean(f32_x**2) + 1e-5))",
    ["f32_x=4x8192:normal:0:20", "w=8192:normal:1:0.1", "P=8192x4096:normal:0:0.011"], tol=0.015, sim="fp32", trials=2)
add("E4", "A1/O1: defer 1/rho(s1) into the router epilogue",
    "sigmoid(0.17678 * mm(st(rmsnorm(f32_x, 1e-5) * w), f32_R))", "sigmoid(0.17678 * rsqrt(mean(f32_x**2) + 1e-5) * mm(st(f32_x * w), f32_R))",
    ["f32_x=4x8192:normal:0:20", "w=8192:normal:1:0.1", "f32_R=8192x256:normal:0:0.03"], tol=1e-3, sim="fp32", trials=3)
add("E5", "A2: SwiGLU alpha factoring (alpha = 1/rho(p) applied in the W13 epilogue)",
    "mm(silu(mm(a * x, Wg)) * mm(a * x, Wu), W2)", "mm(silu(a * mm(x, Wg)) * (a * mm(x, Wu)), W2)",
    ["x=4x4096", "Wg=4096x1024:normal:0:0.0156", "Wu=4096x1024:normal:0:0.0156", "W2=1024x1024:normal:0:0.03",
     "a=scalar:0.3:3"], tol=0.015, sim="fp32", trials=3)
add("E6", "A3: drop alpha^2 into the post-expert eps", "rmsnorm(a**2 * mm(y, W2) * w, 1e-8)", "rmsnorm(mm(y, W2) * w, 1e-8 / a**4)",
    ["y=4x4096", "W2=4096x1024:normal:0:0.0156", "w=1024:normal:1:0.1", "a=scalar:0.01:3"], tol=0.015, sim="fp32", trials=3)
add("E7", "NEW: drop the W2 NVFP4 global scale gs2 (post-expert norm absorbs it)",
    "rmsnorm(gs * mm(y, Q) * w, 1e-8)", "rmsnorm(mm(y, Q) * w, 1e-8 / gs**2)",
    ["y=4x4096", "Q=4096x1024:e2m1", "w=1024:normal:1:0.1", "gs=scalar:1e-6:1e-4"], tol=0.015, sim="fp32", trials=3)
add("E7c", "control: W13 global scale gs13 cannot pass silu", "silu(gs * g)", "gs * silu(g)",
    ["g=4x1024:normal:0:3", "gs=scalar:0.3:3"], expect="lossy")
add("E8", "NEW: drop top-k renorm 1/(sum sc + 1e-15) (unpooler + rms(f) absorb it)",
    "rmsnorm(mm((t1 * y1 + t2 * y2) / (t1 + t2 + 1e-15), U) * w, 1e-8)",
    "rmsnorm(mm(t1 * y1 + t2 * y2, U) * w, 1e-8 * (t1 + t2 + 1e-15)**2)",
    ["y1=4x4096", "y2=4x4096", "U=4096x2048:normal:0:0.0156", "w=2048:normal:1:0.1", "t1=scalar:0.01:1", "t2=scalar:0.01:1"],
    tol=0.015, sim="fp32", trials=3)
add("E9", "NEW: per-pair c_e = w_e/rho_e moved past the unpooler (MoE writes unscaled y_e, no combine)",
    "mm(st(c1 * f32_y1 + c2 * f32_y2), U)", "c1 * mm(st(f32_y1), U) + c2 * mm(st(f32_y2), U)",
    ["f32_y1=4x4096:normal:0:30", "f32_y2=4x4096:normal:0:0.5", "U=4096x8192:normal:0:0.0156", "c1=scalar:0.0005:0.05",
     "c2=scalar:0.01:1"], tol=0.015, sim="fp32", trials=3)
# --- attention
add("E10", "NEW: drop softmax 1/l (output RMS absorbs it, eps -> eps*l^2)",
    "rmsnorm(mm(softmax(s), V), 1e-5)", "rmsnorm(mm(exp(s - rowmax(s)), V), 1e-5 * sum(exp(s - rowmax(s)))**2)",
    ["s=16x2048:normal:0:3", "V=2048x64"], sim="fp32")
add("E11", "NEW: drop v_scale (output RMS absorbs it)", "rmsnorm(mm(softmax(s), vs * V), 1e-5)",
    "rmsnorm(mm(softmax(s), V), 1e-5 / vs**2)", ["s=16x2048:normal:0:3", "V=2048x64", "vs=scalar:0.01:4"], sim="fp32")
add("E12", "softmax shift invariance (online softmax)", "softmax(s + c)", "softmax(s)", ["s=16x2048:normal:0:3", "c=scalar:0:50"], sim="fp32")
add("E12c", "control: same shift with every op in bf16 (why the max subtraction must stay fp32)", "softmax(s + c)", "softmax(s)",
    ["s=16x2048:normal:0:3", "c=scalar:20:50"], sim="bf16")
add("E13", "exp -> exp2 with log2(e) folded into the scale", "exp(s)", "2**(s * 1.4426950408889634)", ["s=16x2048:normal:0:3"], sim="fp32")
add("E14", "fold 5.473 (QK factor), k_scale, 1/sqrt(64) into one logit scale",
    "softmax(mm(q * 5.473, ks * Kt) * 0.125)", "softmax(mm(q, Kt) * (5.473 * ks * 0.125))",
    ["q=16x64", "Kt=64x2048", "ks=scalar:0.25:4"], sim="fp32")
add("E15", "split-KV / flash-decoding LSE merge", "(mm(exp(s1), V1) + mm(exp(s2), V2)) / (sum(exp(s1)) + sum(exp(s2)))",
    "(exp(lse(s1)) * mm(softmax(s1), V1) + exp(lse(s2)) * mm(softmax(s2), V2)) / (exp(lse(s1)) + exp(lse(s2)))",
    ["s1=16x1024:normal:0:3", "s2=16x1024:normal:0:3", "V1=1024x64", "V2=1024x64"], sim="fp32")
add("E16", "NEW: QK-norm and RoPE commute (rotation keeps the norm)", "rope(rmsnorm(q, 1e-5), 4321)", "rmsnorm(rope(q, 4321), 1e-5)",
    ["q=16x64"], sim="fp32")
add("E17", "RoPE is relative: <R_m q, R_n k> = <R_(m-n) q, k>", "sum(rope(q, 70000) * rope(k, 1234))", "sum(rope(q, 70000 - 1234) * k)",
    ["q=16x64", "k=16x64"], sim="fp32")
add("E18", "sigmoid via one tanh", "sigmoid(x)", "0.5 * (1 + tanh(0.5 * x))", ["x=8x4096:normal:0:4"], sim="fp32")
# --- residual boundary
add("E19", "O1: |s1|^2 from three partial sums (rho(a) unknown until the end)",
    "mean((A * s + B * a * r)**2)", "mean(A**2 * s**2) + 2 * r * mean(A * B * s * a) + r**2 * mean(B**2 * a**2)",
    ["s=4x8192:normal:0:20", "a=4x8192", "A=8192:uniform:0.7:1.3", "B=8192:uniform:0.3:0.7", "r=scalar:0.5:2"], tol=1e-3, sim="fp32")
add("E19b", "O1 worst case: s1 = A*s + B*a*r cancels to 1% (fp32 cancellation)",
    "mean((A * s + B * (-(A * s) / (B * r) + 0.01 * n) * r)**2)",
    "mean(A**2 * s**2) + 2 * r * mean(A * B * s * (-(A * s) / (B * r) + 0.01 * n)) + r**2 * mean(B**2 * (-(A * s) / (B * r) + 0.01 * n)**2)",
    ["s=4x8192:normal:0:20", "n=4x8192:normal:0:20", "A=8192:uniform:0.7:1.3", "B=8192:uniform:0.3:0.7", "r=scalar:0.5:2"], tol=1e-3, sim="fp32")
# --- weights
add("E20", "NVFP4 block scale out of a K=16 block sum", "mm(x, s * Q)", "s * mm(x, Q)",
    ["x=8x16", "Q=16x512:e2m1", "s=scalar:0.002:448"], sim="fp32")
add("E21", "router hi+lo (sanctioned) vs fp32", "mm(x, f32_R)", "mm(x, bf(f32_R)) + mm(x, bf(f32_R - bf(f32_R)))",
    ["x=4x8192", "f32_R=8192x256:normal:0:0.03"], tol=1e-4, sim="fp32", expect="lossy")
add("E21c", "control: router hi only", "mm(x, f32_R)", "mm(x, bf(f32_R))", ["x=4x8192", "f32_R=8192x256:normal:0:0.03"], tol=1e-4, sim="fp32", expect="lossy")
add("E22c", "control (A4, illegal): fold (1+w) into W, rounded to bf16", "mm(x, W) * w", "mm(x, bf(W * w))",
    ["x=4x4096", "W=4096x1024:normal:0:0.0156", "w=1024:normal:1:0.1"], tol=0.01, sim="fp32", expect="lossy")


def cmd(e):
    c = [sys.executable, str(TOOL), "--lhs", e["lhs"], "--rhs", e["rhs"], "--tol", str(e["tol"]), "--sim", e["sim"],
         "--trials", str(e["trials"]), "--json", "--bf16-inputs"]
    for v in e["vars"]:
        c += ["--var", v]
    return c


def main():
    args = sys.argv[1:]
    if args and args[0] == "--show":
        for e in E:
            if e["id"] in args[1:]:
                print(" ".join(shlex.quote(x) for x in cmd(e)).replace(sys.executable, ".venv/bin/python"))
        return
    sel = [e for e in E if not args or e["id"] in args]
    print("| id | trick | sympy | fp64 max rel | lhs rel L2 | rhs rel L2 | lhs vs rhs | bf16 floor | tol | sim | verdict |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for e in sel:
        out = subprocess.run(cmd(e), capture_output=True, text=True)
        js = [l for l in out.stdout.splitlines() if l.startswith("JSON ")]
        if not js:
            print(f"| {e['id']} | {e['name']} | ERROR {out.stderr.strip()[-200:]} |"); continue
        r = json.loads(js[0][5:])
        exact = r["fp64"] < 1e-9
        if e["expect"] == "exact":
            verdict = ("PASS exact" if (r["rhs"] <= e["tol"] and r["lhs"] <= e["tol"]) else
                       "exact, rhs ok, LHS over tol" if r["rhs"] <= e["tol"] else "exact, RHS OVER tol") if exact else "FAIL (not exact)"
        else:
            verdict = ("lossy as expected" if not exact else "unexpectedly exact") + (", rhs within tol" if r["rhs"] <= e["tol"] else ", rhs OVER tol")
        sym = "proved" if r["sympy"].startswith("PROVED") else ("n/a" if "skipped" in r["sympy"] else "inconclusive")
        print(f"| {e['id']} | {e['name']} | {sym} | {r['fp64']:.1e} | {r['lhs']:.2e} | {r['rhs']:.2e} | {r['lhs_vs_rhs']:.2e} | "
              f"{r['floor']:.2e} | {e['tol']:g} | {e['sim']} | {verdict} |", flush=True)


if __name__ == "__main__":
    main()
