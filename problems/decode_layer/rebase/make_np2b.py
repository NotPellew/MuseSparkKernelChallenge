"""Generate cand_vj_np2b.py = cand_vj_np2.py with v18 embedded as PLAIN, TRIMMED source instead of an lzma + base85 blob.

np2 (make_np2.py, md5 4631f9f0) stores v18's whole single-file deliverable (1.09 MB of source, 23,400 lines: every
bf16_proj route it ever built) compressed. np2 only calls it for qkv / o / unpooler at 65 <= T <= 256, where v18 runs
four kernel modules (trace jobs 0118 / 0187):
  olayer     ol_projection        o,   65 <= m <= 224
  v10 tune   rl_early_projection  o,   m = 256
  v14 qkv    qb_kernel            qkv, m = 128
  cuBLASLt   pinned descriptors   qkv m = 256, unpooler m = 128 / 256   (a C++ host extension around cuBLASLt)
and SGLang's own GEMM (`_bf16_gemm_dispatch_impl`) for every other (layer, m) in that range.

np2b keeps exactly those: the top-level definitions they need (a dependency closure over v18's module globals, from the
eight entry points prepare/run of each module) are copied UNCHANGED, in v18's order, as plain Python + CUDA / C++ raw
strings. v18's chain of version wrappers (prepare / kernel_fn of v9..v18, each claiming a few (layer, m) and falling
back to the previous one) is replaced by a short dispatcher that makes the same choice at every m in 65..256, and its
whole-file prepare by one that builds only the four modules (in a 4-thread pool, as v18's own prepare does).

Checks (the generator exits on any failure):
  * np2's md5; its embedded source's sha256 (5394ae73…), decoded here from np2's own blob.
  * every kept definition's text is a verbatim substring of that source;
  * every kept string constant (the CUDA / C++ sources) evaluates to the same value in both (sha256 per string);
  * every extension v18 would build on these paths gets the same name, C++ / CUDA source and flags in both: the build
    functions run against a recording stub of load_inline (no compile), in np2's full v18 namespace and in np2b's;
  * the cuBLASLt table entries kept equal np2's.
Writes cand_vj_np2b.py and lab/results/np2b_srccheck.json (the hashes).

Edits vs np2 (tagged "NotPellew np2b"): header line, N1 note above the MIT notice, extension names np2_ -> np2b_
(K4: each candidate builds its own copies), N4 = the plain section + loader (N2 / N3 dispatch and prepare unchanged).

usage: python3 problems/decode_layer/rebase/make_np2b.py
"""
import ast
import base64
import hashlib
import json
import lzma
import pathlib
import symtable
import sys
import types

HERE = pathlib.Path(__file__).resolve().parent
NP2 = HERE / "cand_vj_np2.py"
OUT = HERE / "cand_vj_np2b.py"
NP2_MD5 = "4631f9f0764c4a0087ae573daa47cac1"
V18_SHA = "5394ae73c5e4aeb7a17ec1bfaecc35c116cdea9516359e15bfde3a14c6d5b8c9"

ROOTS = ("prepare_olayer", "run_olayer", "prepare_v10_tune", "run_v10_tune",
         "tt_v14_qkv_prepare_qkvbig", "tt_v14_qkv_run_qkvbig", "tt_lt_prepare_cublaslt", "tt_lt_run_cublaslt")
IMPORTS = ("hashlib", "torch", "load_inline", "TypedDict")       # emitted once at the top of the section
LT_KEYS = ((128, "unpooler"), (256, "unpooler"), (256, "qkv_gate"))
# what each kept module's prepare builds (configs exactly as v18's prepare passes them)
BUILDS = (("olayer", "build_olayer", "OLAYER_CONFIGS"),
          ("v10_tune", "tt_v10_tune_build_rl", [(256, 64, 5, 7, 1, 1, 1)]),
          ("v14_qkv", "tt_v14_qkv_build_qkv", "tt_v14_qkv_EXPERIMENT_CONFIGS"),
          ("cublaslt", "tt_lt__lt_build", None))

np2 = NP2.read_text()
if hashlib.md5(np2.encode()).hexdigest() != NP2_MD5:
    sys.exit("cand_vj_np2.py is not the np2 this generator was written for")
mod = ast.parse(np2)
packed = next(n for n in mod.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "_NP2_V18_PACKED")
src = lzma.decompress(base64.b85decode(ast.literal_eval(packed.value))).decode()
if hashlib.sha256(src.encode()).hexdigest() != V18_SHA:
    sys.exit("np2's embedded v18 source does not match its sha256 pin")
lines = src.splitlines(keepends=True)
tree = ast.parse(src)

# ---------------------------------------------------------------- dependency closure over v18's module globals
binds = {}
for i, node in enumerate(tree.body):
    names = []
    if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
        names = [node.name]
    elif isinstance(node, ast.Assign):
        names = [n.id for t in node.targets for n in ast.walk(t) if isinstance(n, ast.Name)]
    elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        names = [node.target.id]
    elif isinstance(node, (ast.Import, ast.ImportFrom)):
        names = [(a.asname or a.name).split(".")[0] for a in node.names]
    for n in names:
        binds.setdefault(n, []).append(i)


def free_globals(node):
    """Module-level names a top-level statement reads (function locals excluded, via symtable)."""
    seg = "".join(lines[node.lineno - 1 if not getattr(node, "decorator_list", None)
                        else node.decorator_list[0].lineno - 1:node.end_lineno])
    out = set()

    def walk(t):
        for s in t.get_symbols():
            if s.is_referenced() and (s.is_global() or (t.get_type() == "module" and not s.is_imported())):
                out.add(s.get_name())
        for c in t.get_children():
            walk(c)
    walk(symtable.symtable(seg, "<seg>", "exec"))
    if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
        for d in getattr(node, "decorator_list", []):
            out |= {n.id for n in ast.walk(d) if isinstance(n, ast.Name)}
        if isinstance(node, ast.FunctionDef):    # annotations are evaluated at def time
            for a in node.args.args + node.args.kwonlyargs:
                if a.annotation is not None:
                    out |= {n.id for n in ast.walk(a.annotation) if isinstance(n, ast.Name)}
    return out


need, keep, todo = set(), set(), list(ROOTS)
while todo:
    nm = todo.pop()
    if nm in need or nm not in binds:
        continue
    need.add(nm)
    if nm in IMPORTS:
        continue
    if len(binds[nm]) != 1:
        sys.exit(f"{nm} is bound {len(binds[nm])} times in v18; resolve by hand")
    i = binds[nm][0]
    keep.add(i)
    todo.extend(free_globals(tree.body[i]) & set(binds))
missing = set(ROOTS) - need
if missing:
    sys.exit(f"roots not found: {missing}")


def seg_of(i):
    node = tree.body[i]
    start = node.decorator_list[0].lineno if getattr(node, "decorator_list", None) else node.lineno
    return "".join(lines[start - 1:node.end_lineno])


kept_names = []
body = []
for i in sorted(keep):
    s = seg_of(i)
    assert s in src
    body.append(s if s.endswith("\n") else s + "\n")
    node = tree.body[i]
    kept_names.append(node.name if isinstance(node, (ast.FunctionDef, ast.ClassDef))
                      else ast.get_source_segment(src, node.targets[0]))
kept_text = "\n".join(body)

# ---------------------------------------------------------------- the np2b section
HEAD = '''# ---- NotPellew np2b N4: v18 (MIT, notice in the header): the code np2 runs at 65 <= T <= 256, as plain source -----
# Source: v18's single-file deliverable (NathenFernandes/muse-bf16-proj @ 86aff75e, its inner zlib/base64 CUDA payloads
# expanded; the same text np2 embedded compressed). Every definition between here and "np2b N4 glue" is copied from it
# UNCHANGED and in its order; rebase/make_np2b.py extracts them and checks each CUDA / C++ source string and each
# generated extension source (name, sources, flags) against np2's copy.
# Kept: four kernel modules and their host glue.
#   olayer     ol_projection, o at 65 <= m <= 224: OLAYER_*, olayer_source, build_olayer, pack_olayer,
#              prepare_olayer_candidates, run_olayer_candidate, prepare_olayer, run_olayer
#   v10 tune   rl_early_projection, o at m = 256: tt_v10_tune_RL_*, tt_v10_tune_rl_source, tt_v10_tune_build_rl,
#              tt_v10_tune_pack_weight, prepare_v10_tune, run_v10_tune
#   v14 qkv    qb_kernel, qkv at m = 128: tt_v14_qkv_*
#   cuBLASLt   pinned cuBLASLt descriptors (C++ host extension), qkv at m = 256 and unpooler at m = 128 / 256: tt_lt_*
#   (plus v18's `Weights` TypedDict, used in annotations).
# Removed, because np2 never reaches it (np2 calls v18 only for these three layers at 65 <= T <= 256; Python trace of
# every m in that range, H200 job 0187): v18's other kernel modules (small_m, m32, wide2, router, router2, qkv, qkv_sm,
# cpstage, m32w and the v10..v18 small-token / bundle routes: pooler, router and T <= 32 shapes), its cuBLASLt search
# code, its chain of version wrappers (prepare / kernel_fn of v9..v18, each claiming a few (layer, m) and deferring to
# the previous one) and its whole-file prepare. Those are replaced by the glue at the end of this section, which makes
# the same choice for these layers at every m in 65..256 and builds only the four modules above. The kept tables are
# unchanged; the pinned cuBLASLt table is filtered there to the three entries used. Where v18 tried another custom
# route after one declined (qkv m = 128: v18's older qkv kernel, then wide2), the glue goes straight to SGLang's GEMM,
# v18's final fallback. Why trimmed: the whole deliverable as text is over the 1 MB submission limit, and plain
# source reads better than a compressed blob.
import hashlib
import torch
from torch.utils.cpp_extension import load_inline
from typing import TypedDict


'''
GLUE = '''

# ---- NotPellew np2b N4 glue (new code, replaces v18's version-wrapper chain for qkv / o / unpooler at 65..256) -------
_NP2B_LT_KEYS = ((128, 'unpooler'), (256, 'unpooler'), (256, 'qkv_gate'))
tt_lt__LT_H200_FIXED = {k: v for k, v in tt_lt__LT_H200_FIXED.items() if k in _NP2B_LT_KEYS}


def _np2b_v18_prepare(weights):
    """v18's prepare, reduced to the four modules used: built in a 4-thread pool as v18 does."""
    from concurrent.futures import ThreadPoolExecutor
    from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl
    device = weights['qkv_gate'].device
    state = {name: weights[name].contiguous() for name in ('qkv_gate', 'o', 'unpooler')}
    state['sglang_gemm'] = _bf16_gemm_dispatch_impl
    jobs = (('new_lt', tt_lt_prepare_cublaslt), ('v14_qkv', tt_v14_qkv_prepare_qkvbig),
            ('olayer', prepare_olayer), ('v10_tune', prepare_v10_tune))

    def run_job(fn):
        with torch.cuda.device(device):
            return fn(weights)
    with ThreadPoolExecutor(max_workers=4) as pool:
        pending = [(name, pool.submit(run_job, fn)) for name, fn in jobs]
        for name, future in pending:
            state[name] = future.result()
    torch.cuda.synchronize(device)
    return state


def _np2b_v18_kernel_fn(data, state):
    """v18's choice for qkv_gate / o / unpooler at 65 <= m <= 256 (v15 / v14 / v10 / v9 / v8 routes, in v18's order);
    SGLang's GEMM (v18's final fallback) wherever no route claims the shape or a route declines the input."""
    x, layer, n = data['x'], data['config']['layer'], data['config']['n']
    m = x.shape[0]
    out = None
    if layer == 'unpooler' and m in (128, 256):
        out = tt_lt_run_cublaslt(x, layer, n, state['new_lt'])
    elif layer == 'qkv_gate' and m == 128:
        out = tt_v14_qkv_run_qkvbig(x, layer, n, state['v14_qkv'])
    elif layer == 'qkv_gate' and m == 256:
        out = tt_lt_run_cublaslt(x, layer, n, state['new_lt'])
    elif layer == 'o' and m == 256:
        out = run_v10_tune(x, layer, n, state['v10_tune'])
    elif layer == 'o':
        out = run_olayer(x, layer, n, state['olayer'])      # claims 65 <= m <= 224 only
    return state['sglang_gemm'](x, state[layer][:n], None) if out is None else out


def _np2_v18_load():
    return {"prepare": _np2b_v18_prepare, "kernel_fn": _np2b_v18_kernel_fn}
'''
section = HEAD + kept_text + GLUE

# ---------------------------------------------------------------- equivalence checks (no GPU, no compile)
calls = []


def rec_load_inline(*a, **k):
    names = ("name", "cpp_sources", "cuda_sources", "functions", "extra_cflags", "extra_cuda_cflags", "extra_ldflags",
             "extra_include_paths", "build_directory", "verbose", "with_cuda", "is_python_module", "with_pytorch_error_handling",
             "keep_intermediates", "use_pch", "no_implicit_headers")
    d = dict(zip(names, a))
    d.update(k)
    calls.append(d)
    return types.SimpleNamespace(version=lambda: 0)


def h(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, default=str).encode()).hexdigest()


def run_ns(text, tag):
    stub = types.ModuleType("sglang.srt.layers.quantization.unquant")
    stub._bf16_gemm_dispatch_impl = None
    for p in ("sglang", "sglang.srt", "sglang.srt.layers", "sglang.srt.layers.quantization"):
        sys.modules.setdefault(p, types.ModuleType(p))
    sys.modules["sglang.srt.layers.quantization.unquant"] = stub
    ns = {"__name__": tag}
    exec(compile(text, f"<{tag}>", "exec"), ns)
    ns["load_inline"] = rec_load_inline
    strings = {k: hashlib.sha256(v.encode()).hexdigest() for k, v in ns.items()
               if isinstance(v, str) and k in kept_names}
    builds = {}
    for label, fn, cfg in BUILDS:
        calls.clear()
        if fn == "tt_lt__lt_build":
            ns["tt_lt__LT_EXT"] = None
            ns[fn]()
        else:
            ns[fn](ns[cfg] if isinstance(cfg, str) else cfg)
        assert len(calls) == 1, (label, len(calls))
        c = calls[0]
        builds[label] = {"name": c.get("name"), "sha_all_args": h(c),
                         "sha_cuda": hashlib.sha256(str(c.get("cuda_sources")).encode()).hexdigest(),
                         "sha_cpp": hashlib.sha256(str(c.get("cpp_sources")).encode()).hexdigest(),
                         "flags": c.get("extra_cuda_cflags") or c.get("extra_cflags")}
    return ns, strings, builds


ns_a, str_a, bld_a = run_ns(src, "nathen_v18_np2")
ns_b, str_b, bld_b = run_ns(section, "nathen_v18_np2b")
bad = [k for k in str_b if str_a.get(k) != str_b[k]] + [k for k in bld_a if bld_a[k] != bld_b.get(k)]
if bad or set(str_a) != set(str_b):
    sys.exit(f"MISMATCH vs np2's v18: {bad}")
lt_a, lt_b = ns_a["tt_lt__LT_H200_FIXED"], ns_b["tt_lt__LT_H200_FIXED"]
if set(lt_b) != set(LT_KEYS) or any(lt_a[k] != lt_b[k] for k in lt_b):
    sys.exit("cuBLASLt table entries differ")
for k in ROOTS:
    if ns_a[k].__code__.co_code != ns_b[k].__code__.co_code:
        sys.exit(f"{k}: bytecode differs")

# ---------------------------------------------------------------- np2 -> np2b edits
out = np2


def sub(old, new, count=1):
    global out
    c = out.count(old)
    if c != count:
        sys.exit(f"{c}x (want {count}): {old[:90]!r}")
    out = out.replace(old, new)


sub("# Changes by team NotPellew (cand_vj_np2 = cand_vj_np1b + v18 at 65 <= T <= 256, generated by rebase/make_np2.py;\n"
    "# np1b = rebase/make_h1.py from cand_vj_base.py): synchronization, prepare\n",
    "# Changes by team NotPellew (cand_vj_np2b = cand_vj_np1b + v18 at 65 <= T <= 256, generated by rebase/make_np2b.py\n"
    "# from cand_vj_np2 = rebase/make_np2.py; np1b = rebase/make_h1.py from cand_vj_base.py): synchronization, prepare\n")
sub("# ---- NotPellew np2 N1: third-party code embedded at the end of this file (_NP2_V18_PACKED) ----\n"
    "# v18: https://github.com/NathenFernandes/muse-bf16-proj commit 86aff75e6aca72511bf9b41b6dc190bf1e763373 (via our\n"
    "# dev/r13_hybrid lane), the whole bf16_proj prepare / kernel_fn, used here only for qkv / o / unpooler at 65 <= T <= 256.\n"
    "# Its 40 compressed CUDA payloads are inlined as raw strings (identical values) and the source is stored lzma + base85.\n",
    "# ---- NotPellew np2b N1: third-party code embedded near the end of this file (section 'NotPellew np2b N4') ----\n"
    "# v18: https://github.com/NathenFernandes/muse-bf16-proj commit 86aff75e6aca72511bf9b41b6dc190bf1e763373 (via our\n"
    "# dev/r13_hybrid lane), used here only for qkv / o / unpooler at 65 <= T <= 256. Only the parts used are included,\n"
    "# as plain source copied unchanged; that section lists what was removed and why.\n")
sub('name=f"np2_', 'name=f"np2b_', 3)
start = out.index("\n\n# ---- NotPellew np2 N4: v18 (MIT")
tail = out[start:]
if not tail.rstrip().endswith(')') or "_NP2_V18_PACKED = (" not in tail:
    sys.exit("np2's N4 section is not at the end of the file")
out = out[:start] + "\n\n" + section
if "lzma" in out or "b85decode" in out or "_NP2_V18_PACKED" in out or "exec(" in section:
    sys.exit("compressed / exec'd code left in np2b")
OUT.write_text(out)

res = {"np2_md5": NP2_MD5, "v18_sha256": V18_SHA, "kept_definitions": kept_names,
       "kept_v18_bytes": len(kept_text.encode()), "section_bytes": len(section.encode()),
       "strings_sha256": str_b, "builds": bld_b, "np2b_md5": hashlib.md5(out.encode()).hexdigest(),
       "np2b_bytes": len(out.encode())}
(HERE / "lab" / "results").mkdir(parents=True, exist_ok=True)
(HERE / "lab" / "results" / "np2b_srccheck.json").write_text(json.dumps(res, indent=1) + "\n")
for k, v in bld_b.items():
    print(f"  build {k:9s} {v['name']:40s} cuda {v['sha_cuda'][:12]} cpp {v['sha_cpp'][:12]}  == np2")
print(f"  {len(str_b)} CUDA / C++ strings == np2; {len(kept_names)} definitions kept ({res['kept_v18_bytes']} B of "
      f"{len(src.encode())} B)")
print(f"wrote {OUT} {res['np2b_bytes']} bytes md5 {res['np2b_md5']}")
