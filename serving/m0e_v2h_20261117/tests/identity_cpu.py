#!/usr/bin/env python3
"""V2G T5's identity part and the AST invariants I1, I2, I3/I4/I5 and I7 (DECISION_fable.md 3.2, 3.4), CPU only, no
import of the tree.

  python3 -I -B serving/m0e_v2g_20261116/tests/identity_cpu.py --tree <v2g tree> --v2e-tree <v2e tree> \
      --base-ln <297e54fd's layers/layernorm_sp.py> --main-ln <main 48e35583's layers/layernorm_sp.py> [--out FILE]

Checks:
  - every file of v2e's patch except models/muse_spark.py and environ.py is byte-identical to the v2e tree's;
  - layers/layernorm_sp.py is 297e54fd's plus `import torch.distributed as dist` and one inserted block after
    sp_exit_gather, and that block is main 48e35583's lines 136-190 byte for byte (main's file md5 checked);
  - environ.py is v2e's plus the switch and its two comment lines;
  - I2: models/muse_spark.py with the row-shard additions taken out (the module constant, the ForwardMode import, the
    class set, the __init__ flag, _runs_row_sharded, the row_shard variable, keywords and branches, the summary
    method and its call, the changed docstrings) is AST-identical to v2e's, module-wide;
  - I1: _runs_row_sharded and the __init__ flag read only configuration, the forward mode, the token count, the
    dtype, sp_active and the compile state (an allow-list of names; no rank, fast_moe, admission or tensor value);
  - I7: `row_shard = ar_workspace is None and self._runs_row_sharded(hidden_states, forward_batch)`;
  - I3 / I4 / I5: the sharded unpool is exactly reduce-scatter, then the BF16 GEMM, then the gather to num_tokens;
    the sharded pool is exactly shard, BF16 GEMM, gather to T.
  - I9 (DECISION_fable_t3.md 4): the reduced-precision flag only in _row_shard_gemm, set and restored around the one
    dispatch call; the helper only in the two row_shard branches.
Prints IDENTITY_CPU <ok>/<n> OK; exit 0 only if all pass.
"""
import argparse
import ast
import copy
import hashlib
import json
import sys
from pathlib import Path

MS = "python/sglang/srt/models/muse_spark.py"
LN = "python/sglang/srt/layers/layernorm_sp.py"
ENV = "python/sglang/srt/environ.py"
MAIN_MD5 = "c43855454a2275357b9ea99381c622e0"
RESULTS = []


def check(name, cond, detail=""):
    RESULTS.append((name, bool(cond), str(detail)[:600]))
    print(f"{'OK  ' if cond else 'FAIL'} {name}" + (f"  [{str(detail)[:300]}]" if detail != "" else ""), flush=True)


def strip_docstrings(tree):
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.Module)) and node.body:
            first = node.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                node.body = node.body[1:] or [ast.Pass()]
    return tree


def named(body, name):
    return next(n for n in body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name)


def is_name(node, ident):
    return isinstance(node, ast.Name) and node.id == ident


class Reduce(ast.NodeTransformer):
    """Take v2g's row-shard additions out of a parsed models/muse_spark.py."""

    def __init__(self):
        self.removed = []

    def visit_Module(self, node):
        keep = []
        for s in node.body:
            if isinstance(s, ast.Assign) and any(is_name(t, "_ROW_SHARD_MIN_TOKENS") for t in s.targets):
                self.removed.append("_ROW_SHARD_MIN_TOKENS")
                continue
            if isinstance(s, ast.FunctionDef) and s.name == "_row_shard_gemm":  # V2G-T3 (DECISION_fable_t3.md 4)
                self.removed.append("_row_shard_gemm")
                continue
            if isinstance(s, ast.ImportFrom) and s.module == "sglang.srt.model_executor.forward_batch_info":
                names = [a for a in s.names if a.name != "ForwardMode"]
                if len(names) != len(s.names):
                    self.removed.append("import ForwardMode")
                s.names = names
            keep.append(s)
        node.body = keep
        return self.generic_visit(node)

    def visit_ClassDef(self, node):
        keep = []
        for s in node.body:
            if isinstance(s, ast.AnnAssign) and is_name(s.target, "_row_shard_sizes"):
                self.removed.append("_row_shard_sizes")
                continue
            if isinstance(s, ast.FunctionDef) and s.name in ("_runs_row_sharded", "_log_row_shard_summary"):
                self.removed.append(s.name)
                continue
            keep.append(s)
        node.body = keep
        return self.generic_visit(node)

    def visit_FunctionDef(self, node):
        pairs = [(a, d) for a, d in zip(node.args.kwonlyargs, node.args.kw_defaults) if a.arg != "row_shard"]
        node.args.kwonlyargs, node.args.kw_defaults = [a for a, _ in pairs], [d for _, d in pairs]
        node.body = self.statements(node.body)
        return self.generic_visit(node)

    def statements(self, body):
        out = []
        for s in body:
            if isinstance(s, ast.Assign) and any(isinstance(t, ast.Attribute) and t.attr == "_row_shard_projections"
                                                   for t in s.targets):
                self.removed.append("flag")
                continue
            if isinstance(s, ast.Assign) and any(is_name(t, "row_shard") for t in s.targets):
                self.removed.append("row_shard =")
                continue
            if isinstance(s, ast.If) and is_name(s.test, "row_shard") and not s.orelse:
                self.removed.append("if row_shard")
                continue
            if isinstance(s, ast.Expr) and isinstance(s.value, ast.Call) and isinstance(s.value.func, ast.Attribute) \
                    and s.value.func.attr == "_log_row_shard_summary":
                self.removed.append("summary call")
                continue
            if isinstance(s, ast.If):
                s.orelse = self.elif_chain(s.orelse)
            out.append(s)
        return out

    def elif_chain(self, orelse):
        if len(orelse) == 1 and isinstance(orelse[0], ast.If):
            nested = orelse[0]
            if is_name(nested.test, "row_shard"):
                self.removed.append("elif row_shard")
                return nested.orelse
            nested.orelse = self.elif_chain(nested.orelse)
        return orelse

    def visit_Call(self, node):
        before = len(node.keywords)
        node.keywords = [k for k in node.keywords if k.arg != "row_shard"]
        if len(node.keywords) != before:
            self.removed.append("row_shard=")
        return self.generic_visit(node)


def names_read(node) -> set:
    out = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Attribute):
            out.add(ast.unparse(n))
        elif isinstance(n, ast.Name):
            out.add(n.id)
        elif isinstance(n, ast.Constant) and isinstance(n.value, str):
            out.add(repr(n.value))
        elif isinstance(n, ast.Subscript):
            out.add("SUBSCRIPT " + ast.unparse(n))
    return out


ALLOWED_GATE = {
    "self", "self._row_shard_projections", "forward_batch", "forward_batch.forward_mode", "ForwardMode",
    "ForwardMode.EXTEND", "hidden_states", "hidden_states.shape", "SUBSCRIPT hidden_states.shape[0]",
    "_ROW_SHARD_MIN_TOKENS", "hidden_states.dtype", "torch", "torch.bfloat16", "getattr", "get_forward",
    "'sp_active'", "torch.compiler", "torch.compiler.is_compiling",
}
ALLOWED_FLAG = {
    "self", "self._row_shard_projections", "envs", "envs.SGLANG_ENABLE_MUSE_SPARK_ROW_SHARDED_PROJ",
    "envs.SGLANG_ENABLE_MUSE_SPARK_ROW_SHARDED_PROJ.get", "_is_cpu", "self.pre_expert_proj", "self.tp_size",
    "self.moe_tp_size",
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True)
    ap.add_argument("--v2e-tree", required=True)
    ap.add_argument("--base-ln", required=True)
    ap.add_argument("--main-ln", required=True)
    ap.add_argument("--v2e-md5", required=True, help="v2e's evidence/tree_v2e.md5 (its 17 files)")
    ap.add_argument("--patch", required=True, help="the v2g patch.diff (I9: where the patch names the flag)")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "out/identity_cpu.json"))
    a = ap.parse_args()
    tree, ref = Path(a.tree), Path(a.v2e_tree)
    md5 = lambda p: hashlib.md5(p.read_bytes()).hexdigest()  # noqa: E731
    files = [ln.split(maxsplit=1)[1] for ln in Path(a.v2e_md5).read_text().splitlines()]
    others = [f for f in files if f not in (MS, ENV)]
    diff = [f for f in others if md5(tree / f) != md5(ref / f)]
    check(f"T5 the {len(others)} files of v2e's patch other than models/muse_spark.py and environ.py are byte-identical "
          "to the v2e tree's", len(files) == 17 and len(others) == 15 and not diff, diff)

    main_text = Path(a.main_ln).read_text()
    part = "".join(main_text.splitlines(keepends=True)[135:190])
    base = Path(a.base_ln).read_text()
    got = (tree / LN).read_text()
    anchor = "    return output[:num_tokens]\n\n\n"
    rebuilt = base.replace("import torch\n\nfrom sglang", "import torch\nimport torch.distributed as dist\n\nfrom sglang", 1)
    rebuilt = rebuilt.replace(anchor, anchor + part + "\n\n", 1)
    check("T5 layers/layernorm_sp.py = 297e54fd's + `import torch.distributed as dist` + main 48e35583's lines 136-190 "
          "(_group_size_rank, shard_token_rows, all_gather_token_rows, reduce_scatter_token_rows) byte for byte after "
          "sp_exit_gather",
          md5(Path(a.main_ln)) == MAIN_MD5 and part.startswith("def _group_size_rank(") and got == rebuilt
          and got.count(part) == 1 and base.count(anchor) == 1,
          {"main_md5": md5(Path(a.main_ln)), "equal": got == rebuilt})

    env_ref, env_got = (ref / ENV).read_text(), (tree / ENV).read_text()
    added = [ln for ln in env_got.splitlines() if ln not in env_ref.splitlines()]
    check("T5 environ.py = v2e's + SGLANG_ENABLE_MUSE_SPARK_ROW_SHARDED_PROJ = EnvBool(True) and its two comment lines",
          len(env_got.splitlines()) == len(env_ref.splitlines()) + 3 and len(added) == 3
          and added[2].strip() == "SGLANG_ENABLE_MUSE_SPARK_ROW_SHARDED_PROJ = EnvBool(True)"
          and all(ln.strip().startswith("#") for ln in added[:2]), added)

    model_text = (tree / MS).read_text()
    old_guard = "torch.cuda.get_device_capability(hidden_states.device)\n                in ((9, 0), (10, 3))"
    assert model_text.count(old_guard) == 1, "v2h has exactly one additional pooler architecture guard"
    v2g = ast.parse(model_text.replace(old_guard, "torch.cuda.get_device_capability(hidden_states.device) == (10, 3)"))
    v2e = ast.parse((ref / MS).read_text())
    red = Reduce()
    reduced = strip_docstrings(red.visit(copy.deepcopy(v2g)))
    want_removed = {"_ROW_SHARD_MIN_TOKENS", "_row_shard_gemm", "import ForwardMode", "_row_shard_sizes", "_runs_row_sharded",
                    "_log_row_shard_summary", "flag", "row_shard =", "if row_shard", "summary call", "elif row_shard",
                    "row_shard="}
    same = ast.dump(reduced) == ast.dump(strip_docstrings(copy.deepcopy(v2e)))
    check("I2 models/muse_spark.py without the row-shard additions is AST-identical to v2e's, module-wide (docstrings "
          "aside): with row_shard false the executed statements are v2e's",
          same and set(red.removed) == want_removed,
          {"same": same, "removed": sorted(set(red.removed)), "missing": sorted(want_removed - set(red.removed))})

    moe = named(v2g.body, "MuseSpark1xMoE")
    gate = strip_docstrings(copy.deepcopy(named(moe.body, "_runs_row_sharded")))
    extra = names_read(gate) - ALLOWED_GATE - {"_runs_row_sharded", "hidden_states", "forward_batch"}
    extra = {n for n in extra if n not in ("bool",)}
    init = named(moe.body, "__init__")
    flag = [s for s in ast.walk(init) if isinstance(s, ast.Assign)
            and any(isinstance(t, ast.Attribute) and t.attr == "_row_shard_projections" for t in s.targets)]
    flag_extra = names_read(flag[0]) - ALLOWED_FLAG if len(flag) == 1 else {"(no single flag assignment)"}
    check("I1 _runs_row_sharded and the __init__ flag read only rank-shared values (allow-list: configuration, forward "
          "mode, token count, dtype, sp_active, compile state)", not extra and not flag_extra,
          {"gate": sorted(extra), "flag": sorted(flag_extra)})

    tp = named(moe.body, "_forward_tp")
    assigns = [ast.unparse(s) for s in tp.body if isinstance(s, ast.Assign) and any(is_name(t, "row_shard") for t in s.targets)]
    check("I7 _forward_tp: row_shard = ar_workspace is None and self._runs_row_sharded(hidden_states, forward_batch)",
          assigns == ["row_shard = ar_workspace is None and self._runs_row_sharded(hidden_states, forward_batch)"], assigns)

    unpool = named(moe.body, "_reduce_and_unpool")
    blk = [s for s in unpool.body if isinstance(s, ast.If) and is_name(s.test, "row_shard")]
    got_unpool = [ast.unparse(s) for s in blk[0].body] if len(blk) == 1 else []
    want_unpool = ["num_tokens = output.shape[0]", "output = layernorm_sp.reduce_scatter_token_rows(output)",
                   "output = _row_shard_gemm(output, self.post_expert_proj.weight)",
                   "return layernorm_sp.all_gather_token_rows(output, total_rows=num_tokens)"]
    experts = named(moe.body, "_forward_experts")
    pool = [ast.unparse(n.body[0]) for n in ast.walk(experts) if isinstance(n, ast.If) and is_name(n.test, "row_shard")]
    want_pool = ["expert_input = layernorm_sp.all_gather_token_rows(_row_shard_gemm(layernorm_sp.shard_token_rows("
                 "hidden_states), self.pre_expert_proj.weight), total_rows=hidden_states.shape[0])"]
    check("I3 / I4 / I5: the sharded unpool is the first statement of _reduce_and_unpool and is exactly reduce-scatter -> "
          "_row_shard_gemm -> gather to num_tokens (no norm, nonlinearity or cast between the partial sums and the "
          "completed reduce-scatter; the full [T, H] returned); the sharded pool is shard -> _row_shard_gemm -> "
          "gather to T", got_unpool == want_unpool and unpool.body.index(blk[0]) == 0 and pool == want_pool,
          {"unpool": got_unpool, "pool": pool})

    # I9 (DECISION_fable_t3.md 4): the reduced-precision flag is written only inside _row_shard_gemm, set then restored
    # in a try / finally around the one dispatch call; the helper is called only in the two row_shard branches, and
    # those branches call bf16_gemm_dispatch nowhere directly.
    flag = "allow_bf16_reduced_precision_reduction"
    writers = [ast.unparse(n) for n in ast.walk(v2g) if isinstance(n, ast.Assign)
               and any(isinstance(t, ast.Attribute) and t.attr == flag for t in n.targets)]
    helper = next((n for n in v2g.body if isinstance(n, ast.FunctionDef) and n.name == "_row_shard_gemm"), None)
    body = [ast.unparse(st) for st in (strip_docstrings(copy.deepcopy(helper)).body if helper else [])]
    want_body = ["matmul = torch.backends.cuda.matmul",  # V2G-R1: both policy fields (REVIEW_sol.md F1)
                 "allowed = (matmul.allow_bf16_reduced_precision_reduction, "
                 "matmul.allow_bf16_reduced_precision_reduction_split_k)",
                 "matmul.allow_bf16_reduced_precision_reduction = (False, allowed[1])",
                 "try:\n    return bf16_gemm_dispatch(x, weight, None)\nfinally:\n"
                 "    matmul.allow_bf16_reduced_precision_reduction = allowed"]
    callers = []
    for fn in ast.walk(v2g):
        if isinstance(fn, ast.FunctionDef):
            for n in ast.walk(fn):
                if isinstance(n, ast.Call) and is_name(n.func, "_row_shard_gemm"):
                    callers.append(fn.name)
    branches = [n for n in ast.walk(v2g) if isinstance(n, ast.If) and is_name(n.test, "row_shard")]
    direct = [ast.unparse(c) for b in branches for st in b.body for c in ast.walk(st)
              if isinstance(c, ast.Call) and is_name(c.func, "bf16_gemm_dispatch")]
    added = [ln for ln in Path(a.patch).read_text().splitlines() if ln.startswith("+") and flag in ln]
    check("I9 the reduced-precision flag is written only in _row_shard_gemm (set False, then restored in a finally around "
          "the one dispatch call); the helper is called only in the two row_shard branches; those branches call "
          "bf16_gemm_dispatch nowhere directly; the patch names the flag only in the helper",
          body == want_body and len(writers) == 2 and sorted(callers) == ["_forward_experts", "_reduce_and_unpool"]
          and len(branches) == 3 and not direct and len(added) == 4,
          {"body": body[:4], "writers": writers, "callers": callers, "direct": direct, "patch_lines": len(added)})
    n_ok = sum(1 for _, ok, _ in RESULTS if ok)
    print(f"IDENTITY_CPU {n_ok}/{len(RESULTS)} OK")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"results": RESULTS}, indent=1) + "\n")
    return 0 if n_ok == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
