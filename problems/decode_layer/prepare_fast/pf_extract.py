"""AST fixture extraction for the prepare_fast tests and generator.

Reads candidate source as TEXT and parses it with `ast`. It never imports a candidate (no torch, no CUDA, no
load_inline), so it is safe on any machine. A "node" is a top-level statement of the candidate module.
"""
import ast
import builtins
import hashlib
import symtable


def md5(text):
    return hashlib.md5(text.encode()).hexdigest()


class Src:
    def __init__(self, text, label="<src>"):
        self.text = text
        self.label = label
        self.lines = text.splitlines(keepends=True)
        self.tree = ast.parse(text)

    @classmethod
    def from_path(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls(f.read(), path)

    # -- top-level lookup -------------------------------------------------------------------------------------
    @staticmethod
    def node_names(node):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return [node.name]
        if isinstance(node, ast.Assign):
            return [t.id for t in node.targets if isinstance(t, ast.Name)]
        if isinstance(node, (ast.AnnAssign, ast.AugAssign)) and isinstance(node.target, ast.Name):
            return [node.target.id]
        return []

    def tops(self, name):
        return [n for n in self.tree.body if name in self.node_names(n)]

    def top(self, name):
        found = self.tops(name)
        if len(found) != 1:
            raise KeyError(f"{self.label}: expected exactly one top-level definition of {name!r}, found {len(found)}")
        return found[0]

    def span(self, node):
        """1-based inclusive (first, last) line of a node including its decorators."""
        first = node.lineno
        for d in getattr(node, "decorator_list", ()):
            first = min(first, d.lineno)
        return first, node.end_lineno

    def seg(self, node):
        a, b = self.span(node)
        return "".join(self.lines[a - 1:b])

    def func_src(self, name):
        return self.seg(self.top(name))

    def literal(self, name):
        node = self.top(name)
        return ast.literal_eval(node.value)

    # -- closure ----------------------------------------------------------------------------------------------
    def free_globals(self, name):
        """Names the function (and its nested functions) reads from module scope, builtins excluded."""
        tab = symtable.symtable(self.func_src(name), self.label, "exec")
        out = set()

        def walk(t):
            for s in t.get_symbols():
                if t.get_type() == "function" and s.is_global() and s.is_referenced():
                    out.add(s.get_name())
                elif t.get_type() == "function" and s.is_free():
                    pass
            for c in t.get_children():
                walk(c)
        walk(tab)
        return sorted(n for n in out if not hasattr(builtins, n))

    # -- identity ---------------------------------------------------------------------------------------------
    def dump(self, node):
        return ast.dump(node, annotate_fields=True, include_attributes=False)

    def node_digest(self, node):
        return hashlib.sha256(self.dump(node).encode()).hexdigest()

    def top_index(self):
        """[(key, names, kind, ast_digest)] one row per top-level statement, in file order; key disambiguates repeats."""
        rows, seen = [], {}
        for n in self.tree.body:
            names = self.node_names(n)
            base = names[0] if names else f"<{type(n).__name__}:{ast.unparse(n)[:70]}>"
            seen[base] = seen.get(base, 0) + 1
            rows.append((f"{base}#{seen[base]}", names, type(n).__name__, self.node_digest(n)))
        return rows


def exec_namespace(src_segments, base):
    """exec the given source segments into a dict namespace (initialised with `base`) and return it."""
    ns = dict(base)
    for s in src_segments:
        exec(compile(s, "<extracted>", "exec"), ns)
    return ns


def loads_in(node):
    """Names a top-level node reads from module scope (functions: via symtable-free AST walk, conservative)."""
    out = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load):
            out.add(n.id)
    return out


def closure(src, roots, stubs=(), stop=()):
    """Top-level nodes (file order) needed to define `roots`: follows every Name the roots read that is also a
    top-level definition of the file. `stubs`/`stop` names are not followed (the caller supplies them)."""
    need, todo, order = set(), list(roots), []
    defined = {}
    for i, n in enumerate(src.tree.body):
        for nm in src.node_names(n):
            defined.setdefault(nm, []).append(i)
    picked = set()
    while todo:
        nm = todo.pop()
        if nm in need or nm in stubs or nm in stop:
            continue
        need.add(nm)
        for i in defined.get(nm, ()):
            if i in picked:
                continue
            picked.add(i)
            for ld in loads_in(src.tree.body[i]):
                if ld in defined and ld not in need:
                    todo.append(ld)
    return [src.tree.body[i] for i in sorted(picked)], need
