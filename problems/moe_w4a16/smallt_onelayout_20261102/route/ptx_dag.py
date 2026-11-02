"""Expression DAGs of Triton's _graft_route PTX (scalar sm_90 and packed-f32x2 sm_120 forms), for the route-mode
identity work. Analysis only.

  python3 ptx_dag.py graft_route_sm90jit.ptx graft_route_sm120.ptx

For each file: the kind-0 per-lane sum of squares tree in terms of the lane's element slot n = 8 r + i (element
256 r + 8 lane + i of the 4096-row), the butterfly that follows, and the tail (mean, eps, rsqrt, the x products);
the kind-1 per-lane value layout and the 8-weight sum tree. Prints canonical forms (commutative operands sorted) and
whether the two files agree."""
import re
import sys

OPS = ("add", "mul", "fma")


def canon(e):
    """Canonical string; add / mul operands and the fma product pair are unordered (bitwise commutative)."""
    if e[0] == "x":
        return f"x{e[1]}"
    if e[0] in ("add", "mul"):
        a, b = sorted((canon(e[1]), canon(e[2])))
        return f"{e[0]}({a},{b})"
    if e[0] == "fma":
        a, b = sorted((canon(e[1]), canon(e[2])))
        return f"fma({a},{b},{canon(e[3])})"
    if e[0] == "k":
        return e[1]
    return f"{e[0]}(" + ",".join(canon(a) for a in e[1:]) + ")"


def parse(path):
    lines = open(path).read().split("\n")
    # the kind-0 block: Triton puts kind 0 (the norm) behind the branch '@!%p1 bra $L__BB0_1'
    br = next(i for i, l in enumerate(lines) if re.search(r"@!?%p\d+ bra\s+\$L__BB0_\d+;", l))
    lab = re.search(r"(\$L__BB0_\d+)", lines[br]).group(1)
    k0 = next(i for i, l in enumerate(lines) if l.startswith(lab + ":"))
    res = {}
    # ---------------- kind 0
    addr = {}      # %rd -> (base, offset)
    val = {}       # %r / %rs / %rd -> expression (or pair for b64)
    loads = []
    nload = 0
    root = None
    shfl = []
    tail = []
    for l in lines[k0:]:
        m = re.search(r"add\.s64\s+(%rd\d+), (%rd\d+), (\d+);", l)
        if m:
            b = addr.get(m.group(2), (m.group(2), 0))
            addr[m.group(1)] = (b[0], b[1] + int(m.group(3)))
            continue
        m = re.search(r"ld\.global\.v4\.b32 \{ (%r\d+), (%r\d+), (%r\d+), (%r\d+) \}, \[ (%rd\d+) \+ 0 \]", l)
        if m:
            regs, a = m.groups()[:4], m.group(5)
            loads.append((addr.get(a, (a, 0)), regs))
            if nload < 16:   # the first 16 vector loads are the pooled row (then g_preexp)
                for j, r in enumerate(regs):
                    val[r] = ("w", nload, j)
            nload += 1
            continue
        m = re.search(r"mov\.b32\s+\{(%rs\d+), (%rs\d+)\}, (%r\d+);", l)
        if m and m.group(3) in val and val[m.group(3)][0] == "w":
            _, r, j = val[m.group(3)]
            val[m.group(1)] = ("bf", 8 * r + 2 * j)
            val[m.group(2)] = ("bf", 8 * r + 2 * j + 1)
            continue
        m = re.search(r"cvt\.f32\.bf16\s+(%r\d+), (%rs\d+);", l)
        if m and m.group(2) in val and val[m.group(2)][0] == "bf":
            val[m.group(1)] = ("x", val[m.group(2)][1])
            continue
        m = re.search(r"mov\.b64\s+(%rd\d+), \{(%r\d+), (%r\d+)\};", l)
        if m and m.group(2) in val and m.group(3) in val:
            val[m.group(1)] = ("pair", val[m.group(2)], val[m.group(3)])
            continue
        m = re.search(r"mov\.b64\s+\{(%r\d+), (%r\d+)\}, (%rd\d+);", l)
        if m and m.group(3) in val and val[m.group(3)][0] == "pair":
            val[m.group(1)], val[m.group(2)] = val[m.group(3)][1], val[m.group(3)][2]
            continue
        m = re.search(r"(add|mul)(?:\.rn)?\.f32x2\s+(%rd\d+), (%rd\d+), (%rd\d+);", l)
        if m and m.group(3) in val and m.group(4) in val:
            a, b = val[m.group(3)], val[m.group(4)]
            val[m.group(2)] = ("pair", (m.group(1), a[1], b[1]), (m.group(1), a[2], b[2]))
            continue
        m = re.search(r"fma\.rn\.f32x2\s+(%rd\d+), (%rd\d+), (%rd\d+), (%rd\d+);", l)
        if m and all(g in val for g in m.groups()[1:]):
            a, b, c = (val[g] for g in m.groups()[1:])
            val[m.group(1)] = ("pair", ("fma", a[1], b[1], c[1]), ("fma", a[2], b[2], c[2]))
            continue
        m = re.search(r"(add|mul)(?:\.rn)?\.f32\s+(%r\d+), (%r\d+), (%r\d+);", l)
        if m and m.group(3) in val and m.group(4) in val:
            val[m.group(2)] = (m.group(1), val[m.group(3)], val[m.group(4)])
            continue
        m = re.search(r"fma\.rn\.f32\s+(%r\d+), (%r\d+), (%r\d+), (%r\d+);", l)
        if m and all(g in val for g in m.groups()[1:]):
            val[m.group(1)] = ("fma",) + tuple(val[g] for g in m.groups()[1:])
            continue
        m = re.search(r"shfl\.sync\.bfly\.b32\s+(%r\d+), (%r\d+), (\d+), 31, -1;", l)
        if m:
            if root is None:
                root = val[m.group(2)]
            shfl.append(int(m.group(3)))
            val[m.group(1)] = ("shfl", int(m.group(3)))
            continue
        if root is not None and re.search(r"(div\.full\.f32|rsqrt\.approx\S*|add\.f32\s+%r\d+, %r\d+, 0f|cvt\.rn\.bf16\S*)", l):
            tail.append(re.sub(r"\s+", " ", l.strip()))
        if "st.global" in l and root is not None:
            break
    res["k0_loads"] = [(a[1], len(r)) for a, r in loads[:16]]
    res["k0_root"] = root
    res["k0_shfl"] = shfl
    res["k0_tail_ops"] = sorted(set(re.sub(r"%r\d+", "%r", t) for t in tail))
    return res


def walk_leaves(e, out):
    if e[0] == "x":
        out.append(e[1])
    elif e[0] in OPS:
        for a in e[1:]:
            walk_leaves(a, out)
    return out


if __name__ == "__main__":
    rs = {}
    for p in sys.argv[1:]:
        r = parse(p)
        rs[p] = r
        c = canon(r["k0_root"])
        lv = walk_leaves(r["k0_root"], [])
        print(p)
        print("  pooled loads (byte offset, regs):", r["k0_loads"][:3], "...", r["k0_loads"][-1])
        print("  per-lane tree leaves:", len(lv), "distinct", len(set(lv)), "| fma count", c.count("fma("),
              "| add count", c.count("add("), "| mul count", c.count("mul("))
        print("  per-lane tree:", c[:600], "..." if len(c) > 600 else "")
        print("  butterfly offsets (first 5):", r["k0_shfl"][:5])
        print("  tail ops:", r["k0_tail_ops"])
    if len(rs) == 2:
        a, b = (canon(r["k0_root"]) for r in rs.values())
        print("kind-0 per-lane trees identical (commutative-canonical):", a == b)


def _sq(n):
    return ("mul", ("x", n), ("x", n))


def _bal(lv):
    while len(lv) > 1:
        lv = [("add", lv[2 * i], lv[2 * i + 1]) for i in range(len(lv) // 2)]
    return lv[0]


def hyp90():
    """balanced tree over f_i = fma(x_2i, x_2i, x_2i+1 ^ 2), i = 0..63"""
    return _bal([("fma", ("x", 2 * i), ("x", 2 * i), _sq(2 * i + 1)) for i in range(64)])


def hyp120():
    """add(balanced(g_j), balanced(h_j)), g_j = fma(x_4j, x_4j, x_4j+2 ^ 2), h_j = fma(x_4j+1, x_4j+1, x_4j+3 ^ 2)"""
    g = _bal([("fma", ("x", 4 * j), ("x", 4 * j), _sq(4 * j + 2)) for j in range(32)])
    h = _bal([("fma", ("x", 4 * j + 1), ("x", 4 * j + 1), _sq(4 * j + 3)) for j in range(32)])
    return ("add", g, h)


def check_hyps(paths):
    for p in paths:
        c = canon(parse(p)["k0_root"])
        print(p, "| H90:", c == canon(hyp90()), "| H120:", c == canon(hyp120()))
