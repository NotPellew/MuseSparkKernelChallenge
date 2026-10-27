"""Trim lzk_core.py to a subset of variant ids (same ids, fewer template instantiations)."""
import re


def trim_core(src, keep):
    keep = set(keep)
    start = src.index("#define LZK_VARIANTS(X) \\\n")
    end = src.index("\n\n", start)
    block = src[start:end]
    xs = re.findall(r"X\((\d+), (\d+), (\d+), (\d+), (\d+), (\d+)\)", block)
    kept = [x for x in xs if int(x[0]) in keep]
    assert len(kept) == len(keep), (sorted(keep), [x[0] for x in xs])
    lines = []
    for i in range(0, len(kept), 4):
        lines.append("  " + " ".join(f"X({', '.join(x)})" for x in kept[i:i + 4]))
    new_block = "#define LZK_VARIANTS(X) \\\n" + " \\\n".join(lines)
    src = src[:start] + new_block + src[end:]
    ds = src.index("LZK_VARS = {")
    de = src.index("}", ds) + 1
    d = eval(src[ds + len("LZK_VARS = "):de])
    d = {k: v for k, v in d.items() if k in keep}
    items = [f"{k}: {v!r}" for k, v in sorted(d.items())]
    body, line = [], "LZK_VARS = {"
    for it in items:
        if len(line) + len(it) + 2 > 118:
            body.append(line.rstrip())
            line = "            "
        line += it + ", "
    body.append(line.rstrip(", ") + "}")
    return src[:ds] + "\n".join(body) + src[de:]


if __name__ == "__main__":
    import sys
    s = trim_core(open(sys.argv[1]).read(), [int(v) for v in sys.argv[2].split(",")])
    open(sys.argv[3], "w").write(s)
