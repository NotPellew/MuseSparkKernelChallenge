import re, sys
def funcs(path):
    t = open(path).read()
    parts = re.split(r"\n\s*Function : (\S+)\n", t)
    out = {}
    for i in range(1, len(parts), 2):
        body = parts[i + 1]
        # strip addresses/encodings: keep instruction text only
        ins = re.findall(r"/\*[0-9a-f]{4,}\*/\s+(.*?)\s*;?\s*/\*", body)
        out[parts[i]] = ins
    return out
sep = {}
for p in sys.argv[1:-1]:
    sep.update(funcs(p))
mer = funcs(sys.argv[-1])
for k, v in sep.items():
    m = mer.get(k)
    print(("IDENTICAL" if m == v else ("MISSING" if m is None else f"DIFF ({len(v)} vs {len(m)})")), len(v), k[:80])
print(len(sep), len(mer))
