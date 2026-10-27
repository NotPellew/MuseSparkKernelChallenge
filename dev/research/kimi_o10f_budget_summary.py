import glob
import json
import os

ROOT = "/home/yannic/Documents/Repos/MuseSparkKernelChallenge/dev/research/kimi_o10f_budget"
rows = []
for path in sorted(glob.glob(os.path.join(ROOT, "*.log"))):
    result = None
    with open(path) as f:
        for line in f:
            if line.startswith("SIM_RESULT "):
                result = json.loads(line[len("SIM_RESULT "):])
    assert result is not None, path
    assert "ERROR" not in result["tests"], (path, result["tests"])
    rows.append(result)
assert len(rows) == 56, len(rows)
for r in rows:
    charged = ",".join(f"{x[0]}:{x[2]}" for x in r["charged"])
    print(f"{r['tag']:32s} {r['sim_prepare_s']:6.1f}s tests={r['tests']:5s} lean={str(r['lean']):5s} {charged}")
for family in ("plain", "cz"):
    for scale in (1.0, 1.12, 1.15, 1.30):
        selected = [r for r in rows if r["tag"].startswith(family + "_x") and r["scale"] == scale]
        worst = max(selected, key=lambda r: r["sim_prepare_s"])
        print("WORST", family, scale, worst["sim_prepare_s"], worst["tag"])
        assert worst["sim_prepare_s"] < 300
        if scale == 1.15:
            assert worst["sim_prepare_s"] <= 270
for tag in ("plain_x0.85_csl2,sl2", "plain_x0.85_swv,wv8", "plain_x0.85_swv,wv9", "plain_x0.50_swv,wv9",
            "plain_x1.15_csl2,swv", "plain_x1.30_all", "cz_x1.00_cz", "cz_x1.30_csl2,swv,cz"):
    r = next(r for r in rows if r["tag"] == tag)
    assert r["tests"] == "12/12", (tag, r["tests"])
for tag, key in (("plain_x0.85_csl2,sl2", "sl2"), ("plain_x0.85_swv,wv8", "wv8"),
                 ("plain_x0.50_swv,wv9", "wv9"), ("plain_x1.00_lt", "lt"), ("cz_x1.00_cz", "cz")):
    r = next(r for r in rows if r["tag"] == tag)
    assert any(x[0] == key and x[2] == "FAIL" for x in r["charged"]), (tag, key, r["charged"])
print("BUDGET_MATRIX_OK", len(rows))
