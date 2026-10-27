import json
import os

ROOT = "/home/yannic/Documents/Repos/MuseSparkKernelChallenge"
base = open(os.path.join(ROOT, "dev/r10/cand_r10_d.py"), "rb").read()
cand = open(os.path.join(ROOT, "dev/r11/cand_r11_a.py"), "rb").read()
tail = cand[len(base):].decode()
scored = {1, 8, 16, 32, 128, 256}
ranges = {
    "qkv_gate": ((1, 16),),
    "o": ((1, 32), (48, 64)),
    "pooler": ((1, 64),),
    "unpooler": ((1, 32), (64, 64)),
}


def old(data, state):
    return "OLD", data["x"].shape[0], data["config"]["layer"]


class X:
    def __init__(self, m):
        self.shape = (m, 8192)


class Weight:
    def __getitem__(self, item):
        return "WEIGHT_SLICE", item


class F:
    @staticmethod
    def linear(x, weight):
        return "F.LINEAR", x.shape[0], weight


ns = {"kernel_fn": old, "F": F}
exec(compile(tail, "r11_tail", "exec"), ns)
rows = []
for layer in ("qkv_gate", "o", "pooler", "unpooler", "router"):
    for m in range(601):
        cfg = {"layer": layer, "n": 1024 if layer == "unpooler" and m <= 8 else 8192, "m": m, "k": 8192}
        state = {layer: Weight()}
        result = ns["kernel_fn"]({"x": X(m), "config": cfg}, state)
        actual = result[0]
        if layer == "router":
            expected = "OLD"
        else:
            expected = "OLD" if m in scored or any(lo <= m <= hi for lo, hi in ranges[layer]) else "F.LINEAR"
        assert actual == expected, (layer, m, actual, expected)
        if actual == "F.LINEAR":
            assert result[2] == ("WEIGHT_SLICE", slice(None, cfg["n"], None)), (layer, m, result)
        rows.append((layer, m, actual))
summary = {
    "decisions_checked": len(rows),
    "nonrouter_m0": {layer: next(r[2] for r in rows if r[0] == layer and r[1] == 0)
                     for layer in ranges},
    "router_m0": next(r[2] for r in rows if r[0] == "router" and r[1] == 0),
    "router_m257": next(r[2] for r in rows if r[0] == "router" and r[1] == 257),
    "status": "OK",
}
with open(os.path.join(ROOT, "dev/research/r11a_review_work/wrapper_results.json"), "w") as f:
    json.dump(summary, f, indent=2, sort_keys=True)
print(json.dumps(summary, indent=2, sort_keys=True))
print("WRAPPER_DECISIONS_OK")
