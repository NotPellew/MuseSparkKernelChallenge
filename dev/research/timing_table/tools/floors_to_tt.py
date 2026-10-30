#!/usr/bin/env python3
"""Convert the measured-floor probes into build_table's formats (window-B gap B3; T3 2026-10-31). Desk only, stdlib.

  python3 dev/research/timing_table/tools/floors_to_tt.py --dir h200/results/floors_b            (window B's job t3-floors-b)
  python3 dev/research/timing_table/tools/floors_to_tt.py --bw FILE [--graph FILE | --noop-us X --noop-source TEXT] --out DIR

  bw_probe.json (problems/decode_layer/rebase/lab/bw_probe.py: {"read": [{"mb","ctas_per_sm","us","tbs"}, ...]})
     -> DIR/tt_stream.json  {"format":"tt-stream-v1","source",...,"points":[{"mb","tbps"}]}: per size the BEST read config
        (the single-kernel ceiling the probe was written for: "the hardware could hit")
  graph_floor.json (h200/spec/k-graphfloor/micro_graph_floor.py: {"fits": {mode: {"node_us", ...}}})
     -> DIR/tt_noop.json    {"format":"tt-noop-v1","source",...,"noop_us"}: the SMALLEST per-node slope over the launch modes
        (PDL chains are cheaper; a floor is a lower bound), every mode's slope kept in "modes" for the record
  No graph file: --noop-us + --noop-source (a cited earlier MEASUREMENT only; never an estimate)
"""
import argparse
import json
from pathlib import Path


def stream(bw_path):
    d = json.loads(Path(bw_path).read_text())
    best = {}
    for r in d.get("read", []):
        mb, tbps = float(r["mb"]), float(r["tbs"])
        if mb > 0 and tbps > 0 and tbps > best.get(mb, (0.0, None))[0]:
            best[mb] = (tbps, r.get("ctas_per_sm"))
    if len(best) < 2:
        raise SystemExit(f"{bw_path}: fewer than 2 read points")
    pts = [{"mb": mb, "tbps": round(t, 4), "ctas_per_sm": c} for mb, (t, c) in sorted(best.items())]
    return {"format": "tt-stream-v1",
            "source": f"MEASURED bw_probe.py read curve ({bw_path}): per size the best ctas_per_sm config, cold L2, CUDA-graph replay of one kernel, net of the empty-graph replay",
            "replay_overhead_us": d.get("replay_overhead_us"), "points": pts}


def noop_from_graph(graph_path):
    d = json.loads(Path(graph_path).read_text())
    fits = d.get("fits", {})
    modes = {m: f["node_us"] for m, f in fits.items() if f.get("node_us", 0) > 0}
    if not modes:
        raise SystemExit(f"{graph_path}: no positive node_us fit")
    m = min(modes, key=modes.get)
    return {"format": "tt-noop-v1",
            "source": f"MEASURED micro_graph_floor.py ({graph_path}): least-squares per-node slope of a CUDA graph of N trivial kernels; smallest over modes = {m}",
            "noop_us": modes[m], "modes": modes, "gpu": d.get("gpu")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", help="a floors_b result dir: bw_probe.json + graphfloor/graph_floor.json, writes tt_*.json there")
    ap.add_argument("--bw")
    ap.add_argument("--graph")
    ap.add_argument("--noop-us", type=float)
    ap.add_argument("--noop-source")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.dir:
        a.bw = a.bw or str(Path(a.dir) / "bw_probe.json")
        a.graph = a.graph or str(Path(a.dir) / "graphfloor" / "graph_floor.json")
        a.out = a.out or a.dir
    if not a.out:
        raise SystemExit("--out or --dir needed")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.bw:
        (out / "tt_stream.json").write_text(json.dumps(stream(a.bw), indent=1))
        print(f"wrote {out / 'tt_stream.json'}")
    if a.graph and Path(a.graph).is_file():
        (out / "tt_noop.json").write_text(json.dumps(noop_from_graph(a.graph), indent=1))
        print(f"wrote {out / 'tt_noop.json'}")
    elif a.noop_us is not None:
        if a.noop_us <= 0 or not a.noop_source:
            raise SystemExit("--noop-us needs a positive value and --noop-source citing the measurement")
        (out / "tt_noop.json").write_text(json.dumps({"format": "tt-noop-v1", "source": a.noop_source, "noop_us": a.noop_us}, indent=1))
        print(f"wrote {out / 'tt_noop.json'} (cited earlier measurement)")
    else:
        print("no graph_floor.json and no --noop-us: tt_noop.json NOT written")


if __name__ == "__main__":
    main()
