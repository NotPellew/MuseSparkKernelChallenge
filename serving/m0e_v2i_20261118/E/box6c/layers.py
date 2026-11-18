"""Per-layer wall time bracketed by distinct GPU stream markers on each rank."""
from collections import defaultdict
import csv
import re
from statistics import median

from setup import require

CHUNKS = [16384] * 4 + [8624]
MARK = re.compile(r"\bbox6_(begin|end)_([0-5])\b")


def intervals(ops, devices=8):
    pairs = defaultdict(list)
    for row in ops:
        m = MARK.search(row["name"]) if row["kind"] == "kernel" else None
        if m:
            pairs[row["device"]].append((row["start_ns"], row["end_ns"], m[1], int(m[2]), row["chunk"], row["stream"]))
    result = {}
    require(set(pairs) == set(range(devices)), "marker rank inventory")
    for rank, events in pairs.items():
        events.sort()
        require(len(events) == 60, f"rank {rank} missing or duplicate layer markers")
        for i in range(30):
            chunk, layer = divmod(i, 6)
            a, b = events[2*i:2*i+2]
            tag = f"E/chunk/{16384*chunk}/{CHUNKS[chunk]}"
            require(a[2:5] == ("begin", layer, tag) and b[2:5] == ("end", layer, tag)
                    and a[5] == b[5] and a[1] < b[0], ("layer marker sequence", rank, i, a, b))
            result[rank, chunk, layer] = (a[1], b[0], a[1]-a[0]+b[1]-b[0])
    return result


def write_layers(path, rows):
    with path.open("w") as fp:
        w = csv.writer(fp)
        w.writerow(["rank","chunk","layer","start_ns","end_ns","elapsed_ns","marker_execution_ns"])
        for (rank, chunk, layer), (a,b,markers) in sorted(rows.items()):
            w.writerow([rank,chunk,layer,a,b,b-a,markers])


def compare(b, e):
    def critical(rows, chunk, layer):
        # One CUPTI time base on this node. Contains rank arrival and completion skew.
        cells = [rows[r, chunk, layer] for r in range(8)]
        return max(v[1] for v in cells) - min(v[0] for v in cells)
    cells = []
    for chunk in range(5):
        for layer in range(6):
            bv, ev = (critical(rows,chunk,layer) for rows in (b,e))
            require(bv > 0 and ev > 0, "nonpositive layer duration")
            cells.append(dict(chunk=chunk, layer=layer, B_ns=bv, E_ns=ev, B_over_E=bv/ev))
    def ratio(values):
        return sum(c["B_ns"] for c in values) / sum(c["E_ns"] for c in values)
    ratio_all = ratio(cells)
    chunks = [ratio([c for c in cells if c["chunk"]==i]) for i in range(5)]
    verdict = "E_FASTER_IN_PROFILE" if ratio_all >= 1.03 and sum(r>1 for r in chunks)>=4 else (
        "B_FASTER_IN_PROFILE" if ratio_all <= 1/1.03 and sum(r<1 for r in chunks)>=4 else "INCONCLUSIVE")
    return dict(verdict=verdict,B_over_E=ratio_all,by_chunk=chunks,cells=cells,
                by_layer=[ratio([c for c in cells if c["layer"]==i]) for i in range(6)],
                median_cell_ratio=median(c["B_over_E"] for c in cells))

