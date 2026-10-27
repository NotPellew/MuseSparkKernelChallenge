#!/usr/bin/env python3
"""Fold every h200/vjeux_cmp/results/<problem>.json into one h200/vjeux_cmp/RESULTS.md.

usage: python3 h200/vjeux_cmp/summarize.py [--results DIR] [--out FILE]

The per-problem tables stay in results/<problem>.md; this file is the one-page answer to "what do they do
differently": time ratio per shape, kernels per call, and the top kernels of each side next to each other.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

CMP_DIR = Path(__file__).resolve().parent
REPO = CMP_DIR.parent.parent
ORDER = ["decode", "moe", "attention", "prefill", "bf16"]
REF = "vjeux"


def short(name: str, n: int = 60) -> str:
    return name if len(name) <= n else name[:n - 3] + "..."


def load(results: Path) -> dict:
    out = {}
    for p in ORDER:
        f = results / f"{p}.json"
        if f.exists():
            try:
                out[p] = json.loads(f.read_text())
            except Exception:  # noqa: BLE001
                pass
    return out


def md(docs: dict, results: Path) -> str:
    L = ["# H200 comparison — our rows vs team vjeux (okc-2026 @ 3fa2f6b)", ""]
    first = next(iter(docs.values()), {})
    host = first.get("host") or {}
    L.append(f"Generated from `h200/vjeux_cmp/results/*.json`. Hardware in the first run: {host.get('gpu', '?')} "
             f"({host.get('sms', '?')} SMs, torch {host.get('torch', '?')}). Timing: CUDA-graph replay, 256 MB "
             "read flush + 300 µs gate before every replay, event median of ≥ 40 replays, net of replay overhead. "
             "Ratio = ours / vjeux (> 1: vjeux is faster).")
    L.append("")
    L.append("## Headline")
    L.append("")
    L.append("| problem | our file | prepare s | geomean µs | ratio vs vjeux | judge-shaped ratio | kernels/call (ours → vjeux) |")
    L.append("|---|---|---|---|---|---|---|")
    for p, d in docs.items():
        for f in d["files"]:
            if f["role"] == REF:
                continue
            c = d["compare"]["per_file"].get(f["role"], {})
            kc = kernel_counts(d, f["role"])
            L.append(f"| {p} | `{Path(f['file']).name}` | {f.get('prepare_s', '—')} | {f.get('geomean_us', '—')} | "
                     f"**{c.get('geomean', '—')}** | {c.get('weighted', '—')} | {kc} |")
    L.append("")
    L.append("`judge-shaped ratio`: per load the weight-weighted sums, then the geomean over loads — the same shape "
             "as the board's speedup, but ours-vs-vjeux instead of ours-vs-SGLang.")
    L.append("")

    for p, d in docs.items():
        L.append(f"## {p} — {d.get('problem_name', '')}")
        L.append("")
        files = d["files"]
        ref = next((f for f in files if f["role"] == REF and f.get("status") == "ok"), None)
        L.append("| role | status | import s | prepare s | geomean µs | ratio | w-ratio |")
        L.append("|---|---|---|---|---|---|---|")
        for f in files:
            c = d["compare"]["per_file"].get(f["role"], {})
            L.append(f"| {f['role']} | {f.get('status')} | {f.get('import_s', '—')} | {f.get('prepare_s', '—')} | "
                     f"{f.get('geomean_us', '—')} | {c.get('geomean', '—')} | {c.get('weighted', '—')} |")
        L.append("")
        for f in files:
            if f.get("status") != "ok":
                L.append(f"- **{f['role']}** `{f.get('status')}`: "
                         + short(str(f.get("error", "")).splitlines()[-1] if f.get("error") else "", 200))
        bad = [f for f in files if f.get("status") != "ok"]
        if bad:
            L.append("")
        if ref:
            by = {f["role"]: {s["label"]: s for s in f.get("shapes", [])} for f in files if f.get("status") == "ok"}
            rl = by.get(REF, {})
            others = [f["role"] for f in files if f.get("status") == "ok" and f["role"] != REF]
            L.append("| shape | " + " | ".join(f"{o} µs | {o}/vjeux" for o in others) + " | vjeux µs |")
            L.append("|---|" + "---|" * (2 * len(others) + 1))
            for lab, r in rl.items():
                cells = []
                for o in others:
                    s = by.get(o, {}).get(lab)
                    if s and s.get("us"):
                        cells.append(f"{s['us']:.2f} | {s['us'] / r['us']:.3f}")
                    else:
                        cells.append("— | —")
                L.append(f"| {lab} | " + " | ".join(cells) + f" | {r['us']:.2f} |")
            L.append("")
        # kernels side by side at the middle traced shape
        traces = {f["role"]: f.get("trace") or {} for f in files}
        if any(traces.values()):
            idxs = sorted({i for t in traces.values() for i in t}, key=int)
            L.append("`traced GPU µs` = sum of kernel durations of one graph replay under CUPTI (inflated a few % to "
                     "~25% vs the event-timed number); `top share` = biggest kernel's share of that.")
            L.append("")
            L.append("| role | shape | kernels/call | distinct | traced GPU µs | timed µs | top share | biggest kernel |")
            L.append("|---|---|---|---|---|---|---|---|")
            for role, t in traces.items():
                for i in idxs:
                    if i not in t or "kernels" not in t[i]:
                        continue
                    k = t[i]
                    top = k["kernels"][0] if k["kernels"] else {"name": "—", "us": 0}
                    lab = k.get("label") or next((s["label"] for s in
                                                 next(f for f in files if f["role"] == role)["shapes"]
                                                 if s["index"] == int(i)), i)
                    L.append(f"| {role} | {short(str(lab), 44)} | {k['n_kernels']} | {k['n_distinct']} | "
                             f"{k['kernel_us']:.2f} | {k.get('replay_us', 0):.2f} | {k.get('top_share') if k.get('top_share') is not None else (round(100 * top['us'] / k['kernel_us'], 1) if k.get('kernel_us') else '')}% | "
                             f"`{short(top['name'], 52)}` {top['us']:.2f} |")
            L.append("")
            if idxs:
                mid = idxs[len(idxs) // 2]
                per = {r: t[mid] for r, t in traces.items() if mid in t and "kernels" in t[mid]}
                if per:
                    lab_mid = next((v.get("label") for v in per.values() if v.get("label")), "")
                    if not lab_mid:
                        lab_mid = next((s["label"] for f in files for s in f.get("shapes", [])
                                        if s["index"] == int(mid)), str(mid))
                    L.append(f"Top kernels at shape `{short(lab_mid, 70)}`:")
                    L.append("")
                    L.append("| # | " + " | ".join(f"{r} (µs ×calls)" for r in per) + " |")
                    L.append("|---|" + "---|" * len(per))
                    for i in range(6):
                        cells = []
                        for r, t in per.items():
                            ks = t["kernels"]
                            cells.append(f"`{short(ks[i]['name'], 46)}` {ks[i]['us']:.2f} ×{ks[i]['calls']}"
                                         if i < len(ks) else "")
                        L.append(f"| {i + 1} | " + " | ".join(cells) + " |")
                    L.append("")
        if d.get("ncu"):
            L.append("ncu: " + ", ".join(sorted(d["ncu"])) + " — see the problem table for the metrics.")
            L.append("")
    L.append("---")
    L.append("Per-problem detail: " + ", ".join(f"[`results/{p}.md`](results/{p}.md)" for p in docs) + ".")
    return "\n".join(L) + "\n"


def kernel_counts(d: dict, role: str) -> str:
    f = next((x for x in d["files"] if x["role"] == role), None)
    ref = next((x for x in d["files"] if x["role"] == REF), None)
    if not f or not f.get("trace"):
        return "—"
    idxs = sorted(f["trace"], key=int)
    mid = idxs[len(idxs) // 2]
    ours = (f["trace"].get(mid) or {}).get("n_kernels")
    theirs = ((ref or {}).get("trace", {}).get(mid) or {}).get("n_kernels")
    return f"{ours} → {theirs}" if ours is not None and theirs is not None else (
        f"{ours} → —" if ours is not None else "—")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=str(CMP_DIR / "results"))
    ap.add_argument("--out", default=str(CMP_DIR / "RESULTS.md"))
    a = ap.parse_args(argv)
    docs = load(Path(a.results))
    if not docs:
        print("no results/*.json yet — run cmp.py --problem <p> first")
        return 2
    Path(a.out).write_text(md(docs, Path(a.results)))
    print(f"wrote {a.out} ({', '.join(docs)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
