"""Local 5070 Ti experiments 1→2→3 for muse_bf16_proj.

1. Router weight layout in prepare() — pack/interleave/transpose; keep 2× mm
2. m-threshold sweep: FP32 vs hi+lo at 4/8/16/24
3. BF16 layers: prepare() contiguous / padded K / mm-friendly layout

Does NOT call okc. Marks check-candidate only if promotion rule met.
"""
from __future__ import annotations

import math
import statistics
import time
from dataclasses import dataclass
from typing import Any, Callable

import torch
import torch.nn.functional as F

from reference import (
    LAYERS,
    check_implementation,
    generate_input,
    generate_weights,
    out_features,
)

DEVICE = "cuda"
SEED_W = 5151

# Scored-like mix from NOTES: decode m∈{1,16,32} + verify m∈{8,128,256}, all layers
SCORED_M = [1, 8, 16, 32, 128, 256]
ROUTER_BENCH_M = [16, 32, 128, 256]  # hi+lo regime for layout compare
BF16_BENCH_M = [1, 16, 32]
BF16_LAYERS = ["qkv_gate", "o", "pooler", "unpooler"]


def cuda_graph_time(fn: Callable[[], Any], warmup: int = 40, reps: int = 150) -> float:
    for _ in range(8):
        fn()
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
        with torch.cuda.graph(g):
            fn()
    torch.cuda.current_stream().wait_stream(s)

    for _ in range(warmup):
        g.replay()
    torch.cuda.synchronize()

    times = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        g.replay()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1e6)
    return statistics.median(times)


def geo_mean(xs: list[float]) -> float:
    xs = [max(x, 1e-12) for x in xs]
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


# ---------------------------------------------------------------------------
# Experiment 1 — router layout variants (always 2× mm for m>8)
# ---------------------------------------------------------------------------

def make_hi_lo(router: torch.Tensor):
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    return hi, lo


@dataclass
class RouterLayout:
    name: str
    state: dict[str, Any]
    forward: Callable[[torch.Tensor, dict[str, Any]], torch.Tensor]


def layout_baseline_t(router: torch.Tensor) -> RouterLayout:
    """Current submission / baseline: hi.T, lo.T contiguous → 2× torch.mm."""
    hi, lo = make_hi_lo(router)
    state = {
        "router": router.contiguous(),
        "hi_t": hi.t().contiguous(),
        "lo_t": lo.t().contiguous(),
    }

    def fwd(x, st):
        acc = torch.mm(x, st["hi_t"], out_dtype=torch.float32)
        acc = acc + torch.mm(x, st["lo_t"], out_dtype=torch.float32)
        return acc

    return RouterLayout("hi_t+lo_t (baseline)", state, fwd)


def layout_nt_linear(router: torch.Tensor) -> RouterLayout:
    """Keep [n,k] BF16; use F.linear twice (same math, different launch shape)."""
    hi, lo = make_hi_lo(router)
    state = {
        "router": router.contiguous(),
        "hi": hi.contiguous(),
        "lo": lo.contiguous(),
    }

    def fwd(x, st):
        # F.linear(x, W) = x @ W.T ; out_dtype via float cast of x? keep BF16 x → FP32 out
        y = F.linear(x, st["hi"]).float()
        y = y + F.linear(x, st["lo"]).float()
        return y

    return RouterLayout("F.linear hi+lo [n,k]", state, fwd)


def layout_mm_nk(router: torch.Tensor) -> RouterLayout:
    """mm(x, W.T) without pre-transposing in prepare — transpose in kernel (bad, control)."""
    hi, lo = make_hi_lo(router)
    state = {
        "router": router.contiguous(),
        "hi": hi.contiguous(),
        "lo": lo.contiguous(),
    }

    def fwd(x, st):
        acc = torch.mm(x, st["hi"].t(), out_dtype=torch.float32)
        acc = acc + torch.mm(x, st["lo"].t(), out_dtype=torch.float32)
        return acc

    return RouterLayout("mm + runtime .t()", state, fwd)


def layout_interleaved_cols(router: torch.Tensor) -> RouterLayout:
    """Interleave hi/lo columns in [k, 2n]: even cols=hi, odd=lo; 2× mm on strided views.

    Tests whether a single packed buffer helps (unlikely with views; still 2 launches).
    """
    hi, lo = make_hi_lo(router)
    hi_t = hi.t().contiguous()  # [k,n]
    lo_t = lo.t().contiguous()
    n = hi_t.shape[1]
    packed = torch.empty(hi_t.shape[0], 2 * n, dtype=torch.bfloat16, device=router.device)
    packed[:, 0::2] = hi_t
    packed[:, 1::2] = lo_t
    # Contiguous extracts for mm (strided views often poison cuBLAS)
    hi_ext = packed[:, 0::2].contiguous()
    lo_ext = packed[:, 1::2].contiguous()
    state = {
        "router": router.contiguous(),
        "packed": packed,
        "hi_t": hi_ext,
        "lo_t": lo_ext,
    }

    def fwd(x, st):
        acc = torch.mm(x, st["hi_t"], out_dtype=torch.float32)
        acc = acc + torch.mm(x, st["lo_t"], out_dtype=torch.float32)
        return acc

    return RouterLayout("interleave then contiguous extract", state, fwd)


def layout_stacked_k(router: torch.Tensor) -> RouterLayout:
    """Stack hi_t/lo_t along K: [2k, n], run one mm on cat([x,x],1) — extra X traffic (control)."""
    hi, lo = make_hi_lo(router)
    hi_t = hi.t().contiguous()
    lo_t = lo.t().contiguous()
    stacked = torch.cat([hi_t, lo_t], dim=0).contiguous()  # [2k, n]
    state = {"router": router.contiguous(), "stacked": stacked, "k": hi_t.shape[0]}

    def fwd(x, st):
        xx = torch.cat([x, x], dim=1)
        return torch.mm(xx, st["stacked"], out_dtype=torch.float32)

    return RouterLayout("stack-K cat(x,x) 1×mm", state, fwd)


def layout_n_padded(router: torch.Tensor) -> RouterLayout:
    """Pad N to multiple of 64 for TC tile friendliness; slice output."""
    hi, lo = make_hi_lo(router)
    n, k = hi.shape
    pad_n = (64 - n % 64) % 64
    if pad_n:
        hi_p = F.pad(hi, (0, 0, 0, pad_n))
        lo_p = F.pad(lo, (0, 0, 0, pad_n))
    else:
        hi_p, lo_p = hi, lo
    state = {
        "router": router.contiguous(),
        "hi_t": hi_p.t().contiguous(),
        "lo_t": lo_p.t().contiguous(),
        "n": n,
    }

    def fwd(x, st):
        acc = torch.mm(x, st["hi_t"], out_dtype=torch.float32)
        acc = acc + torch.mm(x, st["lo_t"], out_dtype=torch.float32)
        return acc[:, : st["n"]]

    return RouterLayout(f"pad N→{n + pad_n} then slice", state, fwd)


def layout_k_padded(router: torch.Tensor) -> RouterLayout:
    """Pad K to multiple of 64; zero-pad x in kernel (alloc — graph-hostile; for timing curiosity)."""
    hi, lo = make_hi_lo(router)
    n, k = hi.shape
    pad_k = (64 - k % 64) % 64
    if pad_k == 0:
        return layout_baseline_t(router)  # already aligned; alias
    hi_p = F.pad(hi, (0, pad_k))
    lo_p = F.pad(lo, (0, pad_k))
    state = {
        "router": router.contiguous(),
        "hi_t": hi_p.t().contiguous(),
        "lo_t": lo_p.t().contiguous(),
        "pad_k": pad_k,
        "k": k,
    }

    def fwd(x, st):
        # pad x along K (zeros) — note: alloc inside graph capture is OK if shape fixed
        xp = F.pad(x, (0, st["pad_k"]))
        acc = torch.mm(xp, st["hi_t"], out_dtype=torch.float32)
        acc = acc + torch.mm(xp, st["lo_t"], out_dtype=torch.float32)
        return acc

    return RouterLayout(f"pad K→{k + pad_k} (+pad x)", state, fwd)


def layout_channels_last_attempt(router: torch.Tensor) -> RouterLayout:
    """hi_t/lo_t as contiguous clone after .t() (same as baseline) vs clone vs as_strided — clone copy."""
    hi, lo = make_hi_lo(router)
    state = {
        "router": router.contiguous(),
        "hi_t": hi.t().clone(),
        "lo_t": lo.t().clone(),
    }

    def fwd(x, st):
        acc = torch.mm(x, st["hi_t"], out_dtype=torch.float32)
        acc = acc + torch.mm(x, st["lo_t"], out_dtype=torch.float32)
        return acc

    return RouterLayout("hi_t+lo_t .clone()", state, fwd)


ROUTER_LAYOUT_BUILDERS = [
    layout_baseline_t,
    layout_nt_linear,
    layout_mm_nk,
    layout_interleaved_cols,
    layout_stacked_k,
    layout_n_padded,
    layout_k_padded,
    layout_channels_last_attempt,
]


def run_exp1(weights: dict) -> dict:
    print("\n" + "=" * 72)
    print("EXP 1 — Router weight layout in prepare() (2× mm / equivalent)")
    print("=" * 72)
    router = weights["router"]
    layouts = [b(router) for b in ROUTER_LAYOUT_BUILDERS]
    # Deduplicate pad-K if it aliased baseline name
    seen = set()
    uniq = []
    for L in layouts:
        if L.name in seen:
            continue
        seen.add(L.name)
        uniq.append(L)
    layouts = uniq

    print("\n--- Correctness vs reference (router) ---")
    correct = {L.name: True for L in layouts}
    for m in [9, 16, 32, 128, 256]:
        data = generate_input(m, "router", seed=42 + m, device=DEVICE)
        x = data["x"]
        for L in layouts:
            y = L.forward(x, L.state)
            ok, msg = check_implementation(data, y, weights)
            if not ok:
                correct[L.name] = False
                print(f"m={m} {L.name}: FAIL {msg}")
        print(f"m={m}: " + ", ".join(
            f"{L.name[:22]}={'OK' if correct[L.name] else 'BAD'}" for L in layouts
        ))

    print("\n--- CUDA-graph timing µs (router m=16/32/128/256) ---")
    header = f"{'m':>4}" + "".join(f"  {L.name[:14]:>14}" for L in layouts)
    print(header)
    times: dict[str, list[float]] = {L.name: [] for L in layouts}
    for m in ROUTER_BENCH_M:
        data = generate_input(m, "router", seed=7, device=DEVICE)
        x = data["x"].contiguous()
        row = f"{m:4d}"
        for L in layouts:
            # warmup compile paths
            _ = L.forward(x, L.state)
            torch.cuda.synchronize()
            t = cuda_graph_time(lambda L=L, x=x: L.forward(x, L.state))
            times[L.name].append(t)
            row += f"  {t:14.2f}"
        print(row)

    base_name = layouts[0].name
    base_ts = times[base_name]
    print("\n--- vs baseline layout (ratio <1 = faster) ---")
    print(f"{'layout':40}  {'geo':>6}  {'mean':>6}  {'≥5%wins':>7}  correct")
    results = []
    for L in layouts:
        ratios = [times[L.name][i] / base_ts[i] for i in range(len(base_ts))]
        g = geo_mean(ratios)
        mean_r = statistics.mean(ratios)
        wins = sum(1 for r in ratios if r <= 0.95)
        ok = correct[L.name]
        print(f"{L.name:40}  {g:6.3f}  {mean_r:6.3f}  {wins:3d}/4     {ok}")
        results.append({
            "name": L.name,
            "geo": g,
            "mean": mean_r,
            "wins": wins,
            "correct": ok,
            "ratios": ratios,
            "times": times[L.name],
        })

    # Promotion: ≥10% router-only (geo ratio ≤0.90) + correct
    candidates = [r for r in results if r["correct"] and r["name"] != base_name and r["geo"] <= 0.90]
    print(f"\nExp1 router-only check-candidates (≥10% geo vs baseline layout): "
          f"{[c['name'] for c in candidates] or 'NONE'}")
    return {"baseline_times": base_ts, "results": results, "candidates": candidates}


# ---------------------------------------------------------------------------
# Experiment 2 — m-threshold sweep
# ---------------------------------------------------------------------------

def router_fwd_threshold(x, state, thresh: int):
    if x.shape[0] <= thresh:
        return F.linear(x.float(), state["router"])
    acc = torch.mm(x, state["hi_t"], out_dtype=torch.float32)
    acc = acc + torch.mm(x, state["lo_t"], out_dtype=torch.float32)
    return acc


def run_exp2(weights: dict) -> dict:
    print("\n" + "=" * 72)
    print("EXP 2 — m-threshold sweep (FP32 if m≤T else hi+lo)")
    print("=" * 72)
    hi, lo = make_hi_lo(weights["router"])
    state = {
        "router": weights["router"].contiguous(),
        "hi_t": hi.t().contiguous(),
        "lo_t": lo.t().contiguous(),
    }
    thresholds = [4, 8, 16, 24]

    print("\n--- Correctness at boundary m ---")
    for T in thresholds:
        all_ok = True
        for m in [1, 4, 8, 9, 16, 24, 25, 32]:
            data = generate_input(m, "router", seed=100 + m, device=DEVICE)
            y = router_fwd_threshold(data["x"], state, T)
            ok, msg = check_implementation(data, y, weights)
            if not ok:
                all_ok = False
                print(f"T={T} m={m}: FAIL {msg}")
        print(f"T={T}: {'ALL_OK' if all_ok else 'FAIL'}")

    # Time each (m, T) on scored-like router m's
    print("\n--- CUDA-graph µs by (m, threshold) ---")
    print(f"{'m':>4}" + "".join(f"  T={T:<4d}" for T in thresholds) + "  best")
    per_T: dict[int, list[float]] = {T: [] for T in thresholds}
    for m in SCORED_M:
        data = generate_input(m, "router", seed=11, device=DEVICE)
        x = data["x"].contiguous()
        row = f"{m:4d}"
        best_t, best_T = 1e99, None
        for T in thresholds:
            _ = router_fwd_threshold(x, state, T)
            torch.cuda.synchronize()
            t = cuda_graph_time(lambda T=T, x=x: router_fwd_threshold(x, state, T))
            per_T[T].append(t)
            row += f"  {t:7.2f}"
            if t < best_t:
                best_t, best_T = t, T
        row += f"  T={best_T}"
        print(row)

    base = per_T[8]
    print("\n--- Scored-m geo vs T=8 (baseline switch) ---")
    candidates = []
    for T in thresholds:
        ratios = [per_T[T][i] / base[i] for i in range(len(base))]
        g = geo_mean(ratios)
        mean_r = statistics.mean(ratios)
        print(f"T={T:2d}: geo_ratio={g:.4f} mean={mean_r:.4f}  "
              f"({'FASTER' if g < 0.95 else 'similar/slower'})")
        if T != 8 and g <= 0.90:
            candidates.append({"T": T, "geo": g, "ratios": ratios})

    print(f"Exp2 check-candidates (≥10% router scored-m geo vs T=8): "
          f"{[c['T'] for c in candidates] or 'NONE'}")
    return {"per_T": per_T, "candidates": candidates}


# ---------------------------------------------------------------------------
# Experiment 3 — BF16 prepare layouts
# ---------------------------------------------------------------------------

@dataclass
class Bf16Prep:
    name: str
    prepare_layer: Callable[[torch.Tensor], torch.Tensor]
    forward: Callable[[torch.Tensor, torch.Tensor, int], torch.Tensor]


def bf16_plain_at(w: torch.Tensor) -> torch.Tensor:
    return w.contiguous()


def bf16_fwd_at(x, w, n: int):
    return x @ w[:n].T


def bf16_mm_prep(w: torch.Tensor) -> torch.Tensor:
    """Store W.T contiguous [k,n_full] for torch.mm(x, W_t[:, :n])."""
    return w.t().contiguous()


def bf16_fwd_mm(x, w_t, n: int):
    return torch.mm(x, w_t[:, :n])


def bf16_pad_k_prep(w: torch.Tensor) -> torch.Tensor:
    """Pad K to multiple of 128; return (w_pad [n, k_pad], pad_k). Stored as dict via wrapper."""
    n, k = w.shape
    pad = (128 - k % 128) % 128
    if pad:
        return F.pad(w.contiguous(), (0, pad))
    return w.contiguous()


def bf16_fwd_pad_k(x, w_pad, n: int):
    k_nat = x.shape[1]
    pad = w_pad.shape[1] - k_nat
    xp = F.pad(x, (0, pad)) if pad else x
    return xp @ w_pad[:n].T


def bf16_pad_n_prep(w: torch.Tensor) -> torch.Tensor:
    n, k = w.shape
    pad = (64 - n % 64) % 64
    if pad:
        return F.pad(w.contiguous(), (0, 0, 0, pad))
    return w.contiguous()


def bf16_fwd_pad_n(x, w_pad, n: int):
    return (x @ w_pad.T)[:, :n] if w_pad.shape[0] != n else x @ w_pad[:n].T


def bf16_clone_prep(w: torch.Tensor) -> torch.Tensor:
    return w.clone()


BF16_VARIANTS = [
    Bf16Prep("contiguous @ W.T (base)", bf16_plain_at, bf16_fwd_at),
    Bf16Prep("W.T contig + mm", bf16_mm_prep, bf16_fwd_mm),
    Bf16Prep("pad K×128 + @", bf16_pad_k_prep, bf16_fwd_pad_k),
    Bf16Prep("pad N×64 + @ slice", bf16_pad_n_prep, bf16_fwd_pad_n),
    Bf16Prep("clone @ W.T", bf16_clone_prep, bf16_fwd_at),
]


def run_exp3(weights: dict) -> dict:
    print("\n" + "=" * 72)
    print("EXP 3 — BF16 prepare() layout (qkv_gate / o @ m=1,16,32)")
    print("=" * 72)

    # Precompute prepared weights per variant per layer
    prepared: dict[str, dict[str, torch.Tensor]] = {}
    for V in BF16_VARIANTS:
        prepared[V.name] = {}
        for layer in BF16_LAYERS:
            prepared[V.name][layer] = V.prepare_layer(weights[layer])

    print("\n--- Correctness ---")
    correct = {V.name: True for V in BF16_VARIANTS}
    for layer in ["qkv_gate", "o"]:
        for m in [1, 8, 16, 32]:
            data = generate_input(m, layer, seed=50 + m, device=DEVICE)
            n = data["config"]["n"]
            x = data["x"]
            for V in BF16_VARIANTS:
                y = V.forward(x, prepared[V.name][layer], n)
                # match dtype BF16
                if y.dtype != torch.bfloat16:
                    y = y.to(torch.bfloat16)
                ok, msg = check_implementation(data, y, weights)
                if not ok:
                    correct[V.name] = False
                    print(f"{layer} m={m} {V.name}: FAIL {msg}")
    for V in BF16_VARIANTS:
        print(f"  {V.name}: {'OK' if correct[V.name] else 'FAIL'}")

    print("\n--- CUDA-graph µs (focus qkv_gate + o) ---")
    focus = ["qkv_gate", "o"]
    base_name = BF16_VARIANTS[0].name
    # Collect times[variant][layer][m_idx]
    all_times: dict[str, dict[str, list[float]]] = {V.name: {L: [] for L in focus} for V in BF16_VARIANTS}

    for layer in focus:
        print(f"\n[{layer}]")
        print(f"{'m':>4}" + "".join(f"  {V.name[:16]:>16}" for V in BF16_VARIANTS))
        for m in BF16_BENCH_M:
            data = generate_input(m, layer, seed=3, device=DEVICE)
            x = data["x"].contiguous()
            n = data["config"]["n"]
            row = f"{m:4d}"
            for V in BF16_VARIANTS:
                w = prepared[V.name][layer]
                _ = V.forward(x, w, n)
                torch.cuda.synchronize()

                def make_fn(V=V, x=x, w=w, n=n):
                    def fn():
                        y = V.forward(x, w, n)
                        return y
                    return fn

                t = cuda_graph_time(make_fn())
                all_times[V.name][layer].append(t)
                row += f"  {t:16.2f}"
            print(row)

    # Aggregate: geo over (layer, m) vs base
    print("\n--- BF16 aggregate vs contiguous @ (ratio) ---")
    base_flat = []
    for layer in focus:
        base_flat.extend(all_times[base_name][layer])

    candidates = []
    for V in BF16_VARIANTS:
        flat = []
        for layer in focus:
            flat.extend(all_times[V.name][layer])
        ratios = [flat[i] / base_flat[i] for i in range(len(base_flat))]
        g = geo_mean(ratios)
        mean_r = statistics.mean(ratios)
        print(f"{V.name:28} geo={g:.4f} mean={mean_r:.4f} correct={correct[V.name]}")
        # For promotion we need problem-level; BF16 alone ≥5% geo is interesting
        if V.name != base_name and correct[V.name] and g <= 0.95:
            candidates.append({"name": V.name, "geo": g, "ratios": ratios})

    print(f"Exp3 BF16 ≥5% candidates: {[c['name'] for c in candidates] or 'NONE'}")
    return {"all_times": all_times, "candidates": candidates, "correct": correct}


# ---------------------------------------------------------------------------
# Problem geo-mean proxy (optional combine)
# ---------------------------------------------------------------------------

def problem_proxy(weights: dict, router_layout: RouterLayout, thresh: int, bf16_prep: Bf16Prep) -> float:
    """Rough local geo-mean of CUDA-graph times over scored (m,layer) — lower better.
    Returns geo µs (not speedup)."""
    # prepare bf16
    bf16_state = {L: bf16_prep.prepare_layer(weights[L]) for L in BF16_LAYERS}
    times = []
    for layer in list(LAYERS.keys()):
        for m in SCORED_M:
            data = generate_input(m, layer, seed=99, device=DEVICE)
            x = data["x"].contiguous()
            n = data["config"]["n"]
            if layer == "router":
                def fn(x=x, thresh=thresh):
                    return router_fwd_threshold(x, router_layout.state, thresh)
            else:
                w = bf16_state[layer]

                def fn(x=x, w=w, n=n, bf16_prep=bf16_prep):
                    y = bf16_prep.forward(x, w, n)
                    return y

            _ = fn()
            torch.cuda.synchronize()
            times.append(cuda_graph_time(fn, warmup=25, reps=80))
    return geo_mean(times)


def main():
    print(f"device: {torch.cuda.get_device_name(0)} "
          f"cap={torch.cuda.get_device_capability()} "
          f"torch={torch.__version__}")
    weights = generate_weights(SEED_W, device=DEVICE)

    r1 = run_exp1(weights)
    r2 = run_exp2(weights)
    r3 = run_exp3(weights)

    print("\n" + "=" * 72)
    print("PROMOTION SUMMARY (local only — do NOT okc without parent)")
    print("=" * 72)
    print("Rule: ≥10% router-only geo OR ≥5% problem geo-mean proxy; + correct.")
    print(f"Exp1 router layout candidates: "
          f"{[c['name'] for c in r1['candidates']] or 'NONE'}")
    print(f"Exp2 threshold candidates: "
          f"{[c['T'] for c in r2['candidates']] or 'NONE'}")
    print(f"Exp3 BF16 layout ≥5%: "
          f"{[c['name'] for c in r3['candidates']] or 'NONE'}")

    # If any weak candidate, optionally compute problem proxy for best combo vs baseline combo
    any_cand = bool(r1["candidates"] or r2["candidates"] or r3["candidates"])
    # Always compute baseline proxy + best-of-each if any candidate, else skip heavy proxy
    print("\n--- Problem geo-mean proxy (µs, lower=better; local 5070 Ti) ---")
    base_layout = layout_baseline_t(weights["router"])
    base_bf16 = BF16_VARIANTS[0]
    try:
        proxy_base = problem_proxy(weights, base_layout, thresh=8, bf16_prep=base_bf16)
        print(f"baseline combo (hi_t+lo_t, T=8, contig @): {proxy_base:.3f} µs geo")
    except Exception as e:
        print(f"baseline proxy failed: {e}")
        proxy_base = None
        any_cand = False

    check_candidate = False
    best_desc = None
    if proxy_base is not None and any_cand:
        # try best from each axis
        best_layout = r1["candidates"][0] if r1["candidates"] else None
        best_T = r2["candidates"][0]["T"] if r2["candidates"] else 8
        best_bf16_name = r3["candidates"][0]["name"] if r3["candidates"] else base_bf16.name

        # rebuild layout by name
        layout_map = {b(weights["router"]).name: b for b in ROUTER_LAYOUT_BUILDERS}
        if best_layout:
            L = layout_map[best_layout["name"]](weights["router"])
        else:
            L = base_layout
        V = next(v for v in BF16_VARIANTS if v.name == best_bf16_name)
        try:
            proxy_best = problem_proxy(weights, L, thresh=best_T, bf16_prep=V)
            ratio = proxy_best / proxy_base
            print(f"best combo ({L.name}, T={best_T}, {V.name}): {proxy_best:.3f} µs "
                  f"(ratio={ratio:.4f}, {(1-ratio)*100:+.2f}%)")
            if ratio <= 0.95:
                check_candidate = True
                best_desc = f"{L.name} + T={best_T} + {V.name} (problem geo {ratio:.3f})"
        except Exception as e:
            print(f"best proxy failed: {e}")

    # Also: router-only ≥10% alone is enough per rule
    if r1["candidates"] or r2["candidates"]:
        # verify no BF16 regression if we only change router — BF16 unchanged ⇒ no regression
        check_candidate = True
        if r1["candidates"]:
            best_desc = f"router layout: {r1['candidates'][0]['name']} " \
                        f"(geo {r1['candidates'][0]['geo']:.3f})"
        elif r2["candidates"]:
            best_desc = f"threshold T={r2['candidates'][0]['T']} " \
                        f"(geo {r2['candidates'][0]['geo']:.3f})"

    # Re-evaluate: router ≥10% with no BF16 change → candidate YES
    # But if only BF16 ≥5% without problem proxy confirm, mark soft
    if not (r1["candidates"] or r2["candidates"]):
        if r3["candidates"] and proxy_base is not None:
            # BF16-only: need problem proxy ≥5%
            V = next(v for v in BF16_VARIANTS if v.name == r3["candidates"][0]["name"])
            try:
                proxy_b = problem_proxy(weights, base_layout, thresh=8, bf16_prep=V)
                ratio = proxy_b / proxy_base
                print(f"BF16-only problem proxy: {proxy_b:.3f} ratio={ratio:.4f}")
                if ratio <= 0.95:
                    check_candidate = True
                    best_desc = f"BF16 {V.name} problem geo {ratio:.3f}"
                else:
                    check_candidate = False
                    best_desc = None
                    print("BF16 local micro win did not reach 5% problem geo-mean proxy.")
            except Exception as e:
                print(f"BF16 proxy failed: {e}")
                check_candidate = False

    print("\n*** CHECK_CANDIDATE:", "YES —", best_desc if check_candidate else "NO")
    print("submission.py left unchanged (hi+lo baseline). No okc check/submit.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
